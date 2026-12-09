//! Optional slider v3 recurrent-depth adapter on shared Lily base weights.
//! The first core visit is frozen; subsequent visits and the first eight
//! coda blocks use conditioned low-rank deltas. Every visit has its own cache.
use super::config::Qwen4ExpConfig;
use super::weights::{LayerWeights, Mixer, ModelWeights};
use crate::kernels::elementwise::copy_words;
use crate::kernels::looped::{self, Lora, MAX_ROWS};
use crate::metal::{ComputePass, MetalContext};
use crate::safetensors::{Checkpoint, SafetensorsDType};
use crate::tensor::{DType, Tensor};
use crate::weights::LinearWeights;
use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;

pub struct Abliteration {
    pub direction: Tensor,
    pub strength: f32,
    pub identity: String,
}

pub(super) fn execution_schedule(passes: usize) -> Vec<usize> {
    (0..16).chain((0..passes).flat_map(|_| 16..32)).chain(32..48).collect()
}
impl Abliteration {
    pub fn from_env(ctx: &MetalContext, h: usize) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("LILY_ABLITERATION_CONFIG") else {
            return Ok(None);
        };
        let bytes = std::fs::read(path)?;
        let doc: Value = serde_json::from_slice(&bytes)?;
        let cfg = doc.get("abliteration_config").unwrap_or(&doc);
        let d =
            cfg["direction"].as_array().context("abliteration direction missing")?;
        ensure!(d.len() == h, "abliteration direction width {} != {h}", d.len());
        let mut values = d
            .iter()
            .map(|x| x.as_f64().map(|v| v as f32).context("non-numeric direction"))
            .collect::<Result<Vec<_>>>()?;
        let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt();
        let strength =
            cfg["lambda"].as_f64().context("abliteration lambda missing")? as f32;
        ensure!(
            norm.is_finite() && norm > 0.0 && strength.is_finite(),
            "invalid abliteration direction/strength"
        );
        for v in &mut values {
            *v /= norm;
        }
        let direction = Tensor::from_f32(ctx, &values, &[h])?;
        let identity = crate::sha256::hex(&crate::sha256::sha256(&bytes));
        Ok(Some(Self { direction, strength, identity }))
    }
    pub fn encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
    ) -> Result<()> {
        looped::ablate(ctx, pass, x, &self.direction, self.strength)
    }
}

struct Reader<'a> {
    ctx: &'a MetalContext,
    ckpt: Checkpoint,
    tensors: HashMap<String, Tensor>,
    used: HashSet<String>,
}
impl<'a> Reader<'a> {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.used.insert(name.to_string());
        let meta = self
            .ckpt
            .meta(name)
            .with_context(|| format!("missing loop tensor {name}"))?;
        ensure!(
            meta.shape == shape && meta.dtype == SafetensorsDType::F32,
            "loop tensor {name} shape/dtype mismatch: {:?}, expected {shape:?} F32",
            meta.shape
        );
        if let Some(t) = self.tensors.get(name) {
            return Ok(t.clone());
        }
        let bytes = self.ckpt.read(name)?;
        ensure!(
            bytes
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "non-finite loop tensor {name}"
        );
        let t = Tensor::from_bytes(self.ctx, &bytes, shape, DType::F32)?;
        self.tensors.insert(name.to_string(), t.clone());
        Ok(t)
    }
    fn vec(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.tensor(name, shape)?.to_f32()
    }
    fn conditioned(
        &mut self,
        base: &str,
        prefix: &str,
        p: usize,
        rem: usize,
        width: usize,
    ) -> Result<Tensor> {
        let mut v = self.vec(base, &[width])?;
        let ps = self.vec(&format!("{prefix}_pass"), &[7, width])?;
        let rs = self.vec(&format!("{prefix}_rem"), &[7, width])?;
        for i in 0..width {
            v[i] = (v[i] + ps[p * width + i]) + rs[rem * width + i];
        }
        Tensor::from_f32(self.ctx, &v, &[width])
    }
    fn lora(
        &mut self,
        prefix: &str,
        n: usize,
        k: usize,
        condition: Option<(usize, usize)>,
        alpha: f32,
        fp32: bool,
    ) -> Result<Rc<Lora>> {
        let rank = 16;
        let mut a = self.vec(&format!("{prefix}.lora_a"), &[rank, k])?;
        let mut b = self.vec(&format!("{prefix}.lora_b"), &[n, rank])?;
        let mut gate = vec![1.0; rank];
        if let Some((p, r)) = condition {
            let ps = self.vec(&format!("{prefix}.pass_delta"), &[7, rank])?;
            let rs = self.vec(&format!("{prefix}.rem_delta"), &[7, rank])?;
            for i in 0..rank {
                gate[i] = (1.0 + ps[p * rank + i]) + rs[r * rank + i];
            }
        }
        let scale = if alpha > 0.0 { alpha / rank as f32 } else { 1.0 };
        if !fp32 {
            for v in &mut a {
                *v = bf16::from_f32(*v).to_f32();
            }
            for v in &mut b {
                *v = bf16::from_f32(*v * scale).to_f32();
            }
            for v in &mut gate {
                *v = bf16::from_f32(*v).to_f32();
            }
        }
        Ok(Rc::new(Lora {
            a: Tensor::from_f32(self.ctx, &a, &[rank, k])?,
            b: Tensor::from_f32(self.ctx, &b, &[n, rank])?,
            gate: Tensor::from_f32(self.ctx, &gate, &[rank])?,
            hidden: Tensor::zeros(self.ctx, &[MAX_ROWS, rank], DType::F32)?,
            fp32,
            scale: if fp32 { scale } else { 1.0 },
        }))
    }
    fn attach(
        &mut self,
        w: &mut LinearWeights,
        prefix: &str,
        condition: Option<(usize, usize)>,
        alpha: f32,
        fp32: bool,
    ) -> Result<()> {
        w.lora = Some(self.lora(
            prefix,
            w.out_features(),
            w.in_features(),
            condition,
            alpha,
            fp32,
        )?);
        Ok(())
    }
    fn finish(&self) -> Result<()> {
        let extras: Vec<_> = self
            .ckpt
            .names()
            .filter(|n| !self.used.contains(*n) && !n.starts_with("dflash_bridges."))
            .collect();
        ensure!(extras.is_empty(), "unconsumed loop tensors: {extras:?}");
        let unused_bridges =
            self.ckpt.names().filter(|n| n.starts_with("dflash_bridges.")).count();
        ensure!(
            unused_bridges == 9,
            "expected 9 inactive DFlash bridge tensors, got {unused_bridges}"
        );
        eprintln!(
            "looped: consumed {} tensors; 9 DFlash bridge tensors explicitly inactive",
            self.used.len()
        );
        Ok(())
    }
}

// A block-diagonal B lets fused base projections keep their fused kernels.
fn fuse(ctx: &MetalContext, parts: &[&LinearWeights]) -> Result<Rc<Lora>> {
    let ls = parts
        .iter()
        .map(|w| w.lora.as_deref().context("missing fused LoRA part"))
        .collect::<Result<Vec<_>>>()?;
    let k = ls[0].a.shape()[1];
    let r = ls.iter().map(|l| l.a.shape()[0]).sum::<usize>();
    let n = parts.iter().map(|w| w.out_features()).sum::<usize>();
    let mut a = Vec::new();
    let mut b = vec![0.0; n * r];
    let mut gate = Vec::new();
    let (mut r0, mut n0) = (0, 0);
    for l in &ls {
        ensure!(
            l.fp32 == ls[0].fp32 && l.scale == ls[0].scale && l.a.shape()[1] == k,
            "incompatible fused LoRA"
        );
        let ri = l.a.shape()[0];
        let ni = l.b.shape()[0];
        a.extend(l.a.to_f32()?);
        gate.extend(l.gate.to_f32()?);
        let bi = l.b.to_f32()?;
        for row in 0..ni {
            b[(n0 + row) * r + r0..(n0 + row) * r + r0 + ri]
                .copy_from_slice(&bi[row * ri..(row + 1) * ri]);
        }
        r0 += ri;
        n0 += ni;
    }
    Ok(Rc::new(Lora {
        a: Tensor::from_f32(ctx, &a, &[r, k])?,
        b: Tensor::from_f32(ctx, &b, &[n, r])?,
        gate: Tensor::from_f32(ctx, &gate, &[r])?,
        hidden: Tensor::zeros(ctx, &[MAX_ROWS, r], DType::F32)?,
        fp32: ls[0].fp32,
        scale: ls[0].scale,
    }))
}

fn adapted(
    reader: &mut Reader<'_>,
    base: &LayerWeights,
    prefix: &str,
    condition: Option<(usize, usize)>,
    alpha: f32,
    fp32: bool,
) -> Result<LayerWeights> {
    ensure!(base.ple.is_none(), "looped core/coda cannot contain PLE");
    let mut layer = LayerWeights {
        ple: None,
        attn_hc: base.attn_hc.clone(),
        mixer: base.mixer.clone(),
        mlp_hc: base.mlp_hc.clone(),
        ffn: base.ffn.clone(),
    };
    match &mut layer.mixer {
        Mixer::Gdn(w) => {
            for (name, weight) in [
                ("in_proj_qkv", &mut w.in_proj_qkv),
                ("in_proj_z", &mut w.in_proj_z),
                ("in_proj_a", &mut w.in_proj_a),
                ("in_proj_b", &mut w.in_proj_b),
                ("out_proj", &mut w.out_proj),
            ] {
                reader.attach(
                    weight,
                    &format!("{prefix}.linear_attn.{name}"),
                    condition,
                    alpha,
                    fp32,
                )?;
            }
            w.in_proj.lora = Some(fuse(
                reader.ctx,
                &[&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b],
            )?);
        }
        Mixer::Attn(w) => {
            for (name, weight) in [
                ("q_proj", &mut w.q_proj),
                ("k_proj", &mut w.k_proj),
                ("v_proj", &mut w.v_proj),
                ("o_proj", &mut w.o_proj),
            ] {
                reader.attach(
                    weight,
                    &format!("{prefix}.self_attn.{name}"),
                    condition,
                    alpha,
                    fp32,
                )?;
            }
            w.qkv_proj.lora =
                Some(fuse(reader.ctx, &[&w.q_proj, &w.k_proj, &w.v_proj])?);
        }
    }
    reader.attach(
        &mut layer.ffn.gate,
        &format!("{prefix}.mlp.gate"),
        condition,
        alpha,
        fp32,
    )?;
    for (name, weight) in [
        ("gate_proj", &mut layer.ffn.shared.gate_proj),
        ("up_proj", &mut layer.ffn.shared.up_proj),
        ("down_proj", &mut layer.ffn.shared.down_proj),
    ] {
        reader.attach(
            weight,
            &format!("{prefix}.mlp.shared_expert.{name}"),
            condition,
            alpha,
            fp32,
        )?;
    }
    layer.ffn.shared.gate_up_proj.lora = Some(fuse(
        reader.ctx,
        &[&layer.ffn.shared.gate_proj, &layer.ffn.shared.up_proj],
    )?);
    Ok(layer)
}

struct Entry {
    ns: Tensor,
    na: Tensor,
    a: Tensor,
    b: Tensor,
    gs: Tensor,
    gm: Tensor,
}
struct CrossMixer {
    norm: Tensor,
    a: Tensor,
    b: Tensor,
    gamma: Tensor,
    dk: Tensor,
}
struct LoopScratch {
    anchor: Tensor,
    previous: Tensor,
    norm: Tensor,
    rank: Tensor,
    delta: Tensor,
}
pub struct LoopedRuntime {
    pub passes: usize,
    pub identity: String,
    pub schedule: Vec<usize>,
    pub adapted: HashMap<usize, LayerWeights>,
    entries: Vec<Entry>,
    mixers: Vec<Vec<CrossMixer>>,
    scratch: LoopScratch,
    hidden: usize,
    groups: usize,
    rank: usize,
}

impl LoopedRuntime {
    pub fn from_env(
        ctx: &MetalContext,
        cfg: &Qwen4ExpConfig,
        weights: &ModelWeights,
    ) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("LILY_LOOP_ADAPTER") else { return Ok(None) };
        let passes = std::env::var("LILY_LOOP_PASSES")
            .unwrap_or_else(|_| "2".into())
            .parse::<usize>()?;
        ensure!((1..=8).contains(&passes), "LILY_LOOP_PASSES must be 1..8");
        if passes == 1 {
            eprintln!(
                "looped: T=1, original base path; all recurrent adapters bypassed"
            );
            return Ok(None);
        }
        let dir = Path::new(&path);
        let bytes = std::fs::read(dir.join("adapter_config.json"))?;
        let meta: Value = serde_json::from_slice(&bytes)?;
        let lc = &meta["loop_config"];
        ensure!(
            meta["version"] == 3
                && cfg.hidden_size == 2560
                && cfg.hc_count == 4
                && cfg.num_hidden_layers == 48,
            "expected slider v3 / 48-layer Qwen3.8"
        );
        ensure!(
            lc["core_start"] == 16
                && lc["core_end"] == 32
                && lc["mode"] == "gated_workspace",
            "unsupported loop layout"
        );
        for (key, expected) in [
            ("lora_rank", 16),
            ("router_lora_rank", 16),
            ("coda_router_lora_rank", 16),
            ("coda_lora_rank", 16),
            ("coda_lora_layers", 8),
            ("entry_rank", 128),
            ("mixer_rank", 128),
        ] {
            ensure!(lc[key].as_u64() == Some(expected), "unsupported loop {key}");
        }
        ensure!(
            lc.get("mixer_layers").is_none_or(|v| v.is_null())
                && lc.get("mixer_source").is_none_or(|v| v == "core_exit")
                && lc.get("s_hat_mode").is_none_or(|v| v == "mul_ref_rms")
                && lc.get("delta_rms_match").is_none_or(|v| v == false),
            "unsupported alternate loop mixer mode"
        );
        ensure!(
            lc["lora_moe_router"] == true
                && lc["per_pass_conditioning"] == true
                && lc.get("lora_targets").is_none_or(|v| v == "routing_and_out"),
            "unsupported LoRA mode"
        );
        ensure!(
            lc.get("loop_cd_omega").is_none_or(|v| v.as_f64() == Some(0.0)),
            "LoopCD must be off"
        );
        ensure!(weights.mtp.is_none(), "looped Lily currently requires --mtp-drafts 0");
        ensure!(
            weights.expert_cache.is_none(),
            "looped Lily currently requires resident experts"
        );
        let alpha = lc["lora_alpha"].as_f64().context("missing lora_alpha")? as f32;
        ensure!(alpha.is_finite(), "invalid lora_alpha");
        let fp32 = lc.get("fp32_lora_eval").and_then(Value::as_bool).unwrap_or(false);
        let h = cfg.hidden_size;
        let g = cfg.hc_count;
        let wide = h * g;
        let rank = 128;
        let mut reader = Reader {
            ctx,
            ckpt: Checkpoint::open(dir)?,
            tensors: HashMap::new(),
            used: HashSet::new(),
        };
        let mut entries = Vec::new();
        let mut mixers = Vec::new();
        let mut layers = HashMap::new();
        for p in 1..passes {
            let pi = p - 1;
            let rem = passes - 1 - p;
            entries.push(Entry {
                ns: reader.tensor("workspace_entry.norm_s.weight", &[wide])?,
                na: reader.tensor("workspace_entry.norm_a.weight", &[wide])?,
                a: reader.tensor("workspace_entry.entry_a", &[rank, 2 * wide])?,
                b: reader.tensor("workspace_entry.entry_b", &[wide, rank])?,
                gs: reader.conditioned(
                    "workspace_entry.g_state_base",
                    "workspace_entry.g_state",
                    pi,
                    rem,
                    wide,
                )?,
                gm: reader.conditioned(
                    "workspace_entry.g_mix_base",
                    "workspace_entry.g_mix",
                    pi,
                    rem,
                    wide,
                )?,
            });
            let mut current = Vec::new();
            for i in 0..16 {
                let prefix = format!("core_steps.{i}");
                let mp = format!("{prefix}.mixer");
                current.push(CrossMixer {
                    norm: reader.tensor(&format!("{mp}.norm.weight"), &[wide])?,
                    a: reader.tensor(&format!("{mp}.mix_a"), &[rank, wide])?,
                    b: reader.tensor(&format!("{mp}.mix_b"), &[wide, rank])?,
                    gamma: reader.conditioned(
                        &format!("{mp}.gamma"),
                        &format!("{mp}.gamma"),
                        pi,
                        rem,
                        wide,
                    )?,
                    dk: reader.conditioned(
                        &format!("{mp}.delta_kappa"),
                        &format!("{mp}.dkappa"),
                        pi,
                        rem,
                        wide,
                    )?,
                });
                layers.insert(
                    16 + p * 16 + i,
                    adapted(
                        &mut reader,
                        &weights.layers[16 + i],
                        &format!("{prefix}.layer"),
                        Some((pi, rem)),
                        alpha,
                        fp32,
                    )?,
                );
            }
            mixers.push(current);
        }
        for i in 0..8 {
            layers.insert(
                16 + passes * 16 + i,
                adapted(
                    &mut reader,
                    &weights.layers[32 + i],
                    &format!("coda.{i}"),
                    None,
                    alpha,
                    fp32,
                )?,
            );
        }
        reader.finish()?;
        // Hash actual adapter bytes, not the supplied checksum, for cache isolation.
        let mut hash = crate::sha256::Sha256::new();
        hash.update(&bytes);
        use std::io::Read;
        let mut f = std::fs::File::open(dir.join("model.safetensors"))?;
        let mut block = vec![0; 1024 * 1024];
        loop {
            let n = f.read(&mut block)?;
            if n == 0 {
                break;
            }
            hash.update(&block[..n]);
        }
        let identity =
            format!("v1;passes={passes};sha={}", crate::sha256::hex(&hash.finish()));
        let schedule = execution_schedule(passes);
        let scratch = LoopScratch {
            anchor: Tensor::zeros(ctx, &[MAX_ROWS, wide], DType::BF16)?,
            previous: Tensor::zeros(ctx, &[MAX_ROWS, wide], DType::BF16)?,
            norm: Tensor::zeros(ctx, &[MAX_ROWS, 2 * wide], DType::F32)?,
            rank: Tensor::zeros(ctx, &[MAX_ROWS, rank], DType::F32)?,
            delta: Tensor::zeros(ctx, &[MAX_ROWS, wide], DType::F32)?,
        };
        eprintln!(
            "looped: T={passes}, {} logical blocks, shared base weights; native MTP and multi-session batching disabled",
            16 + 16 * passes + 16
        );
        Ok(Some(Self {
            passes,
            identity,
            schedule,
            adapted: layers,
            entries,
            mixers,
            scratch,
            hidden: h,
            groups: g,
            rank,
        }))
    }

    /// Runs before a logical block. Previous-round messages are kept fixed
    /// until that whole round has finished (the slider core_exit recipe).
    pub fn before_layer(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        logical: usize,
        hyper: &Tensor,
    ) -> Result<()> {
        if logical < 16 || logical >= 16 + self.passes * 16 {
            return Ok(());
        }
        let h = self.hidden;
        let g = self.groups;
        let w = h * g;
        let m = hyper.numel() / w;
        ensure!(m <= MAX_ROWS, "loop scratch row capacity exceeded");
        let anchor = self.scratch.anchor.view(0, &[m, w])?;
        let prev = self.scratch.previous.view(0, &[m, w])?;
        let rank = self.scratch.rank.view(0, &[m, self.rank])?;
        let delta = self.scratch.delta.view(0, &[m, w])?;
        if logical == 16 {
            copy_words(ctx, pass, hyper, &anchor)?;
            return pass.level_barrier(&[&anchor]);
        }
        let p = (logical - 16) / 16;
        let i = (logical - 16) % 16;
        if p == 0 {
            return Ok(());
        }
        let e = &self.entries[p - 1];
        if i == 0 {
            copy_words(ctx, pass, hyper, &prev)?;
            pass.level_barrier(&[&prev])?;
            let cat = self.scratch.norm.view(0, &[m, 2 * w])?;
            looped::dispatch(
                ctx,
                pass,
                "loop_norm",
                &[&prev, &e.ns, &cat],
                &[h, g, 2 * w, 0],
                (m * g, 1, 1),
                256,
            )?;
            looped::dispatch(
                ctx,
                pass,
                "loop_norm",
                &[&anchor, &e.na, &cat],
                &[h, g, 2 * w, w],
                (m * g, 1, 1),
                256,
            )?;
            pass.level_barrier(&[&cat])?;
            looped::matmul(ctx, pass, &cat, &e.a, &rank)?;
            pass.level_barrier(&[&rank])?;
            looped::matmul(ctx, pass, &rank, &e.b, &delta)?;
            pass.level_barrier(&[&delta])?;
            looped::dispatch(
                ctx,
                pass,
                "loop_entry_finish",
                &[&anchor, &cat, &delta, &e.gs, &e.gm, hyper],
                &[h, g],
                (m * g, 1, 1),
                256,
            )?;
            pass.level_barrier(&[hyper, &cat, &rank, &delta])?;
        }
        let mixer = &self.mixers[p - 1][i];
        let norm = self.scratch.norm.view(0, &[m, w])?;
        looped::dispatch(
            ctx,
            pass,
            "loop_norm",
            &[&prev, &mixer.norm, &norm],
            &[h, g, w, 0],
            (m * g, 1, 1),
            256,
        )?;
        pass.level_barrier(&[&norm])?;
        looped::matmul(ctx, pass, &norm, &mixer.a, &rank)?;
        pass.level_barrier(&[&rank])?;
        looped::matmul(ctx, pass, &rank, &mixer.b, &delta)?;
        pass.level_barrier(&[&delta])?;
        looped::dispatch(
            ctx,
            pass,
            "loop_mix_finish",
            &[hyper, &delta, &mixer.gamma, &mixer.dk],
            &[w],
            (w.div_ceil(256), m, 1),
            256,
        )?;
        pass.level_barrier(&[hyper, &norm, &rank, &delta])
    }
}
