use super::*;
use crate::weights::QuantWeights;
use half::bf16;
use std::rc::Rc;

fn round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}
fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 17 + seed * 13) % 97) as f32 / 97.0 - 0.48).collect()
}
fn tf(ctx: &MetalContext, x: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(ctx, x, shape).unwrap()
}
fn tb(ctx: &MetalContext, x: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32_as_bf16(ctx, x, shape).unwrap()
}
fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol + tol * b.abs(), "element {i}: {a} != {b}");
    }
}
fn mm(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    crate::cpu_ref::gemm_nt(x, w, m, k, n)
}
fn make_lora(ctx: &MetalContext, k: usize, n: usize, r: usize, fp32: bool) -> Lora {
    let scale = 1.7;
    let a: Vec<_> =
        vals(r * k, 4).into_iter().map(|v| if fp32 { v } else { round(v) }).collect();
    let b: Vec<_> = vals(n * r, 8)
        .into_iter()
        .map(|v| if fp32 { v } else { round(v * scale) })
        .collect();
    let gate: Vec<_> = vals(r, 2)
        .into_iter()
        .map(|v| if fp32 { 1. + v } else { round(1. + v) })
        .collect();
    Lora {
        a: tf(ctx, &a, &[r, k]),
        b: tf(ctx, &b, &[n, r]),
        gate: tf(ctx, &gate, &[r]),
        hidden: Tensor::zeros(ctx, &[MAX_ROWS, r], DType::F32).unwrap(),
        fp32,
        scale: if fp32 { scale } else { 1. },
    }
}
fn lora_ref(lora: &Lora, x: &[f32], y: &[f32], m: usize, bf_output: bool) -> Vec<f32> {
    let k = lora.a.shape()[1];
    assert_eq!(x.len(), m * k);
    crate::cpu_ref::looped_lora_update(
        x,
        y,
        crate::cpu_ref::LoopedLoraReference {
            a: &lora.a.to_f32().unwrap(),
            b: &lora.b.to_f32().unwrap(),
            gate: &lora.gate.to_f32().unwrap(),
            in_features: k,
            fp32_eval: lora.fp32,
            scale: lora.scale,
        },
        bf_output,
    )
}

#[test]
fn lora_rounding_batch_and_shared_scratch_match_cpu() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (k, n, r) = (64, 32, 16);
    for fp32 in [false, true] {
        for dtype in [DType::BF16, DType::F32] {
            let lora = make_lora(&ctx, k, n, r, fp32);
            // The tiled path starts above eight rows; cover both edges.
            for m in [1, 3, 8, 9, 17] {
                let x: Vec<_> = vals(m * k, 3).into_iter().map(round).collect();
                let y: Vec<_> = vals(m * n, 7)
                    .into_iter()
                    .map(|v| if dtype == DType::BF16 { round(v) } else { v })
                    .collect();
                let tx = tb(&ctx, &x, &[m, k]);
                let ty = if dtype == DType::BF16 {
                    tb(&ctx, &y, &[m, n])
                } else {
                    tf(&ctx, &y, &[m, n])
                };
                let want = lora_ref(&lora, &x, &y, m, dtype == DType::BF16);
                let want_twice = lora_ref(&lora, &x, &want, m, dtype == DType::BF16);
                let pass = ctx.begin_concurrent()?;
                lora.encode(&ctx, &pass, &tx, &ty)?;
                lora.encode(&ctx, &pass, &tx, &ty)?;
                pass.commit_wait()?;
                close(&ty.to_f32()?, &want_twice, 0.008);
            }
        }
    }
    Ok(())
}

fn zero_quant(
    ctx: &MetalContext,
    n: usize,
    k: usize,
    bits: usize,
    lora: Rc<Lora>,
) -> Result<QuantWeights> {
    Ok(QuantWeights {
        codes: Tensor::zeros(ctx, &[n, k * bits / 32], DType::U32)?,
        scales: Tensor::zeros(ctx, &[n, k / 64], DType::BF16)?,
        biases: Tensor::zeros(ctx, &[n, k / 64], DType::BF16)?,
        group_size: 64,
        bits,
        lora: Some(lora),
    })
}

#[test]
fn adapted_quant_gemv_gemm_skinny_and_fused_routes_execute_delta() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (k, n, r) = (64, 64, 16);
    for bits in [4, 8] {
        let lora = Rc::new(make_lora(&ctx, k, n, r, false));
        let w = zero_quant(&ctx, n, k, bits, lora.clone())?;
        let scratch = Tensor::zeros(&ctx, &[n, k], DType::BF16)?;
        for m in [1, 3, 8, 9, 17] {
            let x: Vec<_> = vals(m * k, 11).into_iter().map(round).collect();
            let tx = tb(&ctx, &x, &[m, k]);
            let want = lora_ref(&lora, &x, &vec![0.; m * n], m, true);
            let out = Tensor::zeros(&ctx, &[m, n], DType::BF16)?;
            let pass = ctx.begin_concurrent()?;
            crate::moe_ffn::project_mat(&ctx, &pass, &tx, &w, &out, &scratch)?;
            pass.commit_wait()?;
            close(&out.to_f32()?, &want, 0.005);
            if m <= 8 {
                let fused = Tensor::zeros(&ctx, &[m, n], DType::BF16)?;
                let pass = ctx.begin_concurrent()?;
                assert!(
                    crate::moe_ffn::project_stack_fused(
                        &ctx,
                        &pass,
                        &tx,
                        &w,
                        &fused,
                        &[n / 2, n / 2]
                    )?
                    .is_some()
                );
                pass.commit_wait()?;
                close(&fused.to_f32()?, &want, 0.005);
            }
            if m == 1 {
                let out32 = Tensor::zeros(&ctx, &[n], DType::F32)?;
                let pass = ctx.begin_concurrent()?;
                crate::kernels::quant::gemv_quant(&ctx, &pass, &w, &tx, &out32)?;
                pass.commit_wait()?;
                close(
                    &out32.to_f32()?,
                    &lora_ref(&lora, &x, &vec![0.; n], 1, false),
                    0.005,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fp32_matmul_tiles_cover_tail_rows_and_columns() -> Result<()> {
    let ctx = MetalContext::new()?;
    for m in [1, 3, 8, 9, 17] {
        let (k, n) = (70, 19);
        let x = vals(m * k, 4);
        let w = vals(n * k, 5);
        let tx = tf(&ctx, &x, &[m, k]);
        let tw = tf(&ctx, &w, &[n, k]);
        let out = Tensor::zeros(&ctx, &[m, n], DType::F32)?;
        let pass = ctx.begin_concurrent()?;
        matmul(&ctx, &pass, &tx, &tw, &out)?;
        pass.commit_wait()?;
        close(&out.to_f32()?, &mm(&x, &w, m, n, k), 2e-5);
    }
    Ok(())
}

fn norm_group(x: &[f32], gain: &[f32], rows: usize, g: usize, h: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * g * h);
    crate::cpu_ref::looped_grouped_rmsnorm(x, gain, h, g)
}

#[test]
fn workspace_norm_entry_and_mixer_match_nontrivial_cpu_reference() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (rows, g, h, rank) = (3, 2, 64, 16);
    let wide = g * h;
    let anchor: Vec<_> =
        vals(rows * wide, 6).into_iter().map(|v| round(v * 2.)).collect();
    let state: Vec<_> =
        vals(rows * wide, 8).into_iter().map(|v| round(v * 1.3)).collect();
    let wa: Vec<_> = vals(wide, 2).into_iter().map(|v| v + 1.2).collect();
    let ws: Vec<_> = vals(wide, 5).into_iter().map(|v| v + 0.9).collect();
    let a = tb(&ctx, &anchor, &[rows, wide]);
    let s = tb(&ctx, &state, &[rows, wide]);
    let twa = tf(&ctx, &wa, &[wide]);
    let tws = tf(&ctx, &ws, &[wide]);
    let norm = Tensor::zeros(&ctx, &[rows, 2 * wide], DType::F32)?;
    let downw: Vec<_> = vals(rank * 2 * wide, 7).into_iter().map(|v| v * 0.1).collect();
    let upw: Vec<_> = vals(wide * rank, 9).into_iter().map(|v| v * 0.2).collect();
    let dw = tf(&ctx, &downw, &[rank, 2 * wide]);
    let uw = tf(&ctx, &upw, &[wide, rank]);
    let hidden = Tensor::zeros(&ctx, &[rows, rank], DType::F32)?;
    let delta = Tensor::zeros(&ctx, &[rows, wide], DType::F32)?;
    let gs = vals(wide, 1);
    let gm = vals(wide, 3);
    let tgs = tf(&ctx, &gs, &[wide]);
    let tgm = tf(&ctx, &gm, &[wide]);
    let out = Tensor::zeros(&ctx, &[rows, wide], DType::BF16)?;
    let pass = ctx.begin_concurrent()?;
    dispatch(
        &ctx,
        &pass,
        "loop_norm",
        &[&s, &tws, &norm],
        &[h, g, 2 * wide, 0],
        (rows * g, 1, 1),
        256,
    )?;
    dispatch(
        &ctx,
        &pass,
        "loop_norm",
        &[&a, &twa, &norm],
        &[h, g, 2 * wide, wide],
        (rows * g, 1, 1),
        256,
    )?;
    pass.level_barrier(&[&norm])?;
    matmul(&ctx, &pass, &norm, &dw, &hidden)?;
    pass.level_barrier(&[&hidden])?;
    matmul(&ctx, &pass, &hidden, &uw, &delta)?;
    pass.level_barrier(&[&delta])?;
    dispatch(
        &ctx,
        &pass,
        "loop_entry_finish",
        &[&a, &norm, &delta, &tgs, &tgm, &out],
        &[h, g],
        (rows * g, 1, 1),
        256,
    )?;
    pass.commit_wait()?;
    let ns = norm_group(&state, &ws, rows, g, h);
    let na = norm_group(&anchor, &wa, rows, g, h);
    let mut cat = vec![0.; rows * wide * 2];
    for row in 0..rows {
        cat[row * 2 * wide..row * 2 * wide + wide]
            .copy_from_slice(&ns[row * wide..(row + 1) * wide]);
        cat[row * 2 * wide + wide..(row + 1) * 2 * wide]
            .copy_from_slice(&na[row * wide..(row + 1) * wide]);
    }
    close(&norm.to_f32()?, &cat, 2e-5);
    let d = mm(&mm(&cat, &downw, rows, rank, 2 * wide), &upw, rows, wide, rank);
    let want = crate::cpu_ref::looped_workspace_entry(&anchor, &ns, &d, &gs, &gm, h);
    close(&out.to_f32()?, &want, 0.004);
    let pass = ctx.begin_concurrent()?;
    dispatch(
        &ctx,
        &pass,
        "loop_mix_finish",
        &[&out, &delta, &tgm, &tgs],
        &[wide],
        (wide.div_ceil(256), rows, 1),
        256,
    )?;
    pass.commit_wait()?;
    let mixed = crate::cpu_ref::looped_cross_pass_mix(&want, &d, &gm, &gs);
    close(&out.to_f32()?, &mixed, 0.005);
    Ok(())
}

#[test]
fn ablation_projects_every_bf16_row_and_zero_is_exact() -> Result<()> {
    let ctx = MetalContext::new()?;
    let (rows, h) = (3, 96);
    let x: Vec<_> = vals(rows * h, 3).into_iter().map(round).collect();
    let mut d = vals(h, 8);
    let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in &mut d {
        *v /= norm;
    }
    let tx = tb(&ctx, &x, &[rows, h]);
    let td = tf(&ctx, &d, &[h]);
    let pass = ctx.begin_concurrent()?;
    ablate(&ctx, &pass, &tx, &td, 0.)?;
    pass.commit_wait()?;
    assert_eq!(tx.to_f32()?, x);
    let pass = ctx.begin_concurrent()?;
    ablate(&ctx, &pass, &tx, &td, 1.5)?;
    pass.commit_wait()?;
    let want = crate::cpu_ref::looped_directional_projection(&x, &d, 1.5);
    close(&tx.to_f32()?, &want, 0.004);
    Ok(())
}
