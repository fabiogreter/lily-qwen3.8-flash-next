//! Small FP32 recurrent-depth operations. No base checkpoint is rewritten.
use super::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};
use anyhow::{Result, ensure};

const SOURCE: &str = include_str!("metal/looped.metal");
pub const MAX_ROWS: usize = 8192;

pub struct Lora {
    pub a: Tensor,
    pub b: Tensor,
    pub gate: Tensor,
    pub hidden: Tensor,
    pub fp32: bool,
    pub scale: f32,
}

impl Lora {
    pub fn encode(
        &self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        y: &Tensor,
    ) -> Result<()> {
        ensure!(
            self.a.shape().len() == 2 && self.b.shape().len() == 2,
            "LoRA matrices must be rank two"
        );
        let k = self.a.shape()[1];
        let r = self.a.shape()[0];
        let n = self.b.shape()[0];
        ensure!(
            k > 0
                && r > 0
                && self.a.dtype() == DType::F32
                && self.b.dtype() == DType::F32
                && self.b.shape() == [n, r]
                && self.gate.dtype() == DType::F32
                && self.gate.numel() == r
                && self.hidden.dtype() == DType::F32
                && matches!(y.dtype(), DType::BF16 | DType::F32),
            "invalid LoRA weights/output"
        );
        let m = x.numel() / k;
        ensure!(
            m > 0
                && x.dtype() == DType::BF16
                && x.numel() == m * k
                && y.numel() == m * n
                && m <= MAX_ROWS,
            "invalid LoRA activation"
        );
        let hidden = self.hidden.view(0, &[m, r])?;
        // Both the base projection and an earlier invocation may still read
        // shared activations/scratch on a concurrent encoder.
        pass.level_barrier(&[x, y, &hidden])?;
        if m > 8 {
            dispatch(
                ctx,
                pass,
                "loop_lora_down_tiled",
                &[x, &self.a, &self.gate, &hidden],
                &[k, r, usize::from(self.fp32), m],
                (r.div_ceil(16), m.div_ceil(8), 1),
                128,
            )?;
        } else {
            dispatch(
                ctx,
                pass,
                "loop_lora_down",
                &[x, &self.a, &self.gate, &hidden],
                &[k, r, usize::from(self.fp32)],
                (r, m, 1),
                32,
            )?;
        }
        pass.level_barrier(&[&hidden, y])?;
        let name = match (y.dtype(), m > 8) {
            (DType::BF16, false) => "loop_lora_up_bf16",
            (DType::BF16, true) => "loop_lora_up_bf16_tiled",
            (_, false) => "loop_lora_up_f32",
            (_, true) => "loop_lora_up_f32_tiled",
        };
        let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
        let (groups, threads) = if m > 8 {
            ((n.div_ceil(16), m.div_ceil(8), 1), 128)
        } else {
            ((n, m, 1), 32)
        };
        let r_arg = u32_bytes(r);
        let n_arg = u32_bytes(n);
        let scale_arg = self.scale.to_le_bytes();
        let m_arg = u32_bytes(m);
        let params: Vec<&[u8]> = if m > 8 {
            vec![&r_arg, &n_arg, &scale_arg, &m_arg]
        } else {
            vec![&r_arg, &n_arg, &scale_arg]
        };
        pass.dispatch_at(
            &pipeline,
            &[hidden.binding(), self.b.binding(), y.binding()],
            &params,
            Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) },
        )?;
        pass.level_barrier(&[&hidden, y])
    }
}

pub fn dispatch(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    buffers: &[&Tensor],
    params: &[usize],
    groups: (usize, usize, usize),
    threads: usize,
) -> Result<()> {
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    let bindings: Vec<_> = buffers.iter().map(|t| t.binding()).collect();
    let bytes: Vec<_> = params.iter().map(|n| u32_bytes(*n)).collect();
    let refs: Vec<&[u8]> = bytes.iter().map(|b| b.as_slice()).collect();
    pass.dispatch_at(
        &pipeline,
        &bindings,
        &refs,
        Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) },
    )
}

pub fn matmul(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    w: &Tensor,
    y: &Tensor,
) -> Result<()> {
    ensure!(w.shape().len() == 2 && w.shape()[1] > 0, "loop matmul weight shape");
    let k = w.shape()[1];
    let n = w.shape()[0];
    let m = x.numel() / k;
    ensure!(
        x.dtype() == DType::F32
            && w.dtype() == DType::F32
            && y.dtype() == DType::F32
            && x.numel() == m * k
            && y.numel() == m * n,
        "loop matmul shape/dtype"
    );
    if m > 8 {
        dispatch(
            ctx,
            pass,
            "loop_matmul_tiled",
            &[x, w, y],
            &[k, n, m],
            (n.div_ceil(16), m.div_ceil(8), 1),
            128,
        )
    } else {
        dispatch(ctx, pass, "loop_matmul", &[x, w, y], &[k, n], (n, m, 1), 32)
    }
}

pub fn ablate(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    direction: &Tensor,
    strength: f32,
) -> Result<()> {
    if strength == 0.0 {
        return Ok(());
    }
    let h = direction.numel();
    ensure!(
        h > 0
            && direction.dtype() == DType::F32
            && strength.is_finite()
            && x.dtype() == DType::BF16
            && x.numel().is_multiple_of(h),
        "ablation activation shape/dtype"
    );
    let pipeline = ctx.pipeline("loop_ablate", SOURCE, MslVersion::V3_1)?;
    pass.level_barrier(&[x])?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), direction.binding()],
        &[&u32_bytes(h), &strength.to_le_bytes()],
        Grid::Threadgroups { groups: (x.numel() / h, 1, 1), threadgroup: (256, 1, 1) },
    )?;
    pass.level_barrier(&[x])
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/looped.rs"]
mod tests;
