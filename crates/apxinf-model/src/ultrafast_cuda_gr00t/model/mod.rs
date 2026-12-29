// SPDX-License-Identifier: Apache-2.0
//! GR00T N1.7 scheduling. A single traversal is used for sizing, preparation,
//! eager execution and capture. Only observation-dependent data live in the arena.

use std::sync::Arc;

use apxinf_core::{Error, Result};

use super::backend::{
    add_residual, exact_gelu, project, Access, Array, CudaBuffer, CudaNewBackend, GraphWorkspace,
    Library, Op,
};
use super::weights::Weights;

pub(super) struct Model {
    pub backend: Arc<CudaNewBackend>,
    pub ops: Library,
    pub weights: Weights,
}

pub(super) struct Inputs {
    pub rgb: Array,
    pub controls: CudaBuffer,
    pub state: Array,
    pub ids: Array,
    pub noise: Array,
    pub steps: [Array; 4],
    pub output: Array,
}

pub(super) struct Forward<'a> {
    pub model: &'a Model,
    pub ws: &'a GraphWorkspace,
    pub input: &'a Inputs,
    pub len: usize,
}

impl Forward<'_> {
    fn w(&self, name: &str) -> Result<&Array> {
        self.model.weights.get(name)
    }

    // Allocate outputs at their exact ABI positions. For ReadWrite, the
    // caller supplies the single buffer consumed and updated by the kernel.
    fn apply<const N: usize>(&self, op: Op, rows: usize, inputs: &[&Array]) -> Result<[Array; N]> {
        let spec = op.spec(rows)?;
        let device = self.model.backend.context().device_id();
        let mut outputs = Vec::with_capacity(N);
        for arg in spec.args.iter().filter(|a| a.access == Access::Write) {
            outputs.push(arg.bind(self.ws.allocate(arg.bytes()?, device)?)?);
        }
        let mut src = inputs.iter().copied();
        let mut dst = outputs.iter();
        let mut args = Vec::with_capacity(spec.args.len());
        for binding in spec.args {
            let value = if binding.access == Access::Write {
                dst.next()
            } else {
                src.next()
            };
            args.push(
                value.ok_or_else(|| {
                    Error::Other(format!("missing {op:?} input {}", binding.name))
                })?,
            );
        }
        if src.next().is_some() || outputs.len() != N {
            return Err(Error::Other(format!("unexpected {op:?} argument count")));
        }
        self.model.ops.launch(op, rows, &args)?;
        outputs
            .try_into()
            .map_err(|_| Error::Other(format!("bad {op:?} output count")))
    }

    fn one(&self, op: Op, rows: usize, args: &[&Array]) -> Result<Array> {
        let [output] = self.apply(op, rows, args)?;
        Ok(output)
    }

    fn fixed(&self, op: Op, args: &[&Array]) -> Result<Array> {
        self.one(op, 0, args)
    }

    fn patches(&self) -> Result<Array> {
        let pixels = self.fixed(
            Op::Image,
            &[&self.input.rgb, self.w("resize")?, self.w("rgb")?],
        )?;
        let padded = self.fixed(Op::Pad, &[&pixels])?;
        self.fixed(
            Op::Patch,
            &[
                &padded,
                self.w("patch.w")?,
                self.w("patch.b")?,
                self.w("vision.pos")?,
            ],
        )
    }

    fn vision_block(&self, i: usize, x: &Array, next: &Array) -> Result<(Array, Array)> {
        let w = |s: &str| self.w(&format!("vision.{i}.{s}"));
        let qkv = self.fixed(
            Op::VisionQkv,
            &[
                next,
                w("qkv.w")?,
                w("qkv.b")?,
                self.w("vision.cos")?,
                self.w("vision.sin")?,
            ],
        )?;
        let attn = self.fixed(Op::VisionAttention, &[&qkv])?;
        let out = self.fixed(Op::VisionOut, &[&attn, w("out.w")?, w("out.b")?])?;
        let [residual, act] = self.apply(
            Op::VisionResidual,
            0,
            &[&out, x, w("norm2.w")?, w("norm2.b")?],
        )?;
        let up = self.fixed(
            Op::VisionUp,
            &[&act, w("up.w")?, w("up.b")?, self.w("gelu")?],
        )?;
        let ff = self.fixed(Op::VisionDown, &[&up, w("down.w")?, w("down.b")?])?;
        Ok((residual, ff))
    }

    fn vision(&self) -> Result<(Array, Vec<Array>)> {
        let mut x = self.patches()?;
        let mut next = self.fixed(
            Op::VisionNorm,
            &[&x, self.w("vision.0.norm1.w")?, self.w("vision.0.norm1.b")?],
        )?;
        let mut deep = Vec::with_capacity(3);
        for i in 0..24 {
            let (residual, ff) = self.vision_block(i, &x, &next)?;
            if i < 23 {
                let following = |s: &str| self.w(&format!("vision.{}.{s}", i + 1));
                [x, next] = self.apply(
                    Op::VisionWarm,
                    0,
                    &[
                        &ff,
                        &residual,
                        following("norm1.w")?,
                        following("norm1.b")?,
                        following("qkv.w")?,
                    ],
                )?;
            } else {
                x = add_residual(self.model.backend.context(), residual, &ff)?;
            }
            if matches!(i, 5 | 11 | 17) {
                deep.push(self.merge(&x, deep.len())?);
            }
        }
        let image = self.merge(&x, 3)?;
        let tokens = self.one(
            Op::Embed,
            self.len,
            &[&self.input.ids, self.w("embedding")?, &image],
        )?;
        Ok((tokens, deep))
    }

    fn merge(&self, x: &Array, index: usize) -> Result<Array> {
        let w = |s: &str| self.w(&format!("merge.{index}.{s}"));
        let norm = if index == 3 {
            self.fixed(Op::VisionNorm, &[x, w("norm.w")?, w("norm.b")?])?
                .view(0, &[128, 4096], 4096)?
        } else {
            self.fixed(
                Op::DeepNorm,
                &[&x.view(0, &[128, 4096], 4096)?, w("norm.w")?, w("norm.b")?],
            )?
        };
        let up = self.fixed(Op::MergeUp, &[&norm, w("up.w")?, w("up.b")?])?;
        let act = exact_gelu(self.model.backend.context(), self.ws, &up)?;
        self.fixed(Op::MergeDown, &[&act, w("down.w")?, w("down.b")?])
    }

    fn language(&self, mut x: Array, deep: &[Array]) -> Result<Array> {
        let m = self.len;
        let cos = self.w("text.cos")?.view(0, &[m, 128], 128)?;
        let sin = self.w("text.sin")?.view(0, &[m, 128], 128)?;
        for i in 0..16 {
            let w = |s: &str| self.w(&format!("text.{i}.{s}"));
            let [q, s] = self.apply(Op::QuantQkv, m, &[&x, w("input")?, w("q.inv")?, w("q.w")?])?;
            let qkv = self.one(Op::TextQkv, m, &[&q, w("q.w")?, &s, w("q.s")?])?;
            self.model
                .ops
                .launch(Op::QkNorm, m, &[&qkv, w("qn")?, w("kn")?, &cos, &sin])?;
            let attn = self.one(Op::Causal, m, &[&qkv])?;
            let [q, s] = self.apply(Op::QuantOut, m, &[&attn, w("o.inv")?, w("o.w")?])?;
            let residual = self.one(Op::TextOut, m, &[&q, w("o.w")?, &s, w("o.s")?, &x])?;
            let [q, s] = self.apply(
                Op::QuantUp,
                m,
                &[&residual, w("post")?, w("u.inv")?, w("u.w")?],
            )?;
            let up = self.one(Op::TextUp, m, &[&q, w("u.w")?, &s, w("u.s")?])?;
            x = if i == 0 {
                // The first down projection stays BF16 for activation outliers.
                let act = self.one(Op::Gate, m, &[&up])?;
                let ctx = self.model.backend.context();
                let down = project(ctx, self.ws, &act, w("d.w")?)?;
                add_residual(ctx, down, &residual)?
            } else {
                let [q, s] = self.apply(Op::QuantGate, m, &[&up, w("d.inv")?, w("d.w")?])?;
                let pieces = self.one(Op::TextPieces, m, &[&q, w("d.w")?])?;
                self.one(Op::TextFold, m, &[&pieces, &s, w("d.s")?, &residual])?
            };
            if let Some(extra) = deep.get(i) {
                self.model
                    .ops
                    .launch(Op::Inject, m, &[&x, extra, self.w("image_index")?])?;
            }
        }
        Ok(x)
    }

    fn condition(&self, tokens: &Array) -> Result<Array> {
        let m = self.len;
        let mut x = self.one(
            Op::VlNorm,
            m,
            &[tokens, self.w("vlln.w")?, self.w("vlln.b")?],
        )?;
        for i in 0..4 {
            let w = |s: &str| self.w(&format!("cond.{i}.{s}"));
            let [q, s] = self.apply(
                Op::QuantLayerNorm,
                m,
                &[&x, w("norm1.w")?, w("q.inv")?, w("norm1.b")?],
            )?;
            let qkv = self.one(
                Op::ConditionQkv,
                m,
                &[&q, w("q.w")?, &s, w("q.s")?, w("q.b")?],
            )?;
            let attn = self.one(Op::Condition, m, &[&qkv])?;
            let [q, s] = self.apply(Op::QuantPlain, m, &[&attn, w("o.inv")?])?;
            let residual = self.one(
                Op::ConditionOut,
                m,
                &[&q, w("o.w")?, &s, w("o.s")?, w("o.b")?, &x],
            )?;
            let [q, s] = self.apply(
                Op::QuantLayerNorm,
                m,
                &[&residual, w("norm3.w")?, w("u.inv")?, w("norm3.b")?],
            )?;
            let up = self.one(
                Op::ConditionUp,
                m,
                &[&q, w("u.w")?, &s, w("u.s")?, w("u.b")?],
            )?;
            let [q, s] = self.apply(Op::QuantGelu, m, &[&up, w("d.inv")?, self.w("gelu")?])?;
            let pieces = self.one(Op::ConditionPieces, m, &[&q, w("d.w")?])?;
            x = self.one(
                Op::ConditionFold,
                m,
                &[&pieces, &s, w("d.s")?, &residual, w("d.b")?],
            )?;
        }
        Ok(x)
    }

    fn kv(&self, input: &Array, name: &str, op: Op) -> Result<Array> {
        let m = input.shape()[0];
        let w = |s: &str| self.w(&format!("{name}_kv.{s}"));
        let [q, s] = self.apply(Op::Rotate, m, &[input, w("inv")?])?;
        self.one(op, m, &[&q, w("w")?, &s, w("s")?, w("b")?])
    }

    fn attention(
        &self,
        i: usize,
        x: &Array,
        z: &Array,
        image: &Array,
        text: &Array,
    ) -> Result<Array> {
        let w = |s: &str| self.w(&format!("dit.{i}.{s}"));
        let y = if i.is_multiple_of(2) {
            // K,V are strided views of eight pairs per modality. They belong
            // exclusively to this observation and are reused over all four steps.
            let kv = if i.is_multiple_of(4) { text } else { image };
            let m = kv.shape()[0];
            let offset = (i / 4) * 3072;
            let k = kv.view(offset, &[m, 1536], 24576)?;
            let v = kv.view(offset + 1536, &[m, 1536], 24576)?;
            self.one(
                Op::Cross,
                m,
                &[z, w("q.w")?, w("q.b")?, w("q.s")?, &k, &v, w("o.w")?],
            )?
        } else {
            let qkv = self.fixed(Op::SelfQkv, &[z, w("q.w")?, w("q.b")?, w("q.s")?])?;
            let chunk = |offset| qkv.view(offset, &[41, 1536], 4608);
            self.fixed(
                Op::SelfAttention,
                &[&chunk(0)?, &chunk(1536)?, &chunk(3072)?, w("o.w")?],
            )?
        };
        self.fixed(Op::AttentionOut, &[&y, w("o.w")?, x, w("o.b")?, w("o.s")?])
    }

    fn denoise(
        &self,
        noise: &Array,
        step: &Array,
        state: &Array,
        image: &Array,
        text: &Array,
    ) -> Result<Array> {
        let enc = self.fixed(
            Op::Encode,
            &[noise, self.w("encoder.w")?, self.w("encoder.tau")?, step],
        )?;
        let mut x = self.fixed(
            Op::Join,
            &[
                &enc,
                self.w("join.w")?,
                self.w("join.b")?,
                self.w("join.pos")?,
                state,
            ],
        )?;
        let mut z = self.fixed(
            Op::Ada,
            &[&x, self.w("dit.0.ada")?, step, self.w("dit.0.q.w")?],
        )?;
        for i in 0usize..32 {
            let w = |s: &str| self.w(&format!("dit.{i}.{s}"));
            let residual = self.attention(i, &x, &z, image, text)?;
            let act = self.fixed(Op::PreFf, &[&residual, w("u.w")?])?;
            let up = self.fixed(Op::FfUp, &[&act, w("u.w")?, w("u.b")?, w("u.s")?])?;
            let op = if i == 31 {
                Op::FinalPartial
            } else {
                Op::Partial
            };
            let partial = self.fixed(op, &[&up, w("d.w")?])?;
            if i == 31 {
                x = self.fixed(Op::Sum, &[&partial, &residual, w("d.b")?, w("d.s")?])?;
            } else {
                let op = if i.is_multiple_of(2) {
                    Op::MergeSelf
                } else {
                    Op::MergeCross
                };
                let next = |s: &str| self.w(&format!("dit.{}.{s}", i + 1));
                [x, z] = self.apply(
                    op,
                    0,
                    &[
                        &partial,
                        &residual,
                        w("d.b")?,
                        w("d.s")?,
                        next("ada")?,
                        step,
                        next("q.w")?,
                    ],
                )?;
            }
        }
        let adapted = self.fixed(Op::Adaptive, &[&x, self.w("final.ada")?, step])?;
        let actions = adapted.view(1536, &[40, 1536], 1536)?;
        let hidden = self.fixed(
            Op::DecoderUp,
            &[&actions, self.w("decoder.up.w")?, self.w("decoder.up.b")?],
        )?;
        let velocity = self.fixed(
            Op::DecoderDown,
            &[
                &hidden,
                self.w("decoder.down.w")?,
                self.w("decoder.down.b")?,
            ],
        )?;
        self.fixed(Op::Euler, &[noise, &velocity])
    }

    // Keep the intermediate BF16 rounding of the category-specific
    // matrix product before adding bias, as in the checkpoint's encoder.
    fn state_linear(&self, op: Op, x: &Array, w: &Array, b: &Array) -> Result<Array> {
        let ctx = self.model.backend.context();
        let tmp = project(ctx, self.ws, x, w)?;
        self.fixed(op, &[&tmp, b])
    }

    // Return only the two KV buffers. The denoiser can reuse the storage
    // occupied by the backbone and conditioning intermediates.
    fn observation_kv(&self) -> Result<(Array, Array)> {
        let vl = {
            let (tokens, deep) = self.vision()?;
            let x = self.language(tokens, &deep)?;
            self.condition(&x)?
        };
        let [images, words] = self.apply(Op::Separate, self.len, &[&vl])?;
        let image = self.kv(&images, "image", Op::ImageKv)?;
        let text = self.kv(&words, "text", Op::TextKv)?;
        Ok((image, text))
    }

    pub fn run(&self) -> Result<()> {
        let state = self.fixed(Op::State, &[&self.input.state, self.w("state.bounds")?])?;
        let (image, text) = self.observation_kv()?;
        let st = self.state_linear(
            Op::StateBiasRelu,
            &state,
            self.w("state.1.w")?,
            self.w("state.1.b")?,
        )?;
        let st = self.state_linear(
            Op::StateBias,
            &st,
            self.w("state.2.w")?,
            self.w("state.2.b")?,
        )?;
        let mut actions = self.input.noise.clone();
        for step in &self.input.steps {
            actions = self.denoise(&actions, step, &st, &image, &text)?;
        }
        self.model.ops.launch(
            Op::Decode,
            0,
            &[&actions, self.w("action.bounds")?, &self.input.output],
        )
    }
}
