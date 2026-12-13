//! Fused Metal kernels for DFlash2 speculative draft post-processing:
//!   1. `topk_bf16`: exact 2-stage descending top-K over `[1, N_PRED, VOCAB]` BF16 logits
//!      (replaces F32 cast + neg + argpartition + take + argsort over 248K vocab).
//!   2. `selector_walk`: single-launch 256-thread CandidateSelector greedy walk
//!      (replaces ~70 tiny eager ops).

use crate::{Array, MetalKernel, MlxDType, Stream, TemplateArg};
use apxinf_core::{Error, Result};
use std::rc::Rc;

const DFLASH_TOPK_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint dflash_float_to_ord(float x) {
    if (metal::isnan(x)) return 0u;
    const uint u = as_type<uint>(x);
    const uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline float dflash_ord_to_float(uint o) {
    const uint mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(o ^ mask);
}
"#;

const DFLASH_SELECTOR_HEADER: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"#;

pub struct DFlashKernels {
    stream: Stream,
    k_topk_s1: MetalKernel,
    k_topk_s2: MetalKernel,
    k_selector: MetalKernel,
}

impl DFlashKernels {
    pub fn new(stream: &Stream) -> Result<Rc<Self>> {
        let k_topk_s1 = MetalKernel::new(
            stream,
            "apxinf_dflash_topk16_s1",
            &["logits"],
            &["part_vals", "part_ids"],
            include_str!("../native/dflash_topk16_stage1.metal"),
            DFLASH_TOPK_HEADER,
        )?;
        let k_topk_s2 = MetalKernel::new(
            stream,
            "apxinf_dflash_topk16_s2",
            &["part_vals", "part_ids"],
            &["out_ids", "out_vals"],
            include_str!("../native/dflash_topk16_stage2.metal"),
            DFLASH_TOPK_HEADER,
        )?;
        let k_selector = MetalKernel::new(
            stream,
            "apxinf_dflash_selector_walk",
            &[
                "cand_ids",
                "unary",
                "h_proj",
                "pred_codebook",
                "succ_codebook",
                "anchor_id",
            ],
            &["out_ids"],
            include_str!("../native/dflash_selector_walk.metal"),
            DFLASH_SELECTOR_HEADER,
        )?;
        Ok(Rc::new(Self {
            stream: stream.clone(),
            k_topk_s1,
            k_topk_s2,
            k_selector,
        }))
    }

    pub fn select(
        &self,
        logits: &Array,
        projection: &Array,
        predecessors: &Array,
        successors: &Array,
        anchor: u32,
    ) -> Result<Array> {
        let [1, rows, vocab] = *logits.shape() else {
            return Err(Error::Contract("DFlash selector needs [1, rows, vocab] logits"));
        };
        if vocab < 16 || vocab > i32::MAX as usize || anchor as usize >= vocab
            || projection.shape() != [rows, 256]
            || predecessors.shape() != [vocab, 256]
            || successors.shape() != [vocab, 256]
        {
            return Err(Error::Contract("DFlash selector requires matching vocabularies and rank 256"));
        }
        let (ids, unary) = self.topk_bf16(logits, 16)?;
        let anchor_id = Array::from_i32(&self.stream, &[1], &[anchor as i32])?;
        self.selector_walk(&ids, &unary, projection, &predecessors.contiguous()?, &successors.contiguous()?, &anchor_id)
    }

    /// Exact descending top-`top_k` over `[1, n_pred, vocab]` BF16 logits.
    /// Returns `(cand_ids [n_pred, top_k] I32, unary [n_pred, top_k] F32)`.
    fn topk_bf16(&self, logits: &Array, top_k: usize) -> Result<(Array, Array)> {
        let [1, n_pred, vocab] = *logits.shape() else {
            return Err(Error::Contract(
                "DFlashKernels::topk_bf16 expects [1, n_pred, vocab] BF16",
            ));
        };
        if logits.dtype() != MlxDType::BF16 || n_pred == 0 || top_k == 0 || top_k > 32 {
            return Err(Error::Contract("DFlashKernels::topk_bf16 invalid args"));
        }
        let blocks = 64usize;
        let n_cand = blocks * top_k;
        let logits_c = logits.contiguous()?;
        let mut s1 = unsafe {
            self.k_topk_s1.call(
                &[logits_c],
                &[
                    (&[n_pred, n_cand], MlxDType::F32),
                    (&[n_pred, n_cand], MlxDType::I32),
                ],
                [256 * blocks, n_pred, 1],
                [256, 1, 1],
                &[
                    ("VOCAB", TemplateArg::Int(vocab as i32)),
                    ("BLOCKS", TemplateArg::Int(blocks as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let part_ids = s1.pop().unwrap();
        let part_vals = s1.pop().unwrap();
        let mut s2 = unsafe {
            self.k_topk_s2.call(
                &[part_vals, part_ids],
                &[
                    (&[n_pred, top_k], MlxDType::I32),
                    (&[n_pred, top_k], MlxDType::F32),
                ],
                [256, n_pred, 1],
                [256, 1, 1],
                &[
                    ("N_CAND", TemplateArg::Int(n_cand as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                ],
            )?
        };
        let out_vals = s2.pop().unwrap();
        let out_ids = s2.pop().unwrap();
        Ok((out_ids, out_vals))
    }

    /// Single-launch CandidateSelector greedy walk returning `[n_pred] U32`.
    #[allow(clippy::too_many_arguments)]
    fn selector_walk(
        &self,
        cand_ids: &Array,
        unary: &Array,
        h_proj: &Array,
        pred_codebook: &Array,
        succ_codebook: &Array,
        anchor_id: &Array,
    ) -> Result<Array> {
        let [n_pred, top_k] = *cand_ids.shape() else {
            return Err(Error::Contract(
                "DFlashKernels::selector_walk expects [n_pred, top_k] cand_ids",
            ));
        };
        let rank = h_proj.shape().last().copied().unwrap_or(0);
        if rank == 0
            || rank % 32 != 0
            || h_proj.dtype() != MlxDType::BF16
            || pred_codebook.dtype() != MlxDType::BF16
            || succ_codebook.dtype() != MlxDType::BF16
        {
            return Err(Error::Contract(
                "DFlashKernels::selector_walk operands violate contract",
            ));
        }
        let h_proj_c = h_proj.contiguous()?;
        let out = unsafe {
            self.k_selector.call(
                &[
                    cand_ids.clone(),
                    unary.clone(),
                    h_proj_c,
                    pred_codebook.clone(),
                    succ_codebook.clone(),
                    anchor_id.clone(),
                ],
                &[(&[n_pred], MlxDType::U32)],
                [256, 1, 1],
                [256, 1, 1],
                &[
                    ("N_PRED", TemplateArg::Int(n_pred as i32)),
                    ("TOPK", TemplateArg::Int(top_k as i32)),
                    ("RANK", TemplateArg::Int(rank as i32)),
                ],
            )?
        };
        Ok(out.into_iter().next().unwrap())
    }
}
