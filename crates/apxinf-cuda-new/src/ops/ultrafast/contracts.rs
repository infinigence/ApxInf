// SPDX-License-Identifier: Apache-2.0
//! Map fixed binding signatures to mathematical contracts. The same mapping
//! drives the feature-independent documentation check. With the feature on,
//! adding a signature to the AOT catalog requires an exhaustive match here.

macro_rules! contracts {
    (existing { $($old:ident => $($a:ident)|+,)* }
     registered { $($id:ident => $($b:ident)|+,)* }) => {
        #[cfg(test)]
        pub(crate) const DOC_IDS: &[&str] = &[$(stringify!($id)),*];

        #[cfg(feature = "ultrafast")]
        impl super::Op {
            /// Semantic identifier in cuda-operator.md. A launch shape, weight
            /// tile or prefetch operand does not introduce another semantic.
            pub const fn doc_id(self) -> &'static str {
                match self {
                    $($(Self::$a)|+ => stringify!($old),)*
                    $($(Self::$b)|+ => stringify!($id),)*
                }
            }
        }
    };
}

contracts! {
    existing {
        gemm => TextQkv | TextUp,
        gemm_bias => VisionDown | MergeUp | MergeDown | VisionOut | ImageKv | TextKv | ConditionQkv | ConditionUp | SelfQkv | DecoderDown,
        gemm_bias_residual => ConditionOut | AttentionOut,
        attention => VisionAttention | Causal | Condition,
    }
    registered {
        // Existing fixed operations without individual catalog markers.
        elementwise_add => StateBias,
        BiasActivation => StateBiasRelu,
        Norm => VisionNorm | DeepNorm | VlNorm,
        FusedAddNorm => VisionResidual | VisionWarm,
        Swiglu => Gate,
        EulerUpdate => Euler,

        // Contracts with additional caller-visible math or intermediate results.
        RgbResizeTemporalPatches => Image,
        RangeNormalizePad => State,
        CropRangeDecode => Decode,
        TemporalPatchChannelPad => Pad,
        StagedLinearPosition => Patch,
        LinearRotaryQkv => VisionQkv,
        LinearBf16Lookup => VisionUp,
        InterleaveEmbeddings => Embed,
        IndexedRowAdd => Inject,
        SeparateModalities => Separate,
        PackedQkRmsRotary => QkNorm,
        HadamardRowI8 => QuantPlain | QuantOut | Rotate,
        RmsHadamardRowI8 => QuantQkv | QuantUp,
        LayerHadamardRowI8 => QuantLayerNorm,
        GatedHadamardRowI8 => QuantGate,
        LookupHadamardRowI8 => QuantGelu,
        RowChannelI8Residual => TextOut,
        Int8DotPartials => TextPieces | ConditionPieces,
        ScaledInt32FoldResidual => TextFold | ConditionFold,
        LinearStepSilu => Encode,
        PrependLinearPosition => Join,
        StepAdaptiveLayerNorm => Ada | Adaptive,
        ScaledLayerNormE4m3 => PreFf,
        ScaledGeluE4m3 => FfUp,
        E4m3DotPartials => Partial | FinalPartial,
        ScaledFoldResidual => Sum,
        ScaledFoldResidualAdaptive => MergeSelf | MergeCross,
        AttentionE4m3 => SelfAttention,
        ProjectedAttentionE4m3 => Cross,
        StagedLinearBiasRelu => DecoderUp,
    }
}
