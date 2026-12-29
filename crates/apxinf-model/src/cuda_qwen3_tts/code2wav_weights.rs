//! Lazy-upload BF16 weight store for the speech tokenizer's code2wav decoder.
//!
//! Reads `<checkpoint>/speech_tokenizer/model.safetensors` (all decoder
//! tensors are F32, checkpoint layout) and converts on the host at load:
//!
//! - convolution weights keep the checkpoint layout (`Conv1d` `[out, in, k]`,
//!   `ConvTranspose1d` `[in, out, k]`);
//! - the bias-free attention/MLP matrices are transposed to `[in, out]`, the
//!   `Kn` GEMM operand; the biased projections (`input_proj`, `output_proj`,
//!   ConvNeXt `pwconv*`) keep `[out, in]` and go through `OutputMajor`, which
//!   folds the bias into one rounding;
//! - each RVQ codebook becomes one table `embedding_sum / cluster_usage` with
//!   the reference's two-rounding order;
//! - SnakeBeta's `alpha`/`beta` are stored pre-exponentiated, matching the
//!   reference's `torch.exp` on a BF16 parameter.
//!
//! The quantizer `input_proj` convolutions are decode-dead and skipped.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_cuda_new::{CudaContext as Context, transfers};
use half::bf16;

use super::code2wav_config::*;

pub const DTYPE: DType = DType::BF16;

const EXPECTED_CONSUMED_KEYS: usize = 269;
const EXPECTED_LOADED_TENSORS: usize = 253;
const EXPECTED_LOADED_BYTES: usize = 228_056_450;
const SKIPPED_TAIL: [&str; 2] = [
    "quantizer.rvq_first.input_proj.weight",
    "quantizer.rvq_rest.input_proj.weight",
];

pub struct Weights {
    host: HashMap<String, Tensor>,
    device: HashMap<String, Tensor>,
    total_bytes: usize,
    consumed_keys: usize,
    skipped_keys: usize,
    tensor_keys: usize,
    uploaded: usize,
    upload_elapsed: Duration,
}

impl Weights {
    pub fn load(directory: &Path) -> Result<Self> {
        Self::load_with(directory, |_| Ok(())).map(|(weights, ())| weights)
    }

    pub(super) fn load_with<T>(
        directory: &Path,
        load_companion: impl FnOnce(&HashMap<String, Tensor>) -> Result<T>,
    ) -> Result<(Self, T)> {
        let path = directory.join("speech_tokenizer").join("model.safetensors");
        let t_read = Instant::now();
        let (tensors, _) = apxinf_loader::safetensors::load_native_path(&path)
            .map_err(|error| Error::Other(format!("load {}: {error}", path.display())))?;
        let read_elapsed = t_read.elapsed();
        let companion = load_companion(&tensors)?;

        let t_convert = Instant::now();
        let mut builder = Builder::new(tensors);
        builder.decoder()?;
        let Builder {
            mut source,
            host,
            total_bytes,
            consumed_keys,
            loaded_keys,
        } = builder;

        // Only the two decode-dead quantizer projections may be left over.
        let mut leftover: Vec<String> = source
            .keys()
            .filter(|key| key.starts_with("decoder."))
            .map(|key| key["decoder.".len()..].to_owned())
            .collect();
        leftover.sort();
        if leftover != SKIPPED_TAIL {
            return Err(Error::Other(format!(
                "code2wav weight self-check failed: unexpected leftover decoder keys {leftover:?}"
            )));
        }
        source.clear();

        let convert_elapsed = t_convert.elapsed();
        if std::env::var("APXINF_QWEN3TTS_TIMING").is_ok() {
            eprintln!(
                "[qwen3-tts] code2wav weights load: read={read_elapsed:?} convert={convert_elapsed:?}"
            );
        }
        if total_bytes != EXPECTED_LOADED_BYTES
            || loaded_keys != EXPECTED_LOADED_TENSORS
            || consumed_keys != EXPECTED_CONSUMED_KEYS
        {
            return Err(Error::Other(format!(
                "code2wav weight self-check failed: {loaded_keys} tensors / {consumed_keys} consumed HF keys / {total_bytes} bytes, expected {EXPECTED_LOADED_TENSORS} tensors / {EXPECTED_CONSUMED_KEYS} consumed HF keys / {EXPECTED_LOADED_BYTES} bytes"
            )));
        }
        Ok((
            Self {
                host,
                device: HashMap::new(),
                total_bytes,
                consumed_keys,
                skipped_keys: SKIPPED_TAIL.len(),
                tensor_keys: loaded_keys,
                uploaded: 0,
                upload_elapsed: Duration::ZERO,
            },
            companion,
        ))
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn consumed_keys(&self) -> usize {
        self.consumed_keys
    }

    pub fn skipped_keys(&self) -> usize {
        self.skipped_keys
    }

    pub fn tensor_keys(&self) -> usize {
        self.tensor_keys
    }

    pub fn uploaded_count(&self) -> usize {
        self.uploaded
    }

    pub fn upload_elapsed(&self) -> Duration {
        self.upload_elapsed
    }

    pub fn ensure_fully_uploaded(&self) -> Result<()> {
        let mut missing: Vec<&str> = self.host.keys().map(String::as_str).collect();
        missing.sort();
        if let Some(first) = missing.first() {
            return Err(Error::Other(format!(
                "code2wav decode before upload: {} weight(s) still host-side (first: {first})",
                missing.len()
            )));
        }
        Ok(())
    }

    /// Upload a tensor once and return a shallow clone of the device tensor.
    pub fn get(&mut self, ctx: &Context, key: &str) -> Result<Tensor> {
        if let Some(tensor) = self.device.get(key) {
            return Ok(tensor.clone());
        }
        let t_upload = Instant::now();
        let device = {
            let host = self
                .host
                .get(key)
                .ok_or_else(|| Error::Other(format!("missing code2wav weight {key}")))?;
            transfers::to_cuda_on(ctx, host)?
        };
        self.host.remove(key);
        self.upload_elapsed += t_upload.elapsed();
        self.uploaded += 1;
        self.device.insert(key.to_owned(), device.clone());
        Ok(device)
    }
}

/// Conversion pass over the raw checkpoint map.
struct Builder {
    source: HashMap<String, Tensor>,
    host: HashMap<String, Tensor>,
    total_bytes: usize,
    consumed_keys: usize,
    loaded_keys: usize,
}

impl Builder {
    fn new(source: HashMap<String, Tensor>) -> Self {
        Self {
            source,
            host: HashMap::new(),
            total_bytes: 0,
            consumed_keys: 0,
            loaded_keys: 0,
        }
    }

    fn decoder(&mut self) -> Result<()> {
        self.quantizer()?;
        self.pre_conv()?;
        self.pre_transformer()?;
        self.upsample()?;
        self.decoder_blocks()?;
        Ok(())
    }

    fn quantizer(&mut self) -> Result<()> {
        for codebook in 0..N_Q_SEMANTIC {
            let module = format!("quantizer.rvq_first.vq.layers.{codebook}");
            let table = self.take_table(&module)?;
            self.insert(format!("quant.first.cb{codebook}"), table);
        }
        let out = self.take_bf16(
            "quantizer.rvq_first.output_proj.weight",
            &[CODEBOOK_DIM, CB_DIM, 1],
        )?;
        self.insert("quant.first.out.w".to_owned(), out);

        for codebook in 0..N_Q_REST {
            let module = format!("quantizer.rvq_rest.vq.layers.{codebook}");
            let table = self.take_table(&module)?;
            self.insert(format!("quant.rest.cb{codebook}"), table);
        }
        let out = self.take_bf16(
            "quantizer.rvq_rest.output_proj.weight",
            &[CODEBOOK_DIM, CB_DIM, 1],
        )?;
        self.insert("quant.rest.out.w".to_owned(), out);
        Ok(())
    }

    fn pre_conv(&mut self) -> Result<()> {
        self.take_conv_bias(
            "pre_conv.conv.weight",
            "pre_conv.conv.bias",
            "pre_conv",
            &[LATENT_DIM, CODEBOOK_DIM, 3],
        )
    }

    fn pre_transformer(&mut self) -> Result<()> {
        self.take_major_bias(
            "pre_transformer.input_proj.weight",
            "pre_transformer.input_proj.bias",
            "tf.in",
            &[HIDDEN, LATENT_DIM],
        )?;
        self.take_major_bias(
            "pre_transformer.output_proj.weight",
            "pre_transformer.output_proj.bias",
            "tf.out",
            &[LATENT_DIM, HIDDEN],
        )?;
        self.take_vec("pre_transformer.norm.weight", "tf.norm.w", HIDDEN)?;

        for layer in 0..LAYERS {
            let src = format!("pre_transformer.layers.{layer}");
            let dst = format!("tf.l{layer}");
            self.take_vec(
                &format!("{src}.input_layernorm.weight"),
                &format!("{dst}.iln.w"),
                HIDDEN,
            )?;
            self.take_vec(
                &format!("{src}.post_attention_layernorm.weight"),
                &format!("{dst}.pln.w"),
                HIDDEN,
            )?;
            self.take_kn(
                &format!("{src}.self_attn.q_proj.weight"),
                &format!("{dst}.q.w"),
                HIDDEN,
                HEADS * HEAD_DIM,
            )?;
            self.take_kn(
                &format!("{src}.self_attn.k_proj.weight"),
                &format!("{dst}.k.w"),
                HIDDEN,
                HEADS * HEAD_DIM,
            )?;
            self.take_kn(
                &format!("{src}.self_attn.v_proj.weight"),
                &format!("{dst}.v.w"),
                HIDDEN,
                HEADS * HEAD_DIM,
            )?;
            self.take_kn(
                &format!("{src}.self_attn.o_proj.weight"),
                &format!("{dst}.o.w"),
                HEADS * HEAD_DIM,
                HIDDEN,
            )?;
            self.take_kn(
                &format!("{src}.mlp.gate_proj.weight"),
                &format!("{dst}.gate.w"),
                HIDDEN,
                INTER,
            )?;
            self.take_kn(
                &format!("{src}.mlp.up_proj.weight"),
                &format!("{dst}.up.w"),
                HIDDEN,
                INTER,
            )?;
            self.take_kn(
                &format!("{src}.mlp.down_proj.weight"),
                &format!("{dst}.down.w"),
                INTER,
                HIDDEN,
            )?;
            self.take_vec(
                &format!("{src}.self_attn_layer_scale.scale"),
                &format!("{dst}.lsa.w"),
                HIDDEN,
            )?;
            self.take_vec(
                &format!("{src}.mlp_layer_scale.scale"),
                &format!("{dst}.lsm.w"),
                HIDDEN,
            )?;
        }
        Ok(())
    }

    fn upsample(&mut self) -> Result<()> {
        for (index, factor) in UPSAMPLING_RATIOS.iter().enumerate() {
            let src = format!("upsample.{index}");
            let dst = format!("up{index}");
            self.take_conv_bias(
                &format!("{src}.0.conv.weight"),
                &format!("{src}.0.conv.bias"),
                &format!("{dst}.tc"),
                &[LATENT_DIM, LATENT_DIM, *factor],
            )?;
            self.take_conv_bias(
                &format!("{src}.1.dwconv.conv.weight"),
                &format!("{src}.1.dwconv.conv.bias"),
                &format!("{dst}.dw"),
                &[LATENT_DIM, 1, CONV_KERNEL],
            )?;
            self.take_vec(
                &format!("{src}.1.norm.weight"),
                &format!("{dst}.ln.w"),
                LATENT_DIM,
            )?;
            self.take_vec(
                &format!("{src}.1.norm.bias"),
                &format!("{dst}.ln.b"),
                LATENT_DIM,
            )?;
            self.take_major_bias(
                &format!("{src}.1.pwconv1.weight"),
                &format!("{src}.1.pwconv1.bias"),
                &format!("{dst}.p1"),
                &[4 * LATENT_DIM, LATENT_DIM],
            )?;
            self.take_major_bias(
                &format!("{src}.1.pwconv2.weight"),
                &format!("{src}.1.pwconv2.bias"),
                &format!("{dst}.p2"),
                &[LATENT_DIM, 4 * LATENT_DIM],
            )?;
            self.take_vec(
                &format!("{src}.1.gamma"),
                &format!("{dst}.gamma"),
                LATENT_DIM,
            )?;
        }
        Ok(())
    }

    fn decoder_blocks(&mut self) -> Result<()> {
        self.take_conv_bias(
            "decoder.0.conv.weight",
            "decoder.0.conv.bias",
            "dec0",
            &[DECODER_DIM, LATENT_DIM, CONV_KERNEL],
        )?;
        for block in 1..=UPSAMPLE_RATES.len() {
            let in_dim = DECODER_DIM >> (block - 1);
            let out_dim = DECODER_DIM >> block;
            let rate = UPSAMPLE_RATES[block - 1];
            let src = format!("decoder.{block}.block");
            let dst = format!("dec{block}");
            self.take_snake(
                &format!("{src}.0.alpha"),
                &format!("{src}.0.beta"),
                &format!("{dst}.snake0"),
                in_dim,
            )?;
            self.take_conv_bias_channels(
                &format!("{src}.1.conv.weight"),
                &format!("{src}.1.conv.bias"),
                &format!("{dst}.tc"),
                &[in_dim, out_dim, 2 * rate],
                out_dim,
            )?;
            for slot in 0..RESIDUAL_DILATIONS.len() {
                let unit = format!("{src}.{}", 2 + slot);
                let prefix = format!("{dst}.ru{slot}");
                self.take_snake(
                    &format!("{unit}.act1.alpha"),
                    &format!("{unit}.act1.beta"),
                    &format!("{prefix}.a1"),
                    out_dim,
                )?;
                self.take_conv_bias(
                    &format!("{unit}.conv1.conv.weight"),
                    &format!("{unit}.conv1.conv.bias"),
                    &format!("{prefix}.c1"),
                    &[out_dim, out_dim, CONV_KERNEL],
                )?;
                self.take_snake(
                    &format!("{unit}.act2.alpha"),
                    &format!("{unit}.act2.beta"),
                    &format!("{prefix}.a2"),
                    out_dim,
                )?;
                self.take_conv_bias(
                    &format!("{unit}.conv2.conv.weight"),
                    &format!("{unit}.conv2.conv.bias"),
                    &format!("{prefix}.c2"),
                    &[out_dim, out_dim, 1],
                )?;
            }
        }
        let tail_dim = DECODER_DIM >> UPSAMPLE_RATES.len();
        self.take_snake("decoder.5.alpha", "decoder.5.beta", "dec5", tail_dim)?;
        self.take_conv_bias(
            "decoder.6.conv.weight",
            "decoder.6.conv.bias",
            "dec6",
            &[1, tail_dim, CONV_KERNEL],
        )?;
        Ok(())
    }

    fn take(&mut self, key: &str, dims: &[usize]) -> Result<Tensor> {
        let full = format!("decoder.{key}");
        let tensor = self
            .source
            .remove(&full)
            .ok_or_else(|| Error::Other(format!("missing code2wav weight {full}")))?;
        if tensor.dtype() != DType::F32 {
            return Err(Error::Other(format!(
                "code2wav weight {full} has dtype {}, expected F32",
                tensor.dtype()
            )));
        }
        if tensor.shape().dims() != dims {
            return Err(Error::Other(format!(
                "code2wav weight {full} shape {:?}, expected {dims:?}",
                tensor.shape().dims()
            )));
        }
        self.consumed_keys += 1;
        Ok(tensor)
    }

    fn insert(&mut self, key: String, tensor: Tensor) {
        self.total_bytes += tensor.size_in_bytes();
        self.loaded_keys += 1;
        self.host.insert(key, tensor);
    }

    fn take_bf16(&mut self, key: &str, dims: &[usize]) -> Result<Tensor> {
        let tensor = self.take(key, dims)?;
        to_bf16(&tensor)
    }

    fn take_vec(&mut self, key: &str, dst: &str, width: usize) -> Result<()> {
        let tensor = self.take_bf16(key, &[width])?;
        self.insert(dst.to_owned(), tensor);
        Ok(())
    }

    fn take_conv_bias(
        &mut self,
        weight_key: &str,
        bias_key: &str,
        dst: &str,
        dims: &[usize],
    ) -> Result<()> {
        self.take_conv_bias_channels(weight_key, bias_key, dst, dims, dims[0])
    }

    fn take_conv_bias_channels(
        &mut self,
        weight_key: &str,
        bias_key: &str,
        dst: &str,
        dims: &[usize],
        bias_channels: usize,
    ) -> Result<()> {
        let weight = self.take_bf16(weight_key, dims)?;
        self.insert(format!("{dst}.w"), weight);
        self.take_vec(bias_key, &format!("{dst}.b"), bias_channels)
    }

    fn take_kn(&mut self, key: &str, dst: &str, in_dim: usize, out_dim: usize) -> Result<()> {
        let tensor = self.take(key, &[out_dim, in_dim])?;
        let transposed = to_bf16_kn(&tensor, out_dim, in_dim)?;
        self.insert(dst.to_owned(), transposed);
        Ok(())
    }

    fn take_major_bias(
        &mut self,
        weight_key: &str,
        bias_key: &str,
        dst: &str,
        dims: &[usize],
    ) -> Result<()> {
        let weight = self.take_bf16(weight_key, dims)?;
        self.insert(format!("{dst}.w"), weight);
        self.take_vec(bias_key, &format!("{dst}.b"), dims[0])
    }

    fn take_table(&mut self, module: &str) -> Result<Tensor> {
        let sum = self.take(
            &format!("{module}._codebook.embedding_sum"),
            &[CB_SIZE, CB_DIM],
        )?;
        let usage = self.take(&format!("{module}._codebook.cluster_usage"), &[CB_SIZE])?;
        codebook_table(&sum, &usage)
    }

    fn take_snake(
        &mut self,
        alpha_key: &str,
        beta_key: &str,
        dst: &str,
        channels: usize,
    ) -> Result<()> {
        let alpha = self.take(alpha_key, &[channels])?;
        let beta = self.take(beta_key, &[channels])?;
        let alpha = snake_exp(&alpha)?;
        let beta = snake_exp(&beta)?;
        self.insert(format!("{dst}.a"), alpha);
        self.insert(format!("{dst}.b"), beta);
        Ok(())
    }
}

/// F32 -> BF16 with round-to-nearest-even, the same cast the reference's
/// `from_pretrained(..., torch_dtype=bfloat16)` performs.
fn to_bf16(tensor: &Tensor) -> Result<Tensor> {
    let source = tensor.as_f32()?;
    let data: Vec<bf16> = source.iter().map(|value| bf16::from_f32(*value)).collect();
    Tensor::from_bf16(tensor.shape().clone(), &data)
        .map_err(|error| Error::Other(format!("bf16 cast: {error}")))
}

/// `[out, in]` F32 -> `[in, out]` BF16.
fn to_bf16_kn(tensor: &Tensor, out_dim: usize, in_dim: usize) -> Result<Tensor> {
    let source = tensor.as_f32()?;
    let mut data = vec![bf16::ZERO; in_dim * out_dim];
    for row in 0..out_dim {
        for col in 0..in_dim {
            data[col * out_dim + row] = bf16::from_f32(source[row * in_dim + col]);
        }
    }
    Tensor::from_bf16(Shape::new(vec![in_dim, out_dim]), &data)
        .map_err(|error| Error::Other(format!("bf16 transpose: {error}")))
}

/// `embedding_sum / clamp(cluster_usage, min=1e-5)` with the reference's
/// rounding order: both operands reach BF16 first, then the quotient rounds.
fn codebook_table(sum: &Tensor, usage: &Tensor) -> Result<Tensor> {
    let sums = sum.as_f32()?;
    let usages = usage.as_f32()?;
    let floor = bf16::from_f32(CB_EPSILON).to_f32();
    let mut data = vec![bf16::ZERO; CB_SIZE * CB_DIM];
    for entry in 0..CB_SIZE {
        let raw = bf16::from_f32(usages[entry]).to_f32();
        let divisor = if raw < floor { floor } else { raw };
        for column in 0..CB_DIM {
            let numerator = bf16::from_f32(sums[entry * CB_DIM + column]).to_f32();
            data[entry * CB_DIM + column] = bf16::from_f32(numerator / divisor);
        }
    }
    Tensor::from_bf16(Shape::new(vec![CB_SIZE, CB_DIM]), &data)
        .map_err(|error| Error::Other(format!("codebook table: {error}")))
}

/// `exp` of a BF16 parameter, rounded back to BF16.
fn snake_exp(tensor: &Tensor) -> Result<Tensor> {
    let source = tensor.as_f32()?;
    let data: Vec<bf16> = source
        .iter()
        .map(|value| bf16::from_f32(bf16::from_f32(*value).to_f32().exp()))
        .collect();
    Tensor::from_bf16(tensor.shape().clone(), &data)
        .map_err(|error| Error::Other(format!("snake exp: {error}")))
}
