//! Parity tests against HuggingFace reference fixtures.
//!
//! Everything is `#[ignore]`-gated and driven by env vars so the suite only
//! runs on the GPU host with the fixtures present:
//!
//! - `APXINF_QWEN3ASR_FIXTURES`: dir holding the npy reference fixtures.
//! - `APXINF_QWEN3ASR_CHECKPOINT`: converted checkpoint dir.
//!
//! There are no default paths: a run without both variables reports the
//! missing one instead of silently skipping.

use std::path::{Path, PathBuf};

use apxinf_core::{Error, Result, Shape, Tensor};
use apxinf_cuda_new::CudaBuffer;
use apxinf_cuda_new::CudaContext as Context;

use super::config::*;
use super::model::decoder::{self, Decoder, DecoderStages, KvCaches, PrefillWorkspace};
use super::model::encoder::{self, EncoderStages};
use super::model::frontend::Frontend;
use super::model::Qwen3AsrModel;
use super::weights::{DTYPE, Weights};
use apxinf_model_api::asr_trait::{AsrRequest, AsrSpec, AsrTrait};

fn env_dir(variable: &str) -> PathBuf {
    std::env::var(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|_| panic!("{variable} must point at the reference data"))
}

fn fixtures_dir() -> PathBuf {
    env_dir("APXINF_QWEN3ASR_FIXTURES")
}

fn checkpoint_dir() -> PathBuf {
    env_dir("APXINF_QWEN3ASR_CHECKPOINT")
}

fn require(path: &Path) -> Result<()> {
    if path.exists() {
        Ok(())
    } else {
        Err(Error::Other(format!(
            "fixture {} is missing; set APXINF_QWEN3ASR_FIXTURES",
            path.display()
        )))
    }
}

/// One npy file: shape, fortran-order flag, and f32-decoded data.
struct Npy {
    data: Vec<f32>,
    shape: Vec<usize>,
    fortran: bool,
}

impl Npy {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Other(format!("read {}: {e}", path.display())))?;
        let magic: &[u8] = b"\x93NUMPY";
        if bytes.len() < 10 || &bytes[..6] != magic {
            return Err(Error::Other(format!("{}: not an npy file", path.display())));
        }
        let (header_len, data_start) = match bytes[6] {
            1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
            2 => (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            ),
            v => return Err(Error::Other(format!("{}: npy version {v}", path.display()))),
        };
        let header = std::str::from_utf8(&bytes[data_start..data_start + header_len])
            .map_err(|e| Error::Other(format!("{}: npy header utf8: {e}", path.display())))?;
        let descr = header
            .split("'descr':")
            .nth(1)
            .and_then(|rest| rest.split('\'').nth(1))
            .ok_or_else(|| Error::Other(format!("{}: descr missing", path.display())))?
            .to_owned();
        let fortran = header.contains("'fortran_order': True");
        let shape_text = header
            .split("'shape':")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .unwrap_or("")
            .trim_start_matches([' ', '('])
            .to_owned();
        let shape: Vec<usize> = shape_text
            .split(',')
            .filter_map(|token| token.trim().parse::<usize>().ok())
            .collect();
        let body = &bytes[data_start + header_len..];
        let count: usize = shape.iter().product();
        let data: Vec<f32> = match descr.as_str() {
            "<f4" | "|f4" => body
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "<f2" | "|f2" => body
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            "<i8" | "|i8" => body
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect(),
            other => {
                return Err(Error::Other(format!(
                    "{}: unsupported descr {other}",
                    path.display()
                )))
            }
        };
        if data.len() != count {
            return Err(Error::Other(format!(
                "{}: {} elements, header says {count}",
                path.display(),
                data.len()
            )));
        }
        Ok(Self { data, shape, fortran })
    }

    /// Row-major element access with fortran-order decoding.
    fn at(&self, index: &[usize]) -> f32 {
        assert_eq!(index.len(), self.shape.len(), "npy index rank mismatch");
        let mut offset = 0usize;
        if self.fortran {
            // Column-major: axis strides are [1, d0, d0*d1, ...].
            let mut stride = 1usize;
            for (axis, &idx) in index.iter().enumerate() {
                offset += idx * stride;
                stride *= self.shape[axis];
            }
        } else {
            // Row-major: axis strides are [prod(d[1..]), ..., d[-1], 1].
            let mut stride = 1usize;
            for axis in (0..index.len()).rev() {
                offset += index[axis] * stride;
                stride *= self.shape[axis];
            }
        }
        self.data[offset]
    }
}

/// Raw f32 little-endian waveform file (480000 samples).
fn load_waveform(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::Other(format!("read {}: {e}", path.display())))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_bf16(ctx: &Context, tensor: &Tensor) -> Result<Vec<f32>> {
    // A device-wide barrier, not just the context's own stream: the synchronous
    // cudaMemcpy runs on the legacy default stream, which has no implicit order
    // against this crate's non-blocking stream, so draining only that stream
    // lets the D2H read observe a buffer still being written (which showed up
    // as a few randomly all-zero rows). See the `transfers::synchronize_device`
    // doc comment.
    apxinf_cuda_new::transfers::synchronize_device()
        .map_err(|e| Error::Other(format!("device sync: {e}")))?;
    ctx.synchronize().map_err(|e| Error::Other(format!("sync: {e}")))?;
    let mut bytes = vec![0u8; tensor.numel() * 2];
    CudaBuffer::from_tensor(tensor)
        .map_err(Error::Cuda)?
        .copy_to_host(&mut bytes)
        .map_err(|e| Error::Other(format!("readback: {e}")))?;
    Ok(bytes
        .chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

/// Print diff stats and assert all values are finite with max abs error below
/// `tol`.
fn assert_close(label: &str, ours: &[f32], reference: &[f32], tol: f32) {
    assert_eq!(
        ours.len(),
        reference.len(),
        "{label}: element count {} vs {}",
        ours.len(),
        reference.len()
    );
    for (name, values) in [("actual", ours), ("reference", reference)] {
        if let Some((i, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            panic!("{label}: {name} value at [{i}] is not finite: {value}");
        }
    }
    let (max_err, mean, max_at) = stats(ours, reference);
    println!(
        "{label}: max |err| = {max_err:.4} at [{max_at}], mean |err| = {mean:.5} (tol {tol})"
    );
    assert!(
        max_err.is_finite() && max_err <= tol,
        "{label}: max |err| {max_err:.4} at [{max_at}] exceeds tol {tol}"
    );
}

/// (max abs err, mean abs err, argmax err index) without asserting.
fn stats(ours: &[f32], reference: &[f32]) -> (f32, f64, usize) {
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    let mut max_at = 0usize;
    for (i, (a, b)) in ours.iter().zip(reference).enumerate() {
        let err = (a - b).abs();
        if !err.is_finite() {
            return (f32::INFINITY, f64::INFINITY, i);
        }
        if err > max_err {
            max_err = err;
            max_at = i;
        }
        sum_err += err as f64;
    }
    (max_err, sum_err / ours.len().max(1) as f64, max_at)
}

/// The comparator must reject NaN/Inf in either input instead of silently
/// keeping `max_err == 0.0`.
#[test]
fn assert_close_rejects_non_finite_values() {
    use std::panic::catch_unwind;
    assert_close("finite", &[1.0, 2.0], &[1.0, 2.0], 1e-6);
    assert!(
        catch_unwind(|| assert_close("nan_actual", &[1.0, f32::NAN], &[1.0, 1.0], 1.0)).is_err(),
        "NaN in actual values must fail the comparator"
    );
    assert!(
        catch_unwind(|| assert_close("nan_reference", &[1.0, 1.0], &[1.0, f32::NAN], 1.0)).is_err(),
        "NaN in reference values must fail the comparator"
    );
    assert!(
        catch_unwind(|| assert_close(
            "inf_actual",
            &[1.0, f32::INFINITY],
            &[1.0, 1.0],
            1.0
        ))
        .is_err(),
        "Inf in actual values must fail the comparator"
    );
    assert!(
        catch_unwind(|| assert_close(
            "inf_reference",
            &[1.0, 1.0],
            &[1.0, f32::NEG_INFINITY],
            1.0
        ))
        .is_err(),
        "Inf in reference values must fail the comparator"
    );
}

/// 30 s speech fixture (`f32`, 16 kHz) inside the fixture directory.
fn waveform_path() -> PathBuf {
    let path = fixtures_dir().join("waveform_speech_30s.f32");
    require(&path).unwrap();
    path
}

struct Runtime {
    ctx: Context,
    weights: Weights,
    frontend: Frontend,
}

fn runtime() -> Runtime {
    let ctx = Context::new_with_autotune(0, false).map_err(Error::Cuda).unwrap();
    let mut weights = Weights::load(&checkpoint_dir()).unwrap();
    let frontend = Frontend::load(&mut weights, &ctx).unwrap();
    Runtime { ctx, weights, frontend }
}

#[test]
#[ignore]
fn qwen3_asr_mel_matches_hf() {
    let fixtures = fixtures_dir();
    let mel_npy = fixtures.join("mel_f16.npy");
    require(&mel_npy).unwrap();
    let reference = Npy::load(&mel_npy).unwrap();
    // HF layout [1, 128, 3000] (mels-major); ours is [3000, 128].
    assert_eq!(reference.shape, vec![1, MEL_BINS, FRAMES]);

    let rt = runtime();
    let waveform = load_waveform(&waveform_path()).unwrap();
    assert_eq!(waveform.len(), SAMPLES);
    let host = Tensor::from_f32(vec![SAMPLES], &waveform).unwrap();
    let wave_dev = apxinf_cuda_new::transfers::to_cuda(&host, rt.ctx.device_id()).unwrap();
    let valid = valid_frames(SAMPLES);
    let mel = rt.frontend.run(&rt.ctx, &wave_dev, valid).unwrap();

    let ours = read_bf16(&rt.ctx, &mel).unwrap();
    let mut reference_t = vec![0.0f32; FRAMES * MEL_BINS];
    for f in 0..FRAMES {
        for m in 0..MEL_BINS {
            reference_t[f * MEL_BINS + m] = reference.at(&[0, m, f]);
        }
    }
    assert_close("mel", &ours, &reference_t, 0.03);
}

#[test]
#[ignore]
fn qwen3_asr_pos_emb_readback() {
    // Isolated check: the device upload + readback of audio.pos_emb must
    // return the sinusoid table (row 0 = [0..0, 1..1]).
    let mut rt = runtime();
    let pos_emb = rt.weights.get(&rt.ctx, "audio.pos_emb").unwrap();
    assert_eq!(pos_emb.shape().dims(), vec![POST_CNN_TIME, ENC_DMODEL]);
    let pos = read_bf16(&rt.ctx, &pos_emb).unwrap();
    println!("pos row0 head: {:?}", &pos[..8]);
    println!("pos row0 tail: {:?}", &pos[ENC_DMODEL - 8..ENC_DMODEL]);
    for v in &pos[..ENC_DMODEL / 2] {
        assert!(*v == 0.0, "sin half of row 0 must be zero, got {v}");
    }
    for v in &pos[ENC_DMODEL / 2..ENC_DMODEL] {
        assert!(*v == 1.0, "cos half of row 0 must be one, got {v}");
    }
}

#[test]
#[ignore]
fn qwen3_asr_encoder_stages_match_hf() {
    let fixtures = fixtures_dir();
    for name in ["conv2d3_out.npy", "layer0_in.npy", "audio_embeds.npy", "projected.npy"] {
        require(&fixtures.join(name)).unwrap();
    }

    let mut rt = runtime();
    let waveform = load_waveform(&waveform_path()).unwrap();
    assert_eq!(waveform.len(), SAMPLES);
    let host = Tensor::from_f32(vec![SAMPLES], &waveform).unwrap();
    let wave_dev = apxinf_cuda_new::transfers::to_cuda(&host, rt.ctx.device_id()).unwrap();
    let valid = valid_frames(SAMPLES);
    let mel = rt.frontend.run(&rt.ctx, &wave_dev, valid).unwrap();

    let mut stages = EncoderStages {
        conv3_out: rt.ctx.allocate_output(Shape::new(vec![1]), super::weights::DTYPE).unwrap(),
        conv_out: rt.ctx.allocate_output(Shape::new(vec![1]), super::weights::DTYPE).unwrap(),
        packed: rt.ctx.allocate_output(Shape::new(vec![1]), super::weights::DTYPE).unwrap(),
        ln_post: rt.ctx.allocate_output(Shape::new(vec![1]), super::weights::DTYPE).unwrap(),
    };
    // encode now takes a persistent workspace (reused across calls when the
    // signature matches); the test passes None so it is built for
    // (valid, 390) on the spot.
    let mut ws = None;
    let encoded =
        encoder::encode(&rt.ctx, &mut rt.weights, &mut ws, &mel, valid, Some(&mut stages))
            .unwrap();
    assert_eq!(encoded.n, 390);

    // conv3: fixture [30, 13, 7680] uses HF columns d = c*16 + f; ours are
    // n = f*480 + c. Permute the fixture columns into our order.
    let conv_ref = Npy::load(&fixtures.join("conv2d3_out.npy")).unwrap();
    assert_eq!(
        conv_ref.shape,
        vec![N_CHUNKS, POST_CNN_TIME, CONV_CH * FREQ_BINS]
    );
    let ours_conv = read_bf16(&rt.ctx, &stages.conv3_out).unwrap();
    let mut conv_perm = vec![0.0f32; ours_conv.len()];
    for row in 0..N_CHUNKS * POST_CNN_TIME {
        for n in 0..CONV_CH * FREQ_BINS {
            let c = n % CONV_CH;
            let f = n / CONV_CH;
            let d = c * FREQ_BINS + f;
            conv_perm[row * CONV_CH * FREQ_BINS + n] =
                conv_ref.at(&[row / POST_CNN_TIME, row % POST_CNN_TIME, d]);
        }
    }
    assert_close("conv3", &ours_conv, &conv_perm, 0.25);

    // conv_out gemm: expected = layer0_in - sinusoids (t within chunk).
    let packed_ref = Npy::load(&fixtures.join("layer0_in.npy")).unwrap();
    assert_eq!(packed_ref.shape, vec![390, ENC_DMODEL]);
    let ours_conv_out = read_bf16(&rt.ctx, &stages.conv_out).unwrap();
    let mut conv_out_ref = vec![0.0f32; 390 * ENC_DMODEL];
    {
        let half = ENC_DMODEL / 2;
        let inc = (10000.0f64).ln() / (half - 1) as f64;
        let inv: Vec<f64> = (0..half).map(|i| (-inc * i as f64).exp()).collect();
        for row in 0..390 {
            let t = row % POST_CNN_TIME;
            for c in 0..ENC_DMODEL {
                let angle = t as f64 * inv[c % half];
                let pos = if c < half { angle.sin() } else { angle.cos() };
                conv_out_ref[row * ENC_DMODEL + c] =
                    packed_ref.data[row * ENC_DMODEL + c] - pos as f32;
            }
        }
    }
    assert_close("conv_out", &ours_conv_out, &conv_out_ref, 0.35);

    // packed input to layer 0.
    let ours_packed = read_bf16(&rt.ctx, &stages.packed).unwrap();
    {
        // Diagnostics: implied pos = ours_packed - ours_conv_out per row.
        let i = 142_687usize;
        let (row, col) = (i / ENC_DMODEL, i % ENC_DMODEL);
        let t = row % POST_CNN_TIME;
        let implied_pos: Vec<f32> = ours_packed
            .iter()
            .zip(ours_conv_out.iter())
            .map(|(p, c)| p - c)
            .collect();
        let half = ENC_DMODEL / 2;
        let inc = (10000.0f64).ln() / (half - 1) as f64;
        let angle = t as f64 * (-inc * (col % half) as f64).exp();
        let expected_pos =
            (if col < half { angle.sin() } else { angle.cos() }) as f32;
        println!(
            "diag[{i}] row={row} col={col} t={t}: packed={:.4} conv_out={:.4} ref={:.4} \
             implied_pos={:.4} expected_pos={:.4}",
            ours_packed[i], ours_conv_out[i], packed_ref.data[i], implied_pos[i], expected_pos
        );
        let big = implied_pos
            .iter()
            .zip(0..)
            .filter(|(v, _)| v.abs() > 1.5)
            .count();
        let pos_rows: Vec<f32> = implied_pos[..ENC_DMODEL].to_vec();
        println!(
            "implied_pos rows>1.5: {big}/390*1024; first row head: {:?}",
            &pos_rows[..8]
        );
        // implied pos of row r should equal pos[r % 13]: check per-row max dev.
        let mut worst = 0.0f32;
        let mut worst_row = 0usize;
        for r in 0..390 {
            let tr = r % POST_CNN_TIME;
            for c in 0..ENC_DMODEL {
                let a = tr as f64 * (-inc * (c % half) as f64).exp();
                let exp = (if c < half { a.sin() } else { a.cos() }) as f32;
                let dev = (implied_pos[r * ENC_DMODEL + c] - exp).abs();
                if dev > worst {
                    worst = dev;
                    worst_row = r;
                }
            }
        }
        println!("implied_pos worst dev {worst} at row {worst_row}");
    }
    assert_close("packed", &ours_packed, &packed_ref.data, 0.3);

    // ln_post output (== HF `audio_embeds` before the projector).
    let ln_ref = Npy::load(&fixtures.join("audio_embeds.npy")).unwrap();
    assert_eq!(ln_ref.shape, vec![390, ENC_DMODEL]);
    let ours_ln = read_bf16(&rt.ctx, &stages.ln_post).unwrap();
    assert_close("ln_post", &ours_ln, &ln_ref.data, 0.6);

    // projector output.
    let proj_ref = Npy::load(&fixtures.join("projected.npy")).unwrap();
    assert_eq!(proj_ref.shape, vec![390, OUTPUT_DIM]);
    let ours_proj = read_bf16(&rt.ctx, &encoded.projected).unwrap();
    assert_close("projected", &ours_proj, &proj_ref.data, 0.6);
}

#[test]
#[ignore]
fn qwen3_asr_prompt_matches_hf() {
    let fixtures = fixtures_dir();
    let prompt_ref = Npy::load(&fixtures.join("input_ids.npy")).unwrap();
    assert_eq!(prompt_ref.shape, vec![408]);
    let reference: Vec<u32> = prompt_ref.data.iter().map(|&v| v as u32).collect();

    let mut ours = prompt_prefix();
    ours.extend((0..390).map(|_| AUDIO_TOKEN));
    ours.extend(prompt_suffix("Chinese").unwrap());
    assert_eq!(ours, reference, "hard-coded prompt template diverges from HF");
}

#[test]
#[ignore]
fn qwen3_asr_decoder_prefill_match_hf() {
    let fixtures = fixtures_dir();
    for name in [
        "input_ids.npy",
        "projected.npy",
        "dec_in.npy",
        "dec_layer0.npy",
        "dec_layer27.npy",
        "dec_final.npy",
    ] {
        require(&fixtures.join(name)).unwrap();
    }
    let ids_npy = Npy::load(&fixtures.join("input_ids.npy")).unwrap();
    assert_eq!(ids_npy.shape, vec![408]);
    let ids: Vec<i32> = ids_npy.data.iter().map(|&v| v as i32).collect();
    let proj_npy = Npy::load(&fixtures.join("projected.npy")).unwrap();
    assert_eq!(proj_npy.shape, vec![390, OUTPUT_DIM]);

    let mut rt = runtime();
    let mut caches = KvCaches::alloc(&rt.ctx).unwrap();
    let decoder = Decoder::new();

    // Embed + splice the projected audio, then compare with HF `dec_in`.
    // prefill intermediates go into the persistent PrefillWorkspace, built
    // for T=408 on the spot.
    let mut ws = PrefillWorkspace::alloc(&rt.ctx, ids.len()).unwrap();
    decoder.embed_into(&rt.ctx, &mut rt.weights, &ids, &mut ws).unwrap();
    {
        let data: Vec<half::bf16> = proj_npy
            .data
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        let host = Tensor::from_bf16(vec![390, OUTPUT_DIM], &data).unwrap();
        let proj = apxinf_cuda_new::transfers::to_cuda_on(&rt.ctx, &host).unwrap();
        let dest = decoder::view_rows(&ws.hidden[0], 9, 390, OUTPUT_DIM).unwrap();
        apxinf_cuda_new::transfers::copy_cuda_to_cuda(&rt.ctx, &proj, &dest).unwrap();
    }
    let dec_in_ref = Npy::load(&fixtures.join("dec_in.npy")).unwrap();
    assert_eq!(dec_in_ref.shape, vec![408, TXT_HIDDEN]);
    let ours_in = read_bf16(&rt.ctx, &ws.hidden[0]).unwrap();
    assert_close("dec_in", &ours_in, &dec_in_ref.data, 0.05);

    let dummy = |rt: &Runtime| rt.ctx.allocate_output(Shape::new(vec![1]), DTYPE).unwrap();
    let mut stages = DecoderStages {
        layer0: dummy(&rt),
        layer27: dummy(&rt),
        final_norm: dummy(&rt),
        normed0: dummy(&rt),
        q0: dummy(&rt),
        k0: dummy(&rt),
        v0: dummy(&rt),
        qrot0: dummy(&rt),
        krot0: dummy(&rt),
        attn0: dummy(&rt),
        o_proj0: dummy(&rt),
        normed2_0: dummy(&rt),
        gate_up0: dummy(&rt),
        inner0: dummy(&rt),
    };
    // positions (0..408) are written into ws.positions by the layers_staged
    // entry point.
    decoder
        .layers_staged(
            &rt.ctx,
            &mut rt.weights,
            &mut caches,
            &mut ws,
            0,
            true,
            Some(&mut stages),
        )
        .unwrap();

    // Layer-0 internals: report everything, then assert, so one run shows
    // which sub-op diverges.
    let load = |name: &str| Npy::load(&fixtures.join(name)).unwrap();
    let read = |t: &Tensor| read_bf16(&rt.ctx, t).unwrap();
    let mut checks: Vec<(&str, Vec<f32>, Vec<f32>, f32)> = Vec::new();
    checks.push(("l0_normed", read(&stages.normed0), load("l0_normed.npy").data, 0.1));
    checks.push(("l0_q", read(&stages.q0), load("l0_q.npy").data, 0.1));
    checks.push(("l0_k", read(&stages.k0), load("l0_k.npy").data, 0.1));
    checks.push(("l0_v", read(&stages.v0), load("l0_v.npy").data, 0.1));
    // bf16 rounding on large-magnitude outliers lands 1-2 ulp apart; mean err
    // is ~5e-3, so 0.5 only fails on genuine divergence.
    checks.push(("l0_qrot", read(&stages.qrot0), load("l0_qrot.npy").data, 0.5));
    checks.push(("l0_krot", read(&stages.krot0), load("l0_krot.npy").data, 2.5));
    // o_proj output == HF self_attn output (the module returns post-o values).
    checks.push(("l0_o_proj", read(&stages.o_proj0), load("l0_attn_post_o.npy").data, 0.3));
    checks.push(("l0_normed2", read(&stages.normed2_0), load("l0_normed2.npy").data, 0.3));
    {
        // fused gate_up: first 6144 cols = gate, last 6144 = up.
        let ours = read(&stages.gate_up0);
        let gate_ref = load("l0_gate.npy").data;
        let up_ref = load("l0_up.npy").data;
        assert_eq!(ours.len(), 408 * TXT_INTER * 2);
        let mut gate = Vec::with_capacity(408 * TXT_INTER);
        let mut up = Vec::with_capacity(408 * TXT_INTER);
        for row in 0..408 {
            gate.extend_from_slice(&ours[row * 2 * TXT_INTER..row * 2 * TXT_INTER + TXT_INTER]);
            up.extend_from_slice(&ours[row * 2 * TXT_INTER + TXT_INTER..(row + 1) * 2 * TXT_INTER]);
        }
        checks.push(("l0_gate", gate, gate_ref, 0.3));
        checks.push(("l0_up", up, up_ref, 0.3));
    }
    checks.push(("l0_inner", read(&stages.inner0), {
        // reference inner = silu(gate) * up
        let gate = load("l0_gate.npy").data;
        let up = load("l0_up.npy").data;
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| g * (1.0 + (-g).exp()).recip() * u)
            .collect()
    }, 0.3));
    checks.push(("dec_layer0", read(&stages.layer0), load("l0_out.npy").data, 0.5));
    // Layers 1..27 accumulate bf16 chaos (mean err grows), so these are
    // observation-only loose tolerances; correctness is judged by argmax.
    checks.push(("dec_layer27", read(&stages.layer27), load("dec_layer27.npy").data, 1200.0));
    checks.push(("dec_final", read(&stages.final_norm), load("dec_final.npy").data, 400.0));

    for (label, ours, reference, tol) in &checks {
        let (max_err, mean, max_at) = stats(ours, reference);
        println!("{label}: max |err| = {max_err:.4} at [{max_at}], mean = {mean:.5} (tol {tol})");
    }
    {
        // Drill the qrot/krot outliers: where and how many.
        for (label, tensor, ref_name) in [
            ("qrot", &stages.qrot0, "l0_qrot.npy"),
            ("krot", &stages.krot0, "l0_krot.npy"),
        ] {
            let ours = read_bf16(&rt.ctx, tensor).unwrap();
            let reference = Npy::load(&fixtures.join(ref_name)).unwrap();
            let big: Vec<usize> = ours
                .iter()
                .zip(reference.data.iter())
                .enumerate()
                .filter(|(_, (a, b))| (**a - **b).abs() > 0.5)
                .map(|(i, _)| i)
                .collect();
            println!(
                "{label}: {} elems > 0.5; rows: {:?}",
                big.len(),
                big.iter().take(12).map(|&i| i / reference.shape[1]).collect::<Vec<_>>()
            );
            if let Some(&i) = big.first() {
                let cols = reference.shape[1];
                let (row, col) = (i / cols, i % cols);
                println!(
                    "{label} worst [{i}] row={row} col={col}: ours={} ref={}",
                    ours[i], reference.data[i]
                );
                let lo = col.saturating_sub(3);
                println!(
                    "{label} ours row{row} [{lo}..{}]: {:?}",
                    col + 4,
                    &ours[row * cols + lo..row * cols + col + 4]
                );
                println!(
                    "{label} ref  row{row} [{lo}..{}]: {:?}",
                    col + 4,
                    &reference.data[row * cols + lo..row * cols + col + 4]
                );
            }
        }
    }
    for (label, ours, reference, tol) in checks {
        assert_close(&label, &ours, &reference, tol);
    }

    // The last row's logits and argmax also go to workspace buffers
    // (logits_argmax_into).
    let next = decoder
        .logits_argmax_into(
            &rt.ctx,
            &mut rt.weights,
            &stages.final_norm,
            407,
            &mut ws.logits,
            &ws.index,
        )
        .unwrap();
    println!("prefill argmax: {next} (hf first token 40820)");
    assert_eq!(next, 40820, "prefill greedy token diverges from HF");
}

#[test]
#[ignore]
fn qwen3_asr_e2e_tokens_match_hf() {
    let fixtures = fixtures_dir();
    // HF `generate()` output: the 48 generated ids, prompt excluded.
    let ids_ref = Npy::load(&fixtures.join("generated_ids.npy")).unwrap();
    assert_eq!(ids_ref.shape, vec![48]);
    let hf_tail: Vec<u32> = ids_ref.data.iter().map(|&v| v as u32).collect();

    let waveform = load_waveform(&waveform_path()).unwrap();
    assert_eq!(waveform.len(), SAMPLES);

    let model = Qwen3AsrModel::load(&checkpoint_dir(), 0, false).unwrap();
    let request = AsrRequest {
        waveform: &waveform,
        language: Some("Chinese"),
        task: None,
        prompt_token_ids: &[],
        max_new_tokens: MAX_NEW_TOKENS,
    };
    let empty_request = AsrRequest {
        waveform: &[],
        ..request
    };
    let error = model.transcribe(&empty_request).unwrap_err().to_string();
    assert!(error.contains("must not be empty"), "{error}");
    let result = model.transcribe(&request).unwrap();

    println!(
        "ours ({}): {:?}",
        result.token_ids.len(),
        &result.token_ids[..result.token_ids.len().min(60)]
    );
    println!(
        "hf   ({}): {:?}",
        hf_tail.len(),
        &hf_tail[..hf_tail.len().min(60)]
    );
    let matches = result
        .token_ids
        .iter()
        .zip(hf_tail.iter())
        .take_while(|(a, b)| a == b)
        .count();
    println!(
        "token prefix agreement: {}/{}",
        matches,
        hf_tail.len().min(result.token_ids.len())
    );
    assert_eq!(
        result.token_ids, hf_tail,
        "generated ids diverge from the HF reference after {matches} tokens"
    );
}

#[test]
#[ignore]
fn qwen3_asr_short_audio_padding_and_frontend_tail() {
    let rt = runtime();
    let waveform = load_waveform(&waveform_path()).unwrap();

    // 160 samples -> min_length=8000 zero-padding -> 50 valid frames -> 7 audio tokens.
    let mut padded_160 = vec![0.0f32; MIN_SAMPLES];
    padded_160[..160].copy_from_slice(&waveform[..160]);
    let host_160 = Tensor::from_f32(vec![MIN_SAMPLES], &padded_160).unwrap();
    let dev_160 = apxinf_cuda_new::transfers::to_cuda(&host_160, rt.ctx.device_id()).unwrap();
    let mel_160 = rt.frontend.run(&rt.ctx, &dev_160, valid_frames(160)).unwrap();
    let mel_160_host = read_bf16(&rt.ctx, &mel_160).unwrap();
    assert!(
        mel_160_host[..50 * MEL_BINS].iter().all(|v| v.is_finite()),
        "valid mel frames must be finite"
    );
    assert!(
        mel_160_host[50 * MEL_BINS..].iter().all(|&v| v == 0.0),
        "trailing padded mel frames after valid_frames=50 must be zero"
    );

    // 16000 samples (1s) -> valid_frames=100; compare all 100 valid mel frames
    // and specifically frame 99 against an exact reflect-padded STFT reference
    // matching HuggingFace `Qwen3ASRFeatureExtractor(padding=True)`, on both
    // the speech prefix and a 16000-sample synthetic waveform.
    let mel_filter = rt
        .weights
        .host_clone("frontend.mel_filter")
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let valid_1s = valid_frames(16_000);
    assert_eq!(valid_1s, 100);

    let host_1s = Tensor::from_f32(vec![16_000], &waveform[..16_000]).unwrap();
    let dev_1s = apxinf_cuda_new::transfers::to_cuda(&host_1s, rt.ctx.device_id()).unwrap();
    let mel_1s = rt.frontend.run(&rt.ctx, &dev_1s, valid_1s).unwrap();
    let mel_1s_host = read_bf16(&rt.ctx, &mel_1s).unwrap();
    let ref_speech_1s = reference_isolated_stft_log_mel(&waveform[..16_000], &mel_filter);
    assert_close(
        "speech_1s_mel_valid",
        &mel_1s_host[..valid_1s * MEL_BINS],
        &ref_speech_1s,
        0.03,
    );
    assert_close(
        "speech_1s_mel_frame99",
        &mel_1s_host[99 * MEL_BINS..100 * MEL_BINS],
        &ref_speech_1s[99 * MEL_BINS..100 * MEL_BINS],
        0.03,
    );
    assert!(
        mel_1s_host[100 * MEL_BINS..].iter().all(|&v| v == 0.0),
        "trailing padded mel frames after valid_frames=100 must be zero"
    );

    let synth_1s: Vec<f32> = (0..16_000)
        .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / SAMPLE_RATE as f32).sin())
        .collect();
    let host_synth_1s = Tensor::from_f32(vec![16_000], &synth_1s).unwrap();
    let dev_synth_1s =
        apxinf_cuda_new::transfers::to_cuda(&host_synth_1s, rt.ctx.device_id()).unwrap();
    let mel_synth_1s = rt.frontend.run(&rt.ctx, &dev_synth_1s, valid_1s).unwrap();
    let mel_synth_host = read_bf16(&rt.ctx, &mel_synth_1s).unwrap();
    let ref_synth_1s = reference_isolated_stft_log_mel(&synth_1s, &mel_filter);
    assert_close(
        "synth_1s_mel_valid",
        &mel_synth_host[..valid_1s * MEL_BINS],
        &ref_synth_1s,
        0.03,
    );
    assert_close(
        "synth_1s_mel_frame99",
        &mel_synth_host[99 * MEL_BINS..100 * MEL_BINS],
        &ref_synth_1s[99 * MEL_BINS..100 * MEL_BINS],
        0.03,
    );
    assert!(
        mel_synth_host[100 * MEL_BINS..].iter().all(|&v| v == 0.0),
        "trailing padded mel frames after synthetic valid_frames=100 must be zero"
    );

    // Full short E2E calls for 160, 16000, 16100, and 16200 samples must succeed
    // without shape mismatches across stage session transitions.
    let model = Qwen3AsrModel::load(&checkpoint_dir(), 0, false).unwrap();
    for len in [160usize, 8_000, 16_000, 16_100, 16_200, 16_000] {
        let req = AsrRequest {
            waveform: &waveform[..len],
            language: Some("Chinese"),
            task: None,
            prompt_token_ids: &[],
            max_new_tokens: 64,
        };
        let out = model.transcribe(&req).unwrap();
        assert!(!out.token_ids.is_empty(), "empty output for len={len}");
    }
}

fn reflect_index(mut idx: isize, len: usize) -> usize {
    let n = len as isize;
    while idx < 0 || idx >= n {
        if idx < 0 {
            idx = -idx;
        } else {
            idx = 2 * n - 2 - idx;
        }
    }
    idx as usize
}

/// Exact FP64 reflect-padded STFT + Whisper log-mel reference on an isolated
/// waveform buffer (no extra trailing zeros appended past `waveform.len()`),
/// matching `transformers.Qwen3ASRFeatureExtractor(padding=True)`.
fn reference_isolated_stft_log_mel(waveform: &[f32], mel_filter: &[f32]) -> Vec<f32> {
    const N_FFT: usize = 400;
    const PAD: usize = 200;
    const BINS: usize = 201;
    let valid = waveform.len() / HOP;
    assert_eq!(mel_filter.len(), BINS * MEL_BINS);

    let hann: Vec<f64> = (0..N_FFT)
        .map(|n| (std::f64::consts::PI * (n as f64) / N_FFT as f64).sin().powi(2))
        .collect();
    let mut cos_tbl = vec![0.0f64; BINS * N_FFT];
    let mut sin_tbl = vec![0.0f64; BINS * N_FFT];
    for b in 0..BINS {
        for k in 0..N_FFT {
            let angle = 2.0 * std::f64::consts::PI * (b as f64) * (k as f64) / (N_FFT as f64);
            cos_tbl[b * N_FFT + k] = angle.cos();
            sin_tbl[b * N_FFT + k] = angle.sin();
        }
    }

    let mut log_spec = vec![0.0f64; valid * MEL_BINS];
    let mut max_val = f64::NEG_INFINITY;
    let mut windowed = [0.0f64; N_FFT];
    let mut power = [0.0f64; BINS];

    for f in 0..valid {
        let base = (f * HOP) as isize - PAD as isize;
        for k in 0..N_FFT {
            let sample = waveform[reflect_index(base + k as isize, waveform.len())] as f64;
            windowed[k] = sample * hann[k];
        }
        for b in 0..BINS {
            let row = b * N_FFT;
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for k in 0..N_FFT {
                re += windowed[k] * cos_tbl[row + k];
                im += windowed[k] * sin_tbl[row + k];
            }
            power[b] = re * re + im * im;
        }
        for m in 0..MEL_BINS {
            let mut mel = 0.0f64;
            for b in 0..BINS {
                mel += power[b] * (mel_filter[b * MEL_BINS + m] as f64);
            }
            let l = mel.max(1e-10).log10();
            max_val = max_val.max(l);
            log_spec[f * MEL_BINS + m] = l;
        }
    }

    let floor = max_val - 8.0;
    log_spec
        .into_iter()
        .map(|v| ((v.max(floor) + 4.0) / 4.0) as f32)
        .collect()
}

#[test]
#[ignore]
fn qwen3_asr_prepare_replays_variable_inputs_and_validates_spec() {
    let fixtures = fixtures_dir();
    let ids_ref = Npy::load(&fixtures.join("generated_ids.npy")).unwrap();
    let hf_tail: Vec<u32> = ids_ref.data.iter().map(|&v| v as u32).collect();
    let waveform = load_waveform(&waveform_path()).unwrap();
    let silence = vec![0.0f32; SAMPLES];

    let model = Qwen3AsrModel::load(&checkpoint_dir(), 0, false).unwrap();

    // Spec validation: mismatched prompt_tokens or invalid lengths fail loudly.
    assert!(
        model
            .prepare(&AsrSpec {
                audio_samples: SAMPLES,
                prompt_tokens: 407,
                max_new_tokens: MAX_NEW_TOKENS,
            })
            .is_err(),
        "mismatched prompt_tokens must be rejected"
    );

    // Prepare full 30s profile, replay with speech and silence (variable values,
    // fixed shape), verify speech == HF 48/48 and silence == eager transcribe.
    let spec_30s = AsrSpec {
        audio_samples: SAMPLES,
        prompt_tokens: prompt_len(SAMPLES, "Chinese").unwrap(),
        max_new_tokens: MAX_NEW_TOKENS,
    };
    let prepared_30s = model.prepare(&spec_30s).unwrap();
    assert_eq!(prepared_30s.spec(), &spec_30s);

    let speech_req = AsrRequest {
        waveform: &waveform,
        language: Some("Chinese"),
        task: None,
        prompt_token_ids: &[],
        max_new_tokens: MAX_NEW_TOKENS,
    };
    let silence_req = AsrRequest {
        waveform: &silence,
        ..speech_req
    };
    let speech_out = prepared_30s.run(&speech_req).unwrap();
    assert_eq!(speech_out.token_ids, hf_tail);

    let silence_eager = model.transcribe(&silence_req).unwrap();
    let silence_prepared = prepared_30s.run(&silence_req).unwrap();
    assert_eq!(silence_prepared.token_ids, silence_eager.token_ids);
    assert_ne!(speech_out.token_ids, silence_prepared.token_ids);

    // Request shape / bound mismatches against the prepared profile must error.
    let wrong_len_req = AsrRequest {
        waveform: &waveform[..16_000],
        ..speech_req
    };
    assert!(prepared_30s.run(&wrong_len_req).is_err());

    let wrong_tokens_req = AsrRequest {
        max_new_tokens: MAX_NEW_TOKENS + 1,
        ..speech_req
    };
    assert!(prepared_30s.run(&wrong_tokens_req).is_err());

    // Prepared 1s short-audio profile + verification that prepared survives dropping model.
    let spec_1s = AsrSpec {
        audio_samples: 16_000,
        prompt_tokens: prompt_len(16_000, "Chinese").unwrap(),
        max_new_tokens: 64,
    };
    let short_speech_req = AsrRequest {
        waveform: &waveform[..16_000],
        language: Some("Chinese"),
        task: None,
        prompt_token_ids: &[],
        max_new_tokens: 64,
    };
    let short_eager = model.transcribe(&short_speech_req).unwrap();
    let prepared_1s = model.prepare(&spec_1s).unwrap();
    drop(model);
    let short_prepared = prepared_1s.run(&short_speech_req).unwrap();
    assert_eq!(short_prepared.token_ids, short_eager.token_ids);
}
