//! C2 golden comparison for MiniCPM5-2B CUDA. Ignored by default; the
//! private port script sets checkpoint and golden paths on Orin.
//!
//! Hard gates:
//! - eager vs CUDA Graph: generated token ids identical
//! - 256 greedy token ids identical to golden
//! - last-row output logits vs golden: cosine >= 0.999 and relative L2 <= 0.05
//!
//! Intermediate hidden states are printed for diagnosis only.
use super::{load_native, MiniCpm5};
use crate::accelerator::create_backend;
use apxinf_model_api::llm_trait::{LlmInput, LlmTrait};
use apxinf_model_api::LoadOptions;
use apxinf_core::{Device, Result, Tensor};
use std::path::{Path, PathBuf};

const MIN_COSINE: f64 = 0.999;
const MAX_REL_L2: f64 = 0.05;

#[test]
#[ignore = "requires MiniCPM5-2B checkpoint, C2 golden npy, and a CUDA GPU"]
fn golden_eager_graph_prefill_match_c2() -> Result<()> {
    let checkpoint = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_CHECKPOINT")
            .expect("set APXINF_MINICPM5_CHECKPOINT to the MiniCPM5-2B directory"),
    );
    let golden = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_GOLDEN")
            .expect("set APXINF_MINICPM5_GOLDEN to results/golden"),
    );
    let backend = create_backend(Device::Cuda(0))?;
    let mut model = load_native(&checkpoint, Device::Cuda(0), backend, &LoadOptions::default())?;
    let mut report = Vec::new();
    eprintln!("logit gate: cosine >= {MIN_COSINE} && relative L2 <= {MAX_REL_L2}");
    eprintln!("hidden last-row is diagnostic only");
    // Long-context runs reuse this gate with the `results/golden_long` corpus;
    // overriding the lengths keeps its hard asserts (exact greedy tokens)
    // instead of editing them out.
    let lens: Vec<usize> = match std::env::var("APXINF_MINICPM5_GOLDEN_LENS") {
        Ok(raw) => raw
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect(),
        Err(_) => vec![128, 512, 2048],
    };
    assert!(!lens.is_empty(), "APXINF_MINICPM5_GOLDEN_LENS is empty");
    for &n in &lens {
        let case = golden.join(format!("prompt_{n}"));
        let input_ids = read_npy_u32(&case.join("input_ids.npy"));
        assert_eq!(input_ids.len(), n, "prompt_{n} input_ids length");
        let want_tokens = read_npy_u32(&case.join("greedy_256.npy"));
        assert_eq!(want_tokens.len(), 256);

        model.reset();
        let hiddens = model.last_hidden_rows(&input_ids)?;
        assert_eq!(hiddens.len(), 43);
        for (i, got) in hiddens.iter().enumerate() {
            let path = case.join(format!("hidden_{i:02}_last.npy"));
            let (shape, want) = read_npy_f32(&path);
            assert_eq!(shape, vec![2048], "{}", path.display());
            let got = last_row_f32(got);
            let (cosine, rel_l2) = cosine_rel_l2(&got, &want);
            eprintln!("prompt_{n} hidden_{i:02}: cosine={cosine:.9} relL2={rel_l2:.9} (diag)");
        }

        model.reset();
        let prefill = model.prefill(LlmInput::text(&input_ids))?;
        assert_eq!(prefill.shape().dims(), &[1, 130560]);
        let prefill_cpu = model.backend().to_cpu(&prefill)?;
        let got_logits = last_row_f32(&prefill_cpu);
        let (shape, want_logits) = read_npy_f32(&case.join("logits_last.npy"));
        assert_eq!(shape, vec![130560]);
        let (cosine, rel_l2) = cosine_rel_l2(&got_logits, &want_logits);
        let logits_ok = cosine >= MIN_COSINE && rel_l2 <= MAX_REL_L2;
        eprintln!(
            "prompt_{n} logits_last: cosine={cosine:.9} relL2={rel_l2:.9} {}",
            if logits_ok { "PASS" } else { "FAIL" }
        );
        assert!(
            logits_ok,
            "prompt_{n} prefill last logits miss cosine/relL2 gate: cosine={cosine} relL2={rel_l2}"
        );

        if n == 128 {
            model.reset();
            let full = model.forward(&input_ids, 0)?;
            assert_eq!(full.shape().dims(), &[128, 130560]);
            let full_cpu = model.backend().to_cpu(&full)?;
            let full_last = last_row_f32(&full_cpu);
            let (cosine, rel_l2) = cosine_rel_l2(&full_last, &got_logits);
            assert!(
                cosine >= MIN_COSINE && rel_l2 <= MAX_REL_L2,
                "prompt_128 forward last row vs prefill miss cosine/relL2: cosine={cosine} relL2={rel_l2}"
            );
            eprintln!("prompt_128 forward vs prefill last logits: cosine={cosine:.9} relL2={rel_l2:.9} PASS");
        }

        std::env::remove_var("APXINF_NO_GRAPH");
        model.reset();
        let graph_tokens = greedy_256(&mut model, &input_ids)?;
        assert_eq!(
            graph_tokens, want_tokens,
            "prompt_{n} CUDA Graph greedy tokens diverge from C2 golden"
        );

        std::env::set_var("APXINF_NO_GRAPH", "1");
        model.reset();
        let eager_tokens = greedy_256(&mut model, &input_ids)?;
        std::env::remove_var("APXINF_NO_GRAPH");
        assert_eq!(
            eager_tokens, graph_tokens,
            "prompt_{n} eager decode tokens diverge from CUDA Graph"
        );

        report.push(format!(
            "prompt_{n}: tokens exact (eager=graph=golden), logits cosine={cosine:.9} relL2={rel_l2:.9}"
        ));
    }
    eprintln!("{}", report.join("\n"));
    Ok(())
}

#[test]
#[ignore = "requires MiniCPM5-2B checkpoint and a CUDA GPU"]
fn prefill_odd_lengths_and_workspace_reuse() -> Result<()> {
    let checkpoint = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_CHECKPOINT")
            .expect("set APXINF_MINICPM5_CHECKPOINT to the MiniCPM5-2B directory"),
    );
    let backend = create_backend(Device::Cuda(0))?;
    let mut model = load_native(&checkpoint, Device::Cuda(0), backend, &LoadOptions::default())?;
    assert_eq!(
        model.preparation_status().kv_capacity,
        Some(super::CONTEXT_CAPACITY)
    );
    assert_eq!(model.sequence_capacity(), Some(super::CONTEXT_CAPACITY));

    let overflow_prompt = vec![1u32; 65_536];
    let overflow = model.generate_streaming(
        LlmInput::text(&overflow_prompt),
        512,
        |_| {},
        None,
    );
    let error = match overflow {
        Err(error) => error,
        Ok(_) => panic!("65536+512 must be rejected before prefill"),
    };
    assert!(
        error.to_string().contains("runtime KV capacity is 65792"),
        "{error}"
    );

    for n in [127, 129, 513] {
        let ids: Vec<u32> = (0..n as u32).map(|i| i % 256).collect();
        model.reset();
        let prefill = model.prefill(LlmInput::text(&ids))?;
        assert_eq!(prefill.shape().dims(), &[1, model.vocab_size()]);
        model.reset();
        let full = model.forward(&ids, 0)?;
        assert_eq!(full.shape().dims(), &[n, model.vocab_size()]);
    }

    model.reset();
    let long: Vec<u32> = (0..2048).map(|i| i as u32 % 256).collect();
    let _ = model.prefill(LlmInput::text(&long))?;
    model.reset();
    let short: Vec<u32> = (0..129).map(|i| i as u32 % 256).collect();
    let reused = model.prefill(LlmInput::text(&short))?;
    assert_eq!(reused.shape().dims(), &[1, model.vocab_size()]);
    model.reset();
    let rows = model.last_hidden_rows(&short)?;
    assert_eq!(rows.len(), 43);
    Ok(())
}

#[test]
#[ignore = "requires MiniCPM5-2B checkpoint and a CUDA GPU"]
fn retained_decode_logits_stay_independent() -> Result<()> {
    let checkpoint = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_CHECKPOINT")
            .expect("set APXINF_MINICPM5_CHECKPOINT to the MiniCPM5-2B directory"),
    );
    let backend = create_backend(Device::Cuda(0))?;
    let mut model = load_native(&checkpoint, Device::Cuda(0), backend, &LoadOptions::default())?;
    let prompt: Vec<u32> = (0..129).map(|i| i as u32 % 256).collect();
    model.reset();
    let _ = model.prefill(LlmInput::text(&prompt))?;
    let first = model.forward(&[1], 129)?;
    let second = model.forward(&[2], 130)?;
    let first_held = last_row_f32(&model.backend().to_cpu(&first)?);
    let second_held = last_row_f32(&model.backend().to_cpu(&second)?);
    assert_ne!(
        first_held, second_held,
        "kept logits from two decode steps must remain distinct"
    );

    model.reset();
    let _ = model.prefill(LlmInput::text(&prompt))?;
    let first_ref = model.forward(&[1], 129)?;
    let first_ref = last_row_f32(&model.backend().to_cpu(&first_ref)?);
    let second_ref = model.forward(&[2], 130)?;
    let second_ref = last_row_f32(&model.backend().to_cpu(&second_ref)?);
    let (c1, l1) = cosine_rel_l2(&first_held, &first_ref);
    let (c2, l2) = cosine_rel_l2(&second_held, &second_ref);
    assert!(
        c1 >= MIN_COSINE && l1 <= MAX_REL_L2,
        "held first-step logits miss the immediately-copied reference: cosine={c1} relL2={l1}"
    );
    assert!(
        c2 >= MIN_COSINE && l2 <= MAX_REL_L2,
        "held second-step logits miss the immediately-copied reference: cosine={c2} relL2={l2}"
    );
    Ok(())
}

#[test]
#[ignore = "requires MiniCPM5-2B checkpoint and a CUDA GPU"]
fn prefill_oom_first_retry_matches_reference() -> Result<()> {
    let checkpoint = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_CHECKPOINT")
            .expect("set APXINF_MINICPM5_CHECKPOINT to the MiniCPM5-2B directory"),
    );
    let backend = create_backend(Device::Cuda(0))?;
    let mut model = load_native(&checkpoint, Device::Cuda(0), backend, &LoadOptions::default())?;
    let prompt_a: Vec<u32> = (0..129).map(|i| i as u32 % 256).collect();
    let prompt_b: Vec<u32> = (0..257).map(|i| i as u32 % 256).collect();

    model.reset();
    let reference = model.prefill(LlmInput::text(&prompt_a))?;
    let reference = last_row_f32(&model.backend().to_cpu(&reference)?);

    model.reset();
    super::prefill::inject_real_prefill_oom_at(3);
    let error = model.prefill(LlmInput::text(&prompt_b)).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("CUDA error 2") || message.to_lowercase().contains("memory"),
        "{error}"
    );

    model.reset();
    let retry = model.prefill(LlmInput::text(&prompt_a))?;
    let retry = last_row_f32(&model.backend().to_cpu(&retry)?);
    let (cosine, rel_l2) = cosine_rel_l2(&retry, &reference);
    assert!(
        cosine >= MIN_COSINE && rel_l2 <= MAX_REL_L2,
        "first retry after OOM miss reference: cosine={cosine} relL2={rel_l2}"
    );
    let step = model.forward(&[1], 129)?;
    assert_eq!(step.shape().dims(), &[1, 130560]);
    Ok(())
}

#[test]
#[ignore = "requires MiniCPM5-2B checkpoint and a CUDA GPU"]
fn cold_prewarm_failure_then_forward_keeps_prior_token() -> Result<()> {
    let checkpoint = PathBuf::from(
        std::env::var_os("APXINF_MINICPM5_CHECKPOINT")
            .expect("set APXINF_MINICPM5_CHECKPOINT to the MiniCPM5-2B directory"),
    );
    let backend = create_backend(Device::Cuda(0))?;
    let mut model = load_native(&checkpoint, Device::Cuda(0), backend, &LoadOptions::default())?;
    let prompt: Vec<u32> = (0..129).map(|i| i as u32 % 256).collect();
    model.reset();
    let _ = model.prefill(LlmInput::text(&prompt))?;

    super::decode_graph::inject_fail_after_embedding();
    model.prewarm_decode(129, 1);
    let logits = model.forward(&[7], 129)?;
    assert_eq!(logits.shape().dims(), &[1, 130560]);
    let held = last_row_f32(&model.backend().to_cpu(&logits)?);

    model.reset();
    let _ = model.prefill(LlmInput::text(&prompt))?;
    model.prewarm_decode(129, 1);
    let reference = model.forward(&[7], 129)?;
    let reference = last_row_f32(&model.backend().to_cpu(&reference)?);
    let (cosine, rel_l2) = cosine_rel_l2(&held, &reference);
    assert!(
        cosine >= MIN_COSINE && rel_l2 <= MAX_REL_L2,
        "forward after failed prewarm diverged: cosine={cosine} relL2={rel_l2}"
    );
    Ok(())
}

fn greedy_256(model: &mut MiniCpm5, prompt: &[u32]) -> Result<Vec<u32>> {
    let (tokens, _) = model.generate_streaming(LlmInput::text(prompt), 256, |_| {}, None)?;
    Ok(tokens)
}

fn last_row_f32(tensor: &Tensor) -> Vec<f32> {
    let data = tensor.to_f32_vec().expect("cpu f32");
    let dims = tensor.shape().dims();
    let width = *dims.last().unwrap();
    data[data.len() - width..].to_vec()
}

fn cosine_rel_l2(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let mut actual_norm = 0.0f64;
    let mut expected_norm = 0.0f64;
    let mut dot = 0.0f64;
    let mut error = 0.0f64;
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let value = f64::from(g);
        let baseline = f64::from(w);
        assert!(
            value.is_finite() && baseline.is_finite(),
            "nonfinite index={index} got={value} want={baseline}"
        );
        actual_norm += value * value;
        expected_norm += baseline * baseline;
        dot += value * baseline;
        error += (value - baseline) * (value - baseline);
    }
    assert!(
        expected_norm > 0.0 && actual_norm > 0.0,
        "vacuous zero comparison"
    );
    let cosine = dot / (actual_norm * expected_norm).sqrt();
    let relative = (error / expected_norm).sqrt();
    (cosine, relative)
}

fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let (header, payload) = read_npy(path);
    assert!(
        header.contains("<f4") || header.contains("'<f4'"),
        "{} is not little-endian f32: {header}",
        path.display()
    );
    let shape = parse_npy_shape(&header);
    let values: Vec<f32> = payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        values.len(),
        shape.iter().product::<usize>(),
        "{} npy size",
        path.display()
    );
    (shape, values)
}

fn read_npy_u32(path: &Path) -> Vec<u32> {
    let (header, payload) = read_npy(path);
    let width = if header.contains("<i8") || header.contains("<u8") {
        8
    } else if header.contains("<i4") || header.contains("<u4") {
        4
    } else {
        panic!("{} is not an integer array: {header}", path.display());
    };
    payload
        .chunks_exact(width)
        .map(|c| {
            if width == 8 {
                i64::from_le_bytes(c.try_into().unwrap()) as u32
            } else {
                i32::from_le_bytes(c.try_into().unwrap()) as u32
            }
        })
        .collect()
}

fn read_npy(path: &Path) -> (String, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{} is not npy", path.display());
    let (header_len, data_start) = match bytes[6] {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10 + len)
        }
        2 => {
            let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            (len, 12 + len)
        }
        v => panic!("{} unsupported npy version {v}", path.display()),
    };
    let header = std::str::from_utf8(&bytes[data_start - header_len..data_start])
        .unwrap_or_else(|e| panic!("{} npy header: {e}", path.display()))
        .to_owned();
    (header, bytes[data_start..].to_vec())
}

fn parse_npy_shape(header: &str) -> Vec<usize> {
    let shape_text = header
        .split("shape")
        .nth(1)
        .and_then(|rest| rest.split('(').nth(1))
        .and_then(|rest| rest.split(')').next())
        .unwrap_or("");
    let dims: Vec<usize> = shape_text
        .split(',')
        .filter_map(|part| {
            let part = part.trim();
            if part.is_empty() {
                None
            } else {
                part.parse().ok()
            }
        })
        .collect();
    if dims.is_empty() {
        vec![1]
    } else {
        dims
    }
}
