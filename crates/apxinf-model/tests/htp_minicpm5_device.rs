//! Optional on-device contract test. Run the Android test executable with the
//! v79 skeleton discoverable and APXINF_MINICPM5_GGUF pointing to the model.
#![cfg(all(
    feature = "android-htp",
    target_os = "android",
    target_arch = "aarch64"
))]

use apxinf_core::Device;
use apxinf_htp::{MAX_BATCH, WIDE_BATCH};
use apxinf_model::{AutoModel, LlmInput, LoadOptions};

const CHUNK: usize = MAX_BATCH;

const TOKENS: [u32; 4] = [0, 29, 70, 1024];

fn logits_fingerprint(rows: &[f32]) -> u64 {
    rows.iter()
        .flat_map(|x| x.to_le_bytes())
        .fold(0xcbf29ce484222325u64, |h, byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

fn print_fingerprint(rows: &[f32]) {
    println!("HTP_PUBLIC_LOGITS_FNV={:016x}", logits_fingerprint(rows));
}

fn rel_l2_cosine(actual: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len());
    let (mut diff2, mut a2, mut r2, mut dot) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &r) in actual.iter().zip(reference) {
        let (a, r) = (f64::from(a), f64::from(r));
        diff2 += (a - r) * (a - r);
        a2 += a * a;
        r2 += r * r;
        dot += a * r;
    }
    let rel = (diff2 / r2.max(f64::MIN_POSITIVE)).sqrt();
    let cos = dot / (a2.sqrt() * r2.sqrt()).max(f64::MIN_POSITIVE);
    (rel, cos)
}

fn assert_batch_single_close(actual: &[f32], reference: &[f32], tag: &str) {
    assert!(actual.iter().all(|x| x.is_finite()));
    let (rel, cos) = rel_l2_cosine(actual, reference);
    assert!(rel <= 0.15, "{tag}: rel_l2={rel}");
    assert!(cos >= 0.990, "{tag}: cosine={cos}");
    println!("HTP_BATCH_TOLERANCE_PASS {tag} rel_l2={rel:.6} cos={cos:.8}");
}

#[test]
#[ignore = "requires a v79 Android phone and official MiniCPM5-2B Q4_K_M GGUF"]
fn minicpm5_native_htp_worker_fingerprint() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    let model = loaded.text_mut()?;
    let logits = model.forward(&TOKENS, 0)?;
    let rows = logits.as_f32()?;
    assert_eq!(rows.len(), TOKENS.len() * model.vocab_size());
    assert!(rows.iter().all(|x| x.is_finite()) && rows.iter().any(|&x| x != 0.0));
    print_fingerprint(rows);
    Ok(())
}

#[test]
#[ignore = "requires a v79 Android phone and official MiniCPM5-2B Q4_K_M GGUF"]
fn minicpm5_native_htp_length_contracts() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    let model = loaded.text_mut()?;
    let vocab = model.vocab_size();
    for len in [27usize, 33, 64, 128] {
        let ids: Vec<u32> = (0..len).map(|i| ((i * 37 + 29) % 1024) as u32).collect();
        model.reset();
        let full = model.forward(&ids, 0)?;
        let full_rows = full.as_f32()?;
        assert_eq!(full_rows.len(), len * vocab);
        assert!(full_rows.iter().all(|x| x.is_finite()) && full_rows.iter().any(|&x| x != 0.0));
        let full_last = &full_rows[(len - 1) * vocab..];
        model.reset();
        let prefilled = model.prefill(LlmInput::text(&ids))?;
        assert_eq!(prefilled.as_f32()?, full_last, "prefill len={len}");
        model.reset();
        let prefix = model.prefill(LlmInput::text(&ids[..len - 1]))?;
        assert!(prefix.as_f32()?.iter().all(|x| x.is_finite()));
        let decoded = model.forward(&ids[len - 1..], (len - 1) as u32)?;
        let decoded_row = decoded.as_f32()?;
        if len % CHUNK == 1 {
            // The last token runs the single-token path in both calls.
            assert_eq!(decoded_row, full_last, "prefix+decode len={len}");
        } else {
            // Batch projections use int8-quantized activations, so the
            // single-token last step is checked with the Gate2 tolerance.
            assert_batch_single_close(decoded_row, full_last, &format!("len={len}"));
        }
        println!(
            "HTP_LENGTH_LOGITS_FNV len={len} full={:016x} prefill={:016x} prefix={:016x} decode={:016x}",
            logits_fingerprint(full_rows),
            logits_fingerprint(prefilled.as_f32()?),
            logits_fingerprint(prefix.as_f32()?),
            logits_fingerprint(decoded_row),
        );
        println!("HTP_LENGTH_CONTRACT_PASS len={len}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a v79 Android phone and official MiniCPM5-2B Q4_K_M GGUF"]
fn minicpm5_native_htp_forward_reset_prefill() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    assert_eq!(
        loaded.generation_defaults()?.eos_token_ids,
        Some(vec![1, 130073])
    );
    // A second graph in the same process must fail without affecting the first.
    let err = AutoModel::load_model(Device::Htp, &path, &options)
        .err()
        .expect("second live HTP session unexpectedly opened");
    assert!(err.to_string().contains("one HTP graph"));
    let model = loaded.text_mut()?;
    assert_eq!(model.sequence_capacity(), Some(512));
    assert_eq!(model.backend().device(), Device::Cpu); // sampling only
    let vocab = model.vocab_size();
    let tokens = TOKENS;
    assert!(model.forward(&[vocab as u32], 0).is_err());
    assert!(model.forward(&tokens, 1).is_err());
    let full = model.forward(&tokens, 0)?;
    assert_eq!(full.device(), Device::Cpu);
    let rows = full.as_f32()?;
    assert_eq!(rows.len(), tokens.len() * vocab);
    print_fingerprint(rows);
    let last = rows.rchunks_exact(vocab).next().unwrap();
    assert!(last.iter().any(|&x| x != 0.0));
    model.reset();
    for (pos, &id) in tokens.iter().enumerate() {
        let row = model.forward(&[id], pos as u32)?;
        let got = row.as_f32()?;
        assert!(got.iter().all(|x| x.is_finite()));
        let expected = &rows[pos * vocab..(pos + 1) * vocab];
        // Batched projections use int8-quantized activations (W8A8) while
        // single-token decode uses FP32 activations. Because `tokens[0] == 0`
        // is BOS `<s>` (an attention-sink outlier in per-2048 INT8 quantization),
        // pos=0 and positions attending to it allow a slightly wider tolerance
        // (with APXINF_HTP_W8A8=0 all 4 pass at rel_l2<=0.039, cos>=0.9992).
        let (rel, cos) = rel_l2_cosine(got, expected);
        let (rel_cap, cos_floor) = if tokens[0] == 0 && pos <= 1 {
            (0.22, 0.985)
        } else {
            (0.15, 0.990)
        };
        assert!(rel <= rel_cap, "decode pos={pos}: rel_l2={rel}");
        assert!(cos >= cos_floor, "decode pos={pos}: cosine={cos}");
        println!("HTP_DECODE_TOLERANCE_PASS pos={pos} rel_l2={rel:.6} cos={cos:.8}");
    }
    // Also verify strict pos=0 tolerance on non-BOS tokens.
    let nb_tokens = [29u32, 70, 1024, 2048];
    model.reset();
    let nb_full = model.forward(&nb_tokens, 0)?;
    let nb_rows = nb_full.as_f32()?;
    model.reset();
    let nb_p0 = model.forward(&[nb_tokens[0]], 0)?;
    let (nb_rel, nb_cos) = rel_l2_cosine(nb_p0.as_f32()?, &nb_rows[..vocab]);
    assert!(nb_rel <= 0.15, "non-BOS decode pos=0: rel_l2={nb_rel}");
    assert!(nb_cos >= 0.990, "non-BOS decode pos=0: cosine={nb_cos}");
    println!("HTP_DECODE_NONBOS_PASS pos=0 rel_l2={nb_rel:.6} cos={nb_cos:.8}");
    model.reset();
    let suffix = model.prefill(LlmInput::text(&tokens))?;
    assert_eq!(suffix.as_f32()?, last);

    // Cross the 64-token forward RPC boundary and the 512-token WIDE_BATCH
    // prefill boundary. Rejected requests must be validated in full before
    // any prefix advances the KV.
    model.reset();
    let mut chunked_tokens = vec![29; 65];
    chunked_tokens[..tokens.len()].copy_from_slice(&tokens);
    let mut invalid_tail = chunked_tokens.clone();
    invalid_tail[64] = vocab as u32;
    assert!(model.forward(&invalid_tail, 0).is_err());
    assert!(model.prefill(LlmInput::text(&invalid_tail)).is_err());
    assert!(model.forward(&vec![29; 513], 0).is_err());
    assert!(model.prefill(LlmInput::text(&vec![29; 513])).is_err());
    let chunked = model.forward(&chunked_tokens, 0)?;
    let chunked_rows = chunked.as_f32()?;
    assert_eq!(chunked_rows.len(), chunked_tokens.len() * vocab);
    assert!(chunked_rows.iter().all(|x| x.is_finite()));
    assert_eq!(&chunked_rows[..rows.len()], rows);
    let chunked_last = &chunked_rows[CHUNK * vocab..];
    model.reset();
    let chunked_suffix = model.prefill(LlmInput::text(&chunked_tokens))?;
    let (c_rel, c_cos) = rel_l2_cosine(chunked_suffix.as_f32()?, chunked_last);
    assert!(c_rel <= 0.15, "65-token prefill-vs-forward: rel_l2={c_rel}");
    assert!(
        c_cos >= 0.990,
        "65-token prefill-vs-forward: cosine={c_cos}"
    );
    // Verify tolerant 257-token prefill-vs-forward across 4x64+1.
    let wide_tokens = vec![29u32; 257];
    model.reset();
    let wide_fwd = model.forward(&wide_tokens, 0)?;
    let wide_last = &wide_fwd.as_f32()?[256 * vocab..];
    model.reset();
    let wide_prefill = model.prefill(LlmInput::text(&wide_tokens))?;
    let (w_rel, w_cos) = rel_l2_cosine(wide_prefill.as_f32()?, wide_last);
    assert!(
        w_rel <= 0.15,
        "257-token prefill-vs-forward: rel_l2={w_rel}"
    );
    assert!(
        w_cos >= 0.990,
        "257-token prefill-vs-forward: cosine={w_cos}"
    );
    // The earlier tensors remain caller-owned after resets and later RPCs.
    assert_eq!(suffix.as_f32()?, last);
    println!("HTP_PUBLIC_STATE_PASS: reset, ownership, admission, 65/257-token forward/prefill");
    drop(loaded);
    drop(AutoModel::load_model(Device::Htp, &path, &options)?);
    Ok(())
}

#[test]
#[ignore = "requires a v79 Android phone, official MiniCPM5-2B Q4_K_M GGUF, and tokenizer assets"]
fn minicpm5_native_htp_ppl_512() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let tokenizer_path = std::env::var_os("APXINF_MINICPM5_TOKENIZER")
        .expect("set APXINF_MINICPM5_TOKENIZER to tokenizer.json");
    let text_path = std::env::var_os("APXINF_MINICPM5_PPL_TEXT")
        .expect("set APXINF_MINICPM5_PPL_TEXT to a UTF-8 text file");
    let text = std::fs::read_to_string(&text_path)?;
    let tokenizer = apxinf_tokenizer::Tokenizer::from_file(&tokenizer_path)?;
    let mut corpus = text.clone();
    while tokenizer.encode_with_special_tokens(&corpus, true)?.len() < 512 {
        corpus.push_str("\n\n");
        corpus.push_str(&text);
    }
    let mut tokens = tokenizer.encode_with_special_tokens(&corpus, true)?;
    assert!(
        tokens.len() >= 512,
        "PPL corpus tokenized to {} < 512",
        tokens.len()
    );
    tokens.truncate(512);

    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    let model = loaded.text_mut()?;
    let vocab = model.vocab_size();
    let mut nll = 0f64;
    let mut scored = 0usize;
    let mut top1 = 0usize;
    let single = std::env::var_os("APXINF_MINICPM5_PPL_SINGLE").is_some();
    let half = std::env::var_os("APXINF_MINICPM5_PPL_HALF").is_some();
    let mut score_row = |pos: usize, row: &[f32]| {
        if half && !(256..511).contains(&pos) {
            return;
        }
        let (argmax, max) = row.iter().enumerate().fold(
            (0usize, f32::NEG_INFINITY),
            |(best, best_v), (idx, &v)| {
                if v > best_v {
                    (idx, v)
                } else {
                    (best, best_v)
                }
            },
        );
        let sum: f64 = row.iter().map(|&x| f64::from(x - max).exp()).sum();
        let logz = f64::from(max) + sum.ln();
        let target = tokens[pos + 1] as usize;
        assert!(target < vocab);
        let logp = f64::from(row[target]) - logz;
        assert!(logp <= 1e-5, "pos={pos}: positive logprob {logp}");
        nll -= logp;
        if argmax == target {
            top1 += 1;
        }
        scored += 1;
    };
    if single {
        for pos in 0..511 {
            let logits = model.forward(&tokens[pos..pos + 1], pos as u32)?;
            let rows = logits.as_f32()?;
            assert_eq!(rows.len(), vocab);
            assert!(rows.iter().all(|x| x.is_finite()));
            score_row(pos, rows);
        }
    } else {
        for start in (0..512).step_by(CHUNK) {
            let logits = model.forward(&tokens[start..start + CHUNK], start as u32)?;
            let rows = logits.as_f32()?;
            assert_eq!(rows.len(), CHUNK * vocab);
            assert!(rows.iter().all(|x| x.is_finite()));
            for i in 0..CHUNK {
                let pos = start + i;
                if pos + 1 >= 512 {
                    break;
                }
                score_row(pos, &rows[i * vocab..(i + 1) * vocab]);
            }
        }
    }
    assert_eq!(scored, if half { 255 } else { 511 });
    let mean_nll = nll / scored as f64;
    let ppl = mean_nll.exp();
    println!(
        "HTP_PPL512_PASS tokens=512 scored={scored} mode={} half={} nll={nll:.6} mean_nll={mean_nll:.6} ppl={ppl:.6} top1={top1}/{scored} first={:?}",
        if single { "single" } else { "batch64" },
        half,
        &tokens[..8]
    );
    Ok(())
}

#[test]
#[ignore = "requires a v79 Android phone, official MiniCPM5-2B Q4_K_M GGUF, and tokenizer assets"]
fn minicpm5_native_htp_ppl_corpus() -> Result<(), Box<dyn std::error::Error>> {
    // Multi-domain 512-context NLL over documents separated by a "====="
    // line (optional leading "# name" line). Every next-token position of
    // each document's first 512 tokens (pos 0..510) is scored with the
    // production forward path and logged as HTP_PPL_POS, so paired runs
    // (e.g. APXINF_HTP_HMX_GQA=0 vs 1) can be compared position by position.
    // No quality threshold is embedded here; the gate is judged offline
    // against the pre-registered paired delta-NLL bounds.
    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let tokenizer_path = std::env::var_os("APXINF_MINICPM5_TOKENIZER")
        .expect("set APXINF_MINICPM5_TOKENIZER to tokenizer.json");
    let text_path = std::env::var_os("APXINF_MINICPM5_PPL_TEXT")
        .expect("set APXINF_MINICPM5_PPL_TEXT to a UTF-8 corpus file");
    let text = std::fs::read_to_string(&text_path)?;
    let tokenizer = apxinf_tokenizer::Tokenizer::from_file(&tokenizer_path)?;

    let mut docs: Vec<(String, Vec<u32>)> = Vec::new();
    let mut name = String::new();
    let mut body = String::new();
    let mut flush = |name: &mut String, body: &mut String, docs: &mut Vec<(String, String)>| {
        let trimmed = body.trim();
        if !trimmed.is_empty() {
            let label = if name.is_empty() {
                format!("doc{}", docs.len())
            } else {
                name.clone()
            };
            docs.push((label, trimmed.to_string()));
        }
        name.clear();
        body.clear();
    };
    let mut raw_docs: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        if line.trim() == "=====" {
            flush(&mut name, &mut body, &mut raw_docs);
        } else if body.trim().is_empty()
            && name.is_empty()
            && line.starts_with("# ")
            && line[2..].trim().split_whitespace().count() == 1
        {
            name = line[2..].trim().to_string();
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }
    flush(&mut name, &mut body, &mut raw_docs);
    assert!(!raw_docs.is_empty(), "corpus file has no documents");
    let max_len = std::env::var("APXINF_MINICPM5_PPL_MAX_LEN")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(512);
    for (label, doc) in &raw_docs {
        let mut tokens = tokenizer.encode_with_special_tokens(doc, true)?;
        assert!(
            tokens.len() >= 128,
            "doc {label} tokenized to {} < 128",
            tokens.len()
        );
        if tokens.len() > max_len {
            tokens.truncate(max_len);
        }
        docs.push((label.clone(), tokens));
    }

    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        max_context: if max_len > 512 {
            Some(max_len.next_power_of_two())
        } else {
            None
        },
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    let model = loaded.text_mut()?;
    let vocab = model.vocab_size();
    let mut total_nll = 0f64;
    let mut total_n = 0usize;
    for (label, tokens) in &docs {
        model.reset();
        let mut nll = 0f64;
        let mut n = 0usize;
        let mut top1 = 0usize;
        for start in (0..tokens.len()).step_by(CHUNK) {
            let end = (start + CHUNK).min(tokens.len());
            let count = end - start;
            let logits = model.forward(&tokens[start..end], start as u32)?;
            let rows = logits.as_f32()?;
            assert_eq!(rows.len(), count * vocab);
            assert!(rows.iter().all(|x| x.is_finite()));
            for i in 0..count {
                let pos = start + i;
                if pos + 1 >= tokens.len() {
                    break;
                }
                let row = &rows[i * vocab..(i + 1) * vocab];
                let (argmax, max) = row.iter().enumerate().fold(
                    (0usize, f32::NEG_INFINITY),
                    |(best, best_v), (idx, &v)| {
                        if v > best_v {
                            (idx, v)
                        } else {
                            (best, best_v)
                        }
                    },
                );
                let sum: f64 = row.iter().map(|&x| f64::from(x - max).exp()).sum();
                let logz = f64::from(max) + sum.ln();
                let target = tokens[pos + 1] as usize;
                let logp = f64::from(row[target]) - logz;
                assert!(
                    logp <= 1e-5,
                    "doc={label} pos={pos}: positive logprob {logp}"
                );
                let ln = -logp;
                nll += ln;
                let hit = argmax == target;
                if hit {
                    top1 += 1;
                }
                n += 1;
                println!(
                    "HTP_PPL_POS name={label} pos={pos} nll={ln:.8} top1={}",
                    u8::from(hit)
                );
            }
        }
        assert_eq!(n, tokens.len() - 1);
        println!(
            "HTP_PPL_SEG name={label} scored={n} nll={nll:.6} mean_nll={:.6} ppl={:.6} top1={top1}/{n}",
            nll / n as f64,
            (nll / n as f64).exp()
        );
        total_nll += nll;
        total_n += n;
    }
    let mean = total_nll / total_n as f64;
    println!(
        "HTP_PPL_CORPUS docs={} scored={total_n} nll={total_nll:.6} mean_nll={mean:.6} ppl={:.6}",
        docs.len(),
        mean.exp()
    );
    Ok(())
}

#[test]
#[ignore = "requires a v79 Android phone, official MiniCPM5-2B Q4_K_M GGUF, and tokenizer assets"]
fn minicpm5_native_htp_prefix_cache_equivalence() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_model::LlmTrait;

    let path = std::env::var_os("APXINF_MINICPM5_GGUF").expect("set APXINF_MINICPM5_GGUF");
    let tokenizer_path = std::env::var_os("APXINF_MINICPM5_TOKENIZER")
        .expect("set APXINF_MINICPM5_TOKENIZER to tokenizer.json");
    let prefix_len: usize = std::env::var("APXINF_HTP_PREFIX_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let suffix_len: usize = std::env::var("APXINF_HTP_SUFFIX_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let gen_tokens: usize = std::env::var("APXINF_HTP_PREFIX_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let ctx: usize = std::env::var("APXINF_HTP_MAX_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| (prefix_len + suffix_len + gen_tokens + 256).max(4096));

    let tokenizer = apxinf_tokenizer::Tokenizer::from_file(&tokenizer_path)?;
    let unit = "the quick brown fox jumps over the lazy dog ";
    let mut base_text = String::new();
    while tokenizer
        .encode_with_special_tokens(&base_text, true)?
        .len()
        < prefix_len + 16
    {
        base_text.push_str(unit);
    }
    let mut prefix = tokenizer.encode_with_special_tokens(&base_text, true)?;
    prefix.truncate(prefix_len);

    let make_suffix = |lead: &str, filler: &str| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut s = lead.to_string();
        while tokenizer.encode_with_special_tokens(&s, false)?.len() < suffix_len {
            s.push(' ');
            s.push_str(filler);
        }
        let mut ids = tokenizer.encode_with_special_tokens(&s, false)?;
        ids.truncate(suffix_len);
        Ok(ids)
    };
    let suffix_a = make_suffix(
        "Please summarize the key points above in one sentence.",
        "Keep it concise and factual.",
    )?;
    let suffix_b = make_suffix(
        "What animals are mentioned in the text above? Answer briefly.",
        "List each animal once.",
    )?;
    let suffix_t2 = make_suffix(
        "Now explain why those two animals appear together in English typing practice.",
        "Answer in one short paragraph.",
    )?;

    let mut prompt_a = prefix.clone();
    prompt_a.extend_from_slice(&suffix_a);
    let mut prompt_b = prefix.clone();
    prompt_b.extend_from_slice(&suffix_b);

    let options = LoadOptions {
        model_name: Some("minicpm5".into()),
        max_context: Some(ctx),
        ..Default::default()
    };
    let mut loaded = AutoModel::load_model(Device::Htp, &path, &options)?;
    let model = loaded.text_mut()?;
    let unrelated: [u32; 4] = [29, 70, 1024, 55];

    // 1. Shared-prefix cold vs warm exact equivalence & TTFT speedup.
    let _ = model.generate_streaming_dyn(LlmInput::text(&unrelated), 1, &mut |_| {}, Some(1))?;
    let (cold_tokens, cold_prof) = model.generate_streaming_dyn(
        LlmInput::text(&prompt_b),
        gen_tokens,
        &mut |_| {},
        Some(1),
    )?;

    let _ = model.generate_streaming_dyn(LlmInput::text(&prompt_a), 4, &mut |_| {}, Some(1))?;
    let (warm_tokens, warm_prof) = model.generate_streaming_dyn(
        LlmInput::text(&prompt_b),
        gen_tokens,
        &mut |_| {},
        Some(1),
    )?;

    assert_eq!(
        warm_tokens, cold_tokens,
        "prefix-cache greedy mismatch: prefix={prefix_len} suffix={suffix_len}"
    );
    let cold_ttft = cold_prof.ttft_ms().unwrap_or(0.0);
    let warm_ttft = warm_prof.ttft_ms().unwrap_or(0.0);
    let cold_tpot = cold_prof.tpot_ms().unwrap_or(0.0);
    let warm_tpot = warm_prof.tpot_ms().unwrap_or(0.0);
    let shared_speedup = cold_ttft / warm_ttft.max(0.01);
    println!(
        "HTP_PREFIX_SHARED_PASS prefix={prefix_len} suffix={suffix_len} ctx={ctx} \
         cold_ttft_ms={cold_ttft:.2} warm_ttft_ms={warm_ttft:.2} speedup={shared_speedup:.2}x \
         cold_tpot_ms={cold_tpot:.2} warm_tpot_ms={warm_tpot:.2} tokens={warm_tokens:?}"
    );

    // 2. Multi-turn conversation continuity: prompt_b -> reply1 -> turn2.
    let (reply1, _) =
        model.generate_streaming_dyn(LlmInput::text(&prompt_b), 8, &mut |_| {}, Some(1))?;
    let mut turn2_prompt = prompt_b.clone();
    turn2_prompt.extend_from_slice(&reply1);
    turn2_prompt.extend_from_slice(&suffix_t2);

    let (warm_t2, warm_t2_prof) =
        model.generate_streaming_dyn(LlmInput::text(&turn2_prompt), 8, &mut |_| {}, Some(1))?;

    let _ = model.generate_streaming_dyn(LlmInput::text(&unrelated), 1, &mut |_| {}, Some(1))?;
    let (cold_t2, cold_t2_prof) =
        model.generate_streaming_dyn(LlmInput::text(&turn2_prompt), 8, &mut |_| {}, Some(1))?;

    let exact_match = warm_t2 == cold_t2;
    if !exact_match {
        // Warm turn2 retains single-token FP16/HVX KV for reply1 while cold turn2
        // recomputes reply1 in batch W8A8; verify final-row logits closely match.
        let _ = model.generate_streaming_dyn(LlmInput::text(&prompt_b), 8, &mut |_| {}, Some(1))?;
        let warm_logits = model.prefill(LlmInput::text(&turn2_prompt))?;
        let _ =
            model.generate_streaming_dyn(LlmInput::text(&unrelated), 1, &mut |_| {}, Some(1))?;
        let cold_logits = model.prefill(LlmInput::text(&turn2_prompt))?;
        let (rel, cos) = rel_l2_cosine(warm_logits.as_f32()?, cold_logits.as_f32()?);
        assert!(
            cos >= 0.995,
            "multi-turn logits diverged: rel_l2={rel:.6} cos={cos:.8} warm={warm_t2:?} cold={cold_t2:?}"
        );
        println!(
            "HTP_PREFIX_MULTITURN_LOGITS_PASS rel_l2={rel:.6} cos={cos:.8} \
             warm={warm_t2:?} cold={cold_t2:?}"
        );
    }
    let cold_t2_ttft = cold_t2_prof.ttft_ms().unwrap_or(0.0);
    let warm_t2_ttft = warm_t2_prof.ttft_ms().unwrap_or(0.0);
    let mt_speedup = cold_t2_ttft / warm_t2_ttft.max(0.01);
    println!(
        "HTP_PREFIX_MULTITURN_PASS turn1_len={} turn2_len={} \
         cold_ttft_ms={cold_t2_ttft:.2} warm_ttft_ms={warm_t2_ttft:.2} speedup={mt_speedup:.2}x exact_match={exact_match}",
        prompt_b.len() + reply1.len(),
        turn2_prompt.len(),
    );
    Ok(())
}
