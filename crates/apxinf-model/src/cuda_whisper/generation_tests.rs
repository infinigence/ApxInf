//! Generation-loop tests (Stage 7): greedy transcribe must reproduce the
//! frozen HF oracle token-for-token (suppression masks close the one
//! raw-argmax miss left by Stage 6).

use std::path::PathBuf;

use super::decoder::Decoder;
use super::generation::{greedy_transcribe, MAX_TOKENS};
use super::weights::Weights;
use crate::asr_trait::AsrTrait;
use apxinf_cuda_new::CudaContext as Context;

#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn generation_tokens_match_oracle() {
    let fixtures = PathBuf::from(std::env::var("APXINF_WHISPER_FIXTURES").unwrap());
    let checkpoint = PathBuf::from(std::env::var("APXINF_WHISPER_CHECKPOINT").unwrap());

    let oracle: Vec<i32> = {
        let text = std::fs::read_to_string(fixtures.join("greedy_tokens.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect()
    };
    assert!(oracle.len() >= 8);
    assert_eq!(oracle.len(), 76, "fixture sequence changed");
    assert_eq!(oracle.last(), Some(&50257));

    let ctx = Context::new(0).unwrap();
    let mut weights = Weights::load(&checkpoint).unwrap();
    let decoder = Decoder::new(4);

    // Oracle encoder memory [1500, 1280] F16 -> [1, 1500, 1280].
    let (enc, enc_dims) = super::decoder_tests::load_npy(&fixtures.join("enc_final.npy"));
    assert_eq!(enc_dims, vec![super::encoder::ENC_FRAMES, 1280]);
    let enc_f16: Vec<half::f16> = enc.iter().map(|v| half::f16::from_f32(*v)).collect();
    let host =
        apxinf_core::Tensor::from_f16(vec![super::encoder::ENC_FRAMES, 1280], &enc_f16).unwrap();
    let memory = apxinf_cuda_new::transfers::to_cuda(&host, ctx.device_id()).unwrap();
    let memory = memory
        .reshape(apxinf_core::Shape::new(vec![
            1,
            super::encoder::ENC_FRAMES,
            1280,
        ]))
        .unwrap();

    let mut caches = decoder.alloc_caches(&ctx).unwrap();
    decoder
        .bind_encoder(&ctx, &mut weights, &mut caches, &memory)
        .unwrap();

    let out = greedy_transcribe(&ctx, &mut weights, &decoder, &mut caches, MAX_TOKENS).unwrap();

    let mismatches: Vec<(usize, i32, i32)> = out
        .iter()
        .zip(oracle.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| (i, *a, *b))
        .collect();
    assert_eq!(
        out.len(),
        oracle.len(),
        "length: got {} expected {} (first mismatch {:?})",
        out.len(),
        oracle.len(),
        mismatches.first()
    );
    assert!(
        mismatches.is_empty(),
        "token mismatches (idx, got, expected): {:?}... of {}",
        &mismatches[..mismatches.len().min(10)],
        mismatches.len()
    );
    println!(
        "generation matches oracle: {}/{} tokens (incl. prefix + EOS)",
        out.len(),
        oracle.len()
    );
}

/// Stage 8 e2e: `WhisperModel::transcribe` from the raw 30 s waveform to
/// token ids through the full pipeline (frontend -> encoder -> decoder ->
/// greedy loop), matching the oracle's generated tail exactly.
#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn model_transcribe_e2e_matches_oracle() {
    let fixtures = PathBuf::from(std::env::var("APXINF_WHISPER_FIXTURES").unwrap());
    let checkpoint = PathBuf::from(std::env::var("APXINF_WHISPER_CHECKPOINT").unwrap());

    let oracle: Vec<i32> = {
        let text = std::fs::read_to_string(fixtures.join("greedy_tokens.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect()
    };
    let waveform = super::decoder_tests::read_f32(&fixtures.join("waveform_speech_30s.f32"));
    assert_eq!(waveform.len(), 480_000);

    let model =
        super::model::WhisperModel::load(&checkpoint, 0, false, Some(String::new())).unwrap();
    // Empty prompt: the family builds the 4-token prefix ([SOT, zh, transcribe,
    // no_timestamps]) internally from the language and task, so the model must
    // regenerate the oracle's 72 generated tokens on its own.
    let request = crate::asr_trait::AsrRequest {
        waveform: &waveform,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: oracle.len() - 4,
    };
    let out = model.transcribe(&request).unwrap();
    let expected: Vec<u32> = oracle[4..].iter().map(|&t| t as u32).collect();
    assert_eq!(
        out.token_ids,
        expected,
        "e2e token mismatch (got {} tokens, expected {})",
        out.token_ids.len(),
        expected.len()
    );
    assert_eq!(out.stopped_reason, crate::asr_trait::AsrStopReason::Eos);
    assert_eq!(out.valid_tokens, expected.len());
    println!(
        "e2e transcribe matches oracle: {}/{} generated tokens, stopped by EOS",
        out.valid_tokens,
        expected.len()
    );
}
