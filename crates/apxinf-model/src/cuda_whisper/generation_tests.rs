//! Generation-loop tests (Stage 7): greedy transcribe must reproduce the
//! frozen HF oracle token-for-token (suppression masks close the one
//! raw-argmax miss left by Stage 6).

use super::decoder::Decoder;
use super::config::WhisperConfig;
use super::generation::{greedy_transcribe, Masks, MAX_TOKENS};
use super::weights::Weights;
use crate::asr_trait::AsrTrait;
use apxinf_cuda_new::CudaContext as Context;

#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn generation_tokens_match_oracle() {
    let fixtures = super::test_fixtures::fixture_dir(super::test_fixtures::DECODER);
    let checkpoint = super::test_fixtures::checkpoint_dir();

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

    let masks = Masks::from_config(&WhisperConfig::from_dir(&checkpoint).unwrap());
    let out = greedy_transcribe(&ctx, &mut weights, &decoder, &mut caches, MAX_TOKENS, &masks)
        .unwrap();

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
    let fixtures = super::test_fixtures::fixture_dir(super::test_fixtures::DECODER);
    let checkpoint = super::test_fixtures::checkpoint_dir();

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

/// Prepared plan: `AsrTrait::prepare` captures the fixed-shape stage graph and
/// the decode graphs once; two replays and the direct path must all reproduce
/// the oracle tail token-for-token. Also exercises the plan's replay-time
/// validation (wrong waveform length, max_new_tokens above the prepared bound).
#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn prepared_plan_matches_direct_and_oracle() {
    use crate::asr_trait::{AsrRequest, AsrSpec, AsrStopReason, AsrTrait};

    let fixtures = super::test_fixtures::fixture_dir(super::test_fixtures::DECODER);
    let checkpoint = super::test_fixtures::checkpoint_dir();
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
    let expected: Vec<u32> = oracle[4..].iter().map(|&t| t as u32).collect();

    let model =
        super::model::WhisperModel::load(&checkpoint, 0, false, Some(String::new())).unwrap();
    let spec = AsrSpec {
        audio_samples: 480_000,
        prompt_tokens: 4,
        max_new_tokens: 444,
    };
    let plan = model.prepare(&spec).unwrap();

    let request = AsrRequest {
        waveform: &waveform,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: expected.len(),
    };
    for run in 0..2 {
        let out = plan.run(&request).unwrap();
        assert_eq!(
            out.token_ids, expected,
            "prepared run {run} token mismatch (got {} tokens, expected {})",
            out.token_ids.len(),
            expected.len()
        );
        assert_eq!(out.stopped_reason, AsrStopReason::Eos);
        assert_eq!(out.valid_tokens, expected.len());
    }

    let direct = model.transcribe(&request).unwrap();
    let prepared = plan.run(&request).unwrap();
    assert_eq!(direct.token_ids, prepared.token_ids);
    assert_eq!(direct.stopped_reason, prepared.stopped_reason);
    assert_eq!(direct.valid_tokens, prepared.valid_tokens);

    // An unclamped request bound must still work through the direct path and
    // stop on EOS, not at the request cap.
    let long_request = AsrRequest {
        waveform: &waveform,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1000,
    };
    let long_out = model.transcribe(&long_request).unwrap();
    assert_eq!(long_out.token_ids, expected);
    assert_eq!(long_out.stopped_reason, AsrStopReason::Eos);

    let wrong_length = AsrRequest {
        waveform: &waveform[..479_999],
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    let err = plan.run(&wrong_length).unwrap_err().to_string();
    assert!(err.contains("expects 480000 audio samples"), "{err}");

    let over_prepared = AsrRequest {
        waveform: &waveform,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 445,
    };
    let err = plan.run(&over_prepared).unwrap_err().to_string();
    assert!(err.contains("exceeds prepared 444"), "{err}");

    let mut non_finite = waveform.clone();
    non_finite[17] = f32::NAN;
    let bad_samples = AsrRequest {
        waveform: &non_finite,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    let err = plan.run(&bad_samples).unwrap_err().to_string();
    assert!(err.contains("non-finite sample at index 17"), "{err}");

    let translate_request = AsrRequest {
        waveform: &waveform,
        language: Some("zh"),
        task: Some("translate"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    let err = plan.run(&translate_request).unwrap_err().to_string();
    assert!(err.contains("does not support task \"translate\""), "{err}");
}

/// Validation that must reject before any inference runs.
#[test]
#[ignore = "requires APXINF_WHISPER_CHECKPOINT"]
fn direct_request_validation_rejects_bad_inputs() {
    use crate::asr_trait::{AsrRequest, AsrTrait};

    let checkpoint = super::test_fixtures::checkpoint_dir();
    let model =
        super::model::WhisperModel::load(&checkpoint, 0, false, Some(String::new())).unwrap();
    let wave = vec![0.0f32; 16];
    let empty: Vec<f32> = Vec::new();

    let bad_empty = AsrRequest {
        waveform: &empty,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&bad_empty)
        .unwrap_err()
        .to_string()
        .contains("must not be empty"));

    let bad_len = AsrRequest {
        waveform: &vec![0.0f32; 480_001],
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&bad_len)
        .unwrap_err()
        .to_string()
        .contains("at most 480000"));

    let non_finite = [0.0f32, f32::NAN];
    let bad_non_finite = AsrRequest {
        waveform: &non_finite,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&bad_non_finite)
        .unwrap_err()
        .to_string()
        .contains("non-finite sample at index 1"));

    let bad_zero = AsrRequest {
        waveform: &wave,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 0,
    };
    assert!(model
        .transcribe(&bad_zero)
        .unwrap_err()
        .to_string()
        .contains("at least 1"));

    let prefix = [1u32, 2, 3, 4];
    let bad_prompt = AsrRequest {
        waveform: &wave,
        language: Some("zh"),
        task: Some("transcribe"),
        prompt_token_ids: &prefix,
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&bad_prompt)
        .unwrap_err()
        .to_string()
        .contains("empty prompt_token_ids"));

    let bad_lang = AsrRequest {
        waveform: &wave,
        language: None,
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&bad_lang)
        .unwrap_err()
        .to_string()
        .contains("auto-detection"));

    let unknown_lang = AsrRequest {
        waveform: &wave,
        language: Some("klingon"),
        task: Some("transcribe"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&unknown_lang)
        .unwrap_err()
        .to_string()
        .contains("unknown whisper language"));

    let unknown_task = AsrRequest {
        waveform: &wave,
        language: Some("zh"),
        task: Some("sing"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&unknown_task)
        .unwrap_err()
        .to_string()
        .contains("unknown whisper task"));

    let translate_task = AsrRequest {
        waveform: &wave,
        language: Some("zh"),
        task: Some("translate"),
        prompt_token_ids: &[],
        max_new_tokens: 1,
    };
    assert!(model
        .transcribe(&translate_task)
        .unwrap_err()
        .to_string()
        .contains("does not support task \"translate\""));
}
