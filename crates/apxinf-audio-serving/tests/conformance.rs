#![cfg(unix)]

use apxinf_audio_serving::{
    contracts::{parse_frame, AttemptKey, AttemptState},
    wav,
};
use serde_json::Value;
use std::collections::HashMap;

#[test]
fn shared_original_corpus() {
    let corpus: Value = serde_json::from_str(include_str!(
        "../../../verification/fixtures/audio-serving/cases.json"
    ))
    .unwrap();
    let mut frames = HashMap::new();
    for case in corpus["json"].as_array().unwrap() {
        assert_eq!(
            apxinf_audio_serving::contracts::strict_json(case["raw"].as_str().unwrap().as_bytes())
                .is_ok(),
            case["valid"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
    }
    for case in corpus["texts"].as_array().unwrap() {
        assert_eq!(
            apxinf_audio_serving::contracts::text(case["text"].as_str().unwrap()),
            case["valid"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
    }
    for case in corpus["frames"].as_array().unwrap() {
        let encoded = serde_json::to_string(&case["frame"]).unwrap();
        let raw = case["raw"].as_str().unwrap_or(&encoded);
        let result = parse_frame(raw.as_bytes());
        assert_eq!(
            result.is_ok(),
            case["valid"].as_bool().unwrap(),
            "{}: {:?}",
            case["name"],
            result
        );
        if let Ok(frame) = result {
            frames.insert(case["name"].as_str().unwrap(), frame);
        }
    }
    for case in corpus["wav"].as_array().unwrap() {
        let hex = case["hex"].as_str().unwrap();
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(
            wav::inspect(&bytes, case["asr"].as_bool().unwrap()).is_ok(),
            case["valid"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
    }
    for case in corpus["states"].as_array().unwrap() {
        let mut state = AttemptState::new(
            AttemptKey {
                request_id: "22222222-2222-4222-8222-222222222222".into(),
                attempt: 1,
            },
            "33333333-3333-4333-8333-333333333333".into(),
        );
        let valid = case["events"]
            .as_array()
            .unwrap()
            .iter()
            .all(|name| state.event(&frames[name.as_str().unwrap()].message).is_ok());
        assert_eq!(valid, case["valid"].as_bool().unwrap(), "{}", case["name"]);
    }
    for case in corpus["encodings"].as_array().unwrap() {
        let bytes: Vec<u8> = if let Some(hex) = case["hex"].as_str() {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        } else {
            let source = corpus["frames"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == case["frame"])
                .unwrap()["raw"]
                .as_str()
                .unwrap();
            let (mut prefix, body): (Vec<u8>, Vec<u8>) = match case["encoding"].as_str().unwrap() {
                "utf8" => (vec![0xef, 0xbb, 0xbf], source.as_bytes().to_vec()),
                "utf16le" => (
                    vec![0xff, 0xfe],
                    source.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                ),
                "utf32le" => (
                    vec![0xff, 0xfe, 0, 0],
                    source
                        .chars()
                        .flat_map(|c| (c as u32).to_le_bytes())
                        .collect(),
                ),
                _ => panic!("unknown test encoding"),
            };
            if !case["bom"].as_bool().unwrap() {
                prefix.clear();
            }
            prefix.extend(body);
            prefix
        };
        assert_eq!(
            parse_frame(&bytes).is_ok(),
            case["valid"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
    }
}
