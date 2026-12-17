use super::*;
use crate::metal_inkling2::Variant;
use serde_json::json;

fn small() -> Config {
    Config::from_json(
        &json!({
            "model_type": "inkling2",
            "text_config": {
                "hidden_size": 4608, "intermediate_size": 2304, "num_hidden_layers": 48,
                "num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
                "n_routed_experts": 384, "num_experts_per_tok": 8, "vocab_size": 201024,
                "use_gate_bias": true, "attn_res_normalize_values": true,
                "use_value_norm_no_gamma": true
            },
            "quantization": {
                "bits": 4, "group_size": 64, "mode": "affine",
                "model.layers.39.mlp.experts.w13": {"mode":"nvfp4", "bits":4, "group_size":16},
                "model.layers.39.mlp.experts.w2": {"mode":"nvfp4", "bits":4, "group_size":16}
            }
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn streaming_rejects_mini_quantization_overrides() -> Result<()> {
    let stream = Variant::Oq4eStream;
    assert_eq!(Variant::parse(Some(stream.name()))?, stream);
    stream.validate_quantization(None, None, false)?;
    for (dense, head, kv) in [
        (Some(4), None, false),
        (None, Some(8), false),
        (None, None, true),
    ] {
        assert!(stream.validate_quantization(dense, head, kv).is_err());
        Variant::Oq4eMtp.validate_quantization(dense, head, kv)?;
        Variant::Nvfp4Mixed.validate_quantization(dense, head, kv)?;
    }
    Ok(())
}

#[test]
fn small_requires_explicit_streaming_and_a_non_looped_config() {
    let mut c = small();
    assert_eq!(
        c.layer_schedule(),
        (0..48).map(|i| (i, 0)).collect::<Vec<_>>()
    );
    for raw in [None, Some("auto"), Some("nvfp4-mixed"), Some("oq4e-mtp")] {
        assert!(Variant::resolve(&c, raw).is_err());
    }
    assert_eq!(
        Variant::resolve(&c, Some("oq4e-stream")).unwrap(),
        Variant::Oq4eStream
    );
    c.text_config.num_experts_per_tok = 16;
    assert!(Variant::resolve(&c, Some("oq4e-stream")).is_err());
    c.text_config.num_experts_per_tok = 8;
    c.model_type = "inkling2_loop".into();
    assert!(Variant::resolve(&c, Some("oq4e-stream")).is_err());
    assert_eq!(Variant::resolve(&c, None).unwrap(), Variant::Oq4eMtp);
    c.quantization = None;
    assert_eq!(Variant::resolve(&c, None).unwrap(), Variant::Nvfp4Mixed);
}

fn shard(header: &str, size: usize) -> tempfile::NamedTempFile {
    use std::io::Write;
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.write_all(&vec![0; size]).unwrap();
    file
}

#[test]
fn headers_resolve_absolute_offsets_and_reject_duplicate_tensors() -> Result<()> {
    let header = r#"{"b":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]},
        "__metadata__":{"format":"mlx"},"a":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}}"#;
    let f = shard(header, 8);
    let mut tensors = HashMap::new();
    read_header(f.path(), 4, &mut tensors)?;
    assert_eq!(tensors["b"].file, 4);
    assert_eq!(tensors["b"].offset, 8 + header.len() + 4);
    assert_eq!(tensors["a"].dtype, MlxDType::U32);
    assert_eq!(tensors.len(), 2);
    assert!(read_header(f.path(), 5, &mut tensors).is_err());
    let duplicate = header.replace("\"b\"", "\"a\"");
    assert!(read_header(shard(&duplicate, 8).path(), 0, &mut HashMap::new()).is_err());
    Ok(())
}

#[test]
fn bad_headers_fail_before_reading_weights() {
    let base = r#"{"a":{"dtype":"U32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}"#;
    for (header, size) in [
        (base.to_owned(), 7),
        (base.to_owned(), 9),
        (base.replace("[4,8]", "[3,7]"), 7),
        (base.replace("[4,8]", "[5,9]"), 9),
        (base.replace("[4,8]", "[8,4]"), 8),
        (base.replace("[4]", "[18446744073709551615,2]"), 8),
        (base.replace("[1]", "[2]"), 8),
        (base.replace("U32", "F64"), 8),
        (format!("{base}x"), 8),
    ] {
        let f = shard(&header, size);
        assert!(
            read_header(f.path(), 0, &mut HashMap::new()).is_err(),
            "{header}"
        );
    }
    let f = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(f.path(), u64::MAX.to_le_bytes()).unwrap();
    assert!(read_header(f.path(), 0, &mut HashMap::new()).is_err());
}

fn projections(layer: usize) -> Index {
    use MlxDType::*;
    let mut remaining = HashMap::new();
    for (file, name, k) in [(0, "w13", 4608), (1, "w2", 2304)] {
        let mut add = |part: &str, dtype, shape| {
            remaining.insert(
                format!("model.layers.{layer}.mlp.experts.{name}.{part}"),
                FileRows {
                    file,
                    offset: 4096,
                    shape,
                    dtype,
                },
            );
        };
        add("weight", U32, vec![384, 4608, k / 8]);
        if layer == 39 {
            add("scales", U8, vec![384, 4608, k / 16]);
            add("global_scale", F32, vec![384]);
        } else {
            add("scales", BF16, vec![384, 4608, k / 64]);
            add("biases", BF16, vec![384, 4608, k / 64]);
        }
    }
    Index {
        remaining,
        fixed: vec![],
    }
}

#[test]
fn mixed_fields_keep_scales_and_biases_in_projection_order() -> Result<()> {
    use MlxDType::*;
    for (i, expected) in [(39, vec![U32, U8]), (40, vec![U32, BF16, BF16])] {
        let mut index = projections(i);
        let layer = index.projections(&small(), i, 4608, 2304)?;
        assert_eq!(index.fixed.len(), if i == 39 { 2 } else { 0 });
        assert!(index.remaining.is_empty());
        for (file, group) in layer.fields.chunks_exact(expected.len()).enumerate() {
            assert!(group.iter().all(|t| t.file == file));
            assert_eq!(group.iter().map(|t| t.dtype).collect::<Vec<_>>(), expected);
        }
        assert_eq!(layer.fields.len(), expected.len() * 2);
        assert_eq!(
            layer.fields.iter().map(bytes).sum::<usize>() / EXPERTS,
            17_915_904
        );
    }
    Ok(())
}

#[test]
fn incomplete_or_incompatible_projections_are_rejected() {
    for (layer, suffix) in [
        (39, "w13.global_scale"),
        (40, "w2.biases"),
        (40, "w2.scales"),
    ] {
        let mut index = projections(layer);
        index
            .remaining
            .remove(&format!("model.layers.{layer}.mlp.experts.{suffix}"));
        assert!(index.projections(&small(), layer, 4608, 2304).is_err());
    }
    let mut index = projections(39);
    index
        .remaining
        .get_mut("model.layers.39.mlp.experts.w2.scales")
        .unwrap()
        .shape[0] = 383;
    assert!(index.projections(&small(), 39, 4608, 2304).is_err());
    let mut config = small();
    config.quantization.as_mut().unwrap()["bits"] = 8.into();
    assert!(projections(40)
        .projections(&config, 40, 4608, 2304)
        .is_err());
}
