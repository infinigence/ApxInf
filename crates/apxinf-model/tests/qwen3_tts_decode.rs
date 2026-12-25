// Compile the same policy without requiring the native MLX backend.
#[path = "../../apxinf-models-mlx/src/metal_qwen3_tts/decode.rs"]
mod decode;

#[test]
fn decode_copies_require_an_explicit_switch() {
    for value in [None, Some("0"), Some(""), Some("false"), Some("3")] {
        assert_eq!(decode::copy_bits(value), None);
    }
    for (value, bits) in [("1", 8), ("4", 4), ("6", 6), ("8", 8)] {
        assert_eq!(decode::copy_bits(Some(value)), Some(bits));
    }
}

#[test]
fn decode_requires_exactly_one_row_across_batch_and_sequence() {
    assert!(decode::single_row(&[1, 64]));
    assert!(decode::single_row(&[1, 1, 64]));
    assert!(!decode::single_row(&[2, 1, 64]));
    assert!(!decode::single_row(&[1, 2, 64]));
    assert!(!decode::single_row(&[2, 1]));
    assert!(!decode::single_row(&[64]));
}
