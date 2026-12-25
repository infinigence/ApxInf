//! Device-independent policy for optional Qwen3-TTS decode copies.

pub(super) fn copy_bits(value: Option<&str>) -> Option<i32> {
    match value {
        Some("1" | "8") => Some(8),
        Some("4") => Some(4),
        Some("6") => Some(6),
        _ => None,
    }
}

pub(super) fn single_row(shape: &[usize]) -> bool {
    matches!(shape, [1, _] | [1, 1, _])
}
