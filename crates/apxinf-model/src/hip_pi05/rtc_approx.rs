//! RLinf-style approximate RTC guidance helpers for π0.5 (`rlinf/models/embodiment/openpi/sampling/rtc_guidance.py`).
//!
//! Computes `build_rtc_target_and_mask` and per-step `guidance_scale`:
//! - `overlap = min(prev_rows, horizon, execution_horizon)`
//! - `hard_end = min(delay_steps, overlap)` rows get weight `1.0`
//! - remaining `[hard_end, overlap)` rows get exponential soft decay:
//!   `c_i = (overlap - i) / max(overlap - hard_end + 1, 1)`
//!   `soft_i = c_i * expm1(c_i) / (e - 1)`
//! - per-step scale at `paper_tau = 1.0 - flow_time` (i.e. `idx / num_flow_steps`):
//!   `min((1 - paper_tau) / max(paper_tau + 1e-4, 1e-4), guidance_clip)`

pub fn build_rtc_target_and_mask(
    prev_remaining: &[f32],
    prev_rows: usize,
    horizon: usize,
    action_dim: usize,
    delay_steps: usize,
    execution_horizon: Option<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let mut target = vec![0.0f32; horizon * action_dim];
    let mut mask = vec![0.0f32; horizon];
    if prev_rows == 0 || horizon == 0 {
        return (target, mask);
    }
    let mut overlap = prev_rows.min(horizon);
    if let Some(limit) = execution_horizon {
        overlap = overlap.min(limit);
    }
    if overlap == 0 {
        return (target, mask);
    }
    target[..overlap * action_dim].copy_from_slice(&prev_remaining[..overlap * action_dim]);

    let hard_end = delay_steps.min(overlap);
    for w in &mut mask[..hard_end] {
        *w = 1.0;
    }
    if hard_end < overlap {
        let denom = ((overlap - hard_end + 1) as f64).max(1.0);
        let e_minus_1 = std::f64::consts::E - 1.0;
        for (idx, w) in mask[hard_end..overlap].iter_mut().enumerate() {
            let i = (hard_end + idx) as f64;
            let c_i = (overlap as f64 - i) / denom;
            let soft = c_i * (c_i.exp_m1() / e_minus_1);
            *w = soft as f32;
        }
    }
    (target, mask)
}

pub fn rlinf_guidance_scale(step: usize, num_steps: usize, guidance_clip: f32) -> f32 {
    let paper_tau = step as f64 / num_steps as f64;
    let denom = (paper_tau + 1e-4).max(1e-4);
    let raw = (1.0 - paper_tau) / denom;
    raw.min(f64::from(guidance_clip)).max(0.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_and_mask_match_rlinf_formula() {
        let prev = vec![0.5f32; 5 * 4];
        let (target, mask) = build_rtc_target_and_mask(&prev, 5, 10, 4, 2, None);
        assert_eq!(target.len(), 40);
        assert!(target[..20].iter().all(|&v| v == 0.5));
        assert!(target[20..].iter().all(|&v| v == 0.0));
        assert_eq!(mask[0], 1.0);
        assert_eq!(mask[1], 1.0);
        assert!((mask[2] - 0.4876).abs() < 1e-3, "mask[2]={}", mask[2]);
        assert!((mask[3] - 0.1888).abs() < 1e-3, "mask[3]={}", mask[3]);
        assert!((mask[4] - 0.0413).abs() < 1e-3, "mask[4]={}", mask[4]);
        assert!(mask[5..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn execution_horizon_caps_overlap_and_zeroes_the_tail() {
        let prev = vec![0.5f32; 8 * 4];
        let (target, mask) = build_rtc_target_and_mask(&prev, 8, 10, 4, 3, Some(5));
        assert_eq!(mask[..3], [1.0; 3]);
        assert!((mask[3] - 0.3677).abs() < 2e-3, "mask[3]={}", mask[3]);
        assert!((mask[4] - 0.0768).abs() < 2e-3, "mask[4]={}", mask[4]);
        assert!(mask[5..].iter().all(|&v| v == 0.0));
        assert!(target[..20].iter().all(|&v| v == 0.5));
        assert!(target[20..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn guidance_scale_matches_rlinf_schedule() {
        assert_eq!(rlinf_guidance_scale(0, 10, 5.0), 5.0);
        assert_eq!(rlinf_guidance_scale(1, 10, 5.0), 5.0);
        assert!((rlinf_guidance_scale(2, 10, 5.0) - 3.9980).abs() < 1e-3);
        assert!((rlinf_guidance_scale(5, 10, 5.0) - 0.9998).abs() < 1e-3);
        assert!((rlinf_guidance_scale(9, 10, 5.0) - 0.1111).abs() < 1e-3);
    }
}
