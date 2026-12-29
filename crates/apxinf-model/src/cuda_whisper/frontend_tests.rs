//! Frontend parity tests against the frozen GPU torch.stft oracle.
//!
//! Env: APXINF_WHISPER_FIXTURES (fixtures root or fixtures/frontend) and
//! APXINF_WHISPER_CHECKPOINT (converted checkpoint dir). Run serially: the
//! fixture-gated GPU tests share one CUDA context per test process.

use super::frontend::{Frontend, FRAMES, MELS, SAMPLES};
use super::test_fixtures::{within_tol, worst_error};
use super::weights::Weights;
use apxinf_core::DType;
use apxinf_cuda_new::CudaContext as Context;

fn read_f32(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// Read an .npy f32 matrix with explicit fortran-order handling: returns
/// row-major data + (rows, cols). The torch GPU oracles are saved in fortran
/// order (column-major), which a naive row-major read silently transposes.
fn load_oracle_f(path: &std::path::Path) -> (Vec<f32>, usize, usize) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = String::from_utf8_lossy(&bytes[10..10 + header_len]).to_string();
    let shape_part = header
        .split("'shape':")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap()
        .to_string();
    let dims: Vec<usize> = shape_part
        .trim_start_matches(" (")
        .split(',')
        .filter_map(|d| d.trim().parse::<usize>().ok())
        .collect();
    let fortran = header.contains("'fortran_order': True");
    let data = &bytes[10 + header_len..];
    let rowmajor: Vec<f32> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let (rows, cols) = (dims[0], dims[1]);
    if !fortran {
        return (rowmajor, rows, cols);
    }
    let mut out = vec![0.0f32; rowmajor.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = rowmajor[c * rows + r];
        }
    }
    (out, rows, cols)
}

#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn frontend_matches_gpu_oracle() {
    let fixtures = super::test_fixtures::fixture_dir(super::test_fixtures::FRONTEND);
    let checkpoint = super::test_fixtures::checkpoint_dir();

    let ctx = Context::new(0).unwrap();
    let mut weights = Weights::load(&checkpoint).unwrap();
    let frontend = Frontend::load(&mut weights, &ctx).unwrap();

    // Upload the waveform.
    let wave = read_f32(&fixtures.join("waveform_30s.f32"));
    assert_eq!(wave.len(), SAMPLES);
    let host = apxinf_core::Tensor::from_f32(vec![SAMPLES], &wave).unwrap();
    let device = apxinf_cuda_new::transfers::to_cuda(&host, ctx.device_id()).unwrap();

    let mel = frontend.run(&ctx, &device).unwrap();
    assert_eq!(mel.shape().dims(), &[1, FRAMES, MELS]);
    assert_eq!(mel.dtype(), DType::F16);

    // Compare against the oracle (saved [128, 3000] fortran-order).
    let (oracle, mr, mc) = load_oracle_f(&fixtures.join("mel_oracle_gpu.npy"));
    assert_eq!((mr, mc), (MELS, FRAMES), "oracle mel shape");

    let buffer = apxinf_cuda_new::CudaBuffer::from_tensor(&mel).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    let ours: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect();
    // ours is [3000, 128] row-major (frames, mels); oracle is [128, 3000].
    let mut worst = 0.0f32;
    let mut violations = 0usize;
    for f in 0..FRAMES {
        for m in 0..MELS {
            let got = ours[f * MELS + m];
            let want = oracle[m * FRAMES + f];
            if !within_tol(got, want, 0.02, 0.02) {
                violations += 1;
            }
            worst = worst.max(worst_error(got, want));
        }
    }
    println!("frontend parity: worst={worst:.6} violations={violations}");
    assert_eq!(violations, 0, "frontend mel exceeded component tolerance");
}
