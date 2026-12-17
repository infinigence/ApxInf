//! Decoder parity tests against the frozen HF GPU oracle (real speech).

use std::path::PathBuf;

use super::decoder::{ids_to_device, Decoder, MAX_TARGET_POSITIONS};
use super::encoder::ENC_FRAMES;
use super::weights::Weights;
use apxinf_cuda_new::CudaContext as Context;

pub(crate) fn read_f32(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// Read an .npy f32 array (row-major; fortran-order transposed).
pub(crate) fn load_npy(path: &std::path::Path) -> (Vec<f32>, Vec<usize>) {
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
    if !fortran || dims.len() < 2 {
        return (rowmajor, dims);
    }
    let mut out = vec![0.0f32; rowmajor.len()];
    let mut rm_strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        rm_strides[i] = rm_strides[i + 1] * dims[i + 1];
    }
    for idx in 0..rowmajor.len() {
        let mut rem = idx;
        let mut fidx = 0usize;
        let mut fs = 1usize;
        for i in 0..dims.len() {
            let c = rem / rm_strides[i];
            rem %= rm_strides[i];
            fidx += c * fs;
            fs *= dims[i];
        }
        out[idx] = rowmajor[fidx];
    }
    (out, dims)
}

fn read_f16_host(ctx: &Context, tensor: &apxinf_core::Tensor) -> Vec<f32> {
    ctx.synchronize().unwrap();
    let buffer = apxinf_cuda_new::CudaBuffer::from_tensor(tensor).unwrap();
    let mut bytes = vec![0u8; buffer.len()];
    buffer.copy_to_host(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect()
}

#[test]
#[ignore = "requires APXINF_WHISPER_FIXTURES and APXINF_WHISPER_CHECKPOINT"]
fn decoder_matches_gpu_oracle() {
    let fixtures = PathBuf::from(std::env::var("APXINF_WHISPER_FIXTURES").unwrap());
    let dec_dir = fixtures.parent().unwrap().join("decoder");
    let checkpoint = PathBuf::from(std::env::var("APXINF_WHISPER_CHECKPOINT").unwrap());

    let ctx = Context::new(0).unwrap();
    let mut weights = Weights::load(&checkpoint).unwrap();
    let decoder = Decoder::new(4);

    // Token sequence: 4 prefix + generated + EOS (length comes from the fixture).
    let tokens: Vec<i32> = {
        let text = std::fs::read_to_string(dec_dir.join("greedy_tokens.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect()
    };
    let t_steps = tokens.len() - 1; // teacher-forced positions
    assert!(t_steps >= 8, "fixture sequence too short");
    assert_eq!(tokens.last(), Some(&50257));

    // Teacher-forced input: tokens[:-1].
    let input: Vec<i32> = tokens[..t_steps].to_vec();

    // Load the oracle encoder memory [1500, 1280] F16 -> [1, 1500, 1280].
    let (enc, enc_dims) = load_npy(&dec_dir.join("enc_final.npy"));
    assert_eq!(enc_dims, vec![ENC_FRAMES, 1280]);
    let enc_f16: Vec<half::f16> = enc.iter().map(|v| half::f16::from_f32(*v)).collect();
    let host = apxinf_core::Tensor::from_f16(vec![ENC_FRAMES, 1280], &enc_f16).unwrap();
    let memory = apxinf_cuda_new::transfers::to_cuda(&host, ctx.device_id()).unwrap();
    let memory = memory
        .reshape(apxinf_core::Shape::new(vec![1, ENC_FRAMES, 1280]))
        .unwrap();

    let mut caches = decoder.alloc_caches(&ctx).unwrap();
    decoder
        .bind_encoder(&ctx, &mut weights, &mut caches, &memory)
        .unwrap();

    // --- Stage-level comparison: embed + each layer output ---
    {
        let ids_dbg = ids_to_device(&ctx, &input).unwrap();
        let mut caches_dbg = decoder.alloc_caches(&ctx).unwrap();
        decoder
            .bind_encoder(&ctx, &mut weights, &mut caches_dbg, &memory)
            .unwrap();
        let mut hidden = decoder
            .embed(&ctx, &mut weights, &ids_dbg, 0, t_steps)
            .unwrap();
        let ours_emb = read_f16_host(&ctx, &hidden);
        let (oracle_emb, e_dims) = load_npy(&dec_dir.join("dec_stage_in0.npy"));
        assert_eq!(e_dims, vec![t_steps, 1280]);
        let mut worst = 0.0f32;
        let mut viol = 0usize;
        for i in 0..t_steps * 1280 {
            let err = (ours_emb[i] - oracle_emb[i]).abs();
            if err > 0.02 + 0.02 * oracle_emb[i].abs() {
                viol += 1;
            }
            worst = worst.max(err);
        }
        println!(
            "stage embed: worst={worst:.6} violations={viol} of {}",
            t_steps * 1280
        );
        let (oracle_layers, lo_dims) = load_npy(&dec_dir.join("dec_layer_outs.npy"));
        assert!(lo_dims == vec![4, t_steps, 1280] || lo_dims == vec![4, 1, t_steps, 1280]);
        for layer in 0..4usize {
            let mut blocks: Vec<apxinf_core::Tensor> = Vec::new();
            hidden = decoder
                .layer(
                    &ctx,
                    &mut weights,
                    &mut caches_dbg,
                    layer,
                    &hidden,
                    0,
                    Some(&mut blocks),
                )
                .unwrap();
            if layer == 0 {
                for (bi, name) in ["block1", "block2"].iter().enumerate() {
                    let ours_b = read_f16_host(&ctx, &blocks[bi]);
                    let (oracle_b, _) = load_npy(&dec_dir.join(format!("dec_l0_{name}.npy")));
                    let mut worst = 0.0f32;
                    let mut viol = 0usize;
                    for i in 0..t_steps * 1280 {
                        let err = (ours_b[i] - oracle_b[i]).abs();
                        if err > 0.02 + 0.02 * oracle_b[i].abs() {
                            viol += 1;
                        }
                        worst = worst.max(err);
                    }
                    println!("stage l0 {name}: worst={worst:.6} violations={viol}");
                }
            }
            let ours = read_f16_host(&ctx, &hidden);
            let off = layer * t_steps * 1280;
            let mut worst = 0.0f32;
            let mut viol = 0usize;
            for i in 0..t_steps * 1280 {
                let err = (ours[i] - oracle_layers[off + i]).abs();
                if err > 0.02 + 0.02 * oracle_layers[off + i].abs() {
                    viol += 1;
                }
                worst = worst.max(err);
            }
            println!("stage layer {layer}: worst={worst:.6} violations={viol}");
        }
    }

    // --- Part 1: teacher-forced full-sequence forward ---
    let ids = ids_to_device(&ctx, &input).unwrap();
    let (hidden, logits) = decoder
        .forward(&ctx, &mut weights, &mut caches, &ids, 0)
        .unwrap();
    assert_eq!(hidden.shape().dims(), &[t_steps, 1280]);
    assert_eq!(logits.shape().dims(), &[t_steps, 51866]);

    let ours_hidden = read_f16_host(&ctx, &hidden);
    let (oracle_hidden, h_dims) = load_npy(&dec_dir.join("dec_final_hidden.npy"));
    assert_eq!(h_dims, vec![t_steps, 1280]);
    let mut worst_h = 0.0f32;
    let mut viol_h = 0usize;
    for i in 0..t_steps * 1280 {
        let err = (ours_hidden[i] - oracle_hidden[i]).abs();
        let tol = 0.02 + 0.02 * oracle_hidden[i].abs();
        if err > tol {
            viol_h += 1;
        }
        worst_h = worst_h.max(err);
    }
    println!(
        "hidden parity: worst={worst_h:.6} violations={viol_h} of {}",
        t_steps * 1280
    );

    let ours_logits = read_f16_host(&ctx, &logits);
    let (oracle_logits, l_dims) = load_npy(&dec_dir.join("dec_logits.npy"));
    assert_eq!(l_dims, vec![t_steps, 51866]);
    let mut worst_l = 0.0f32;
    let mut viol_l = 0usize;
    let mut argmax_match = 0usize;
    for row in 0..t_steps {
        let mut best_ours = (f32::NEG_INFINITY, 0usize);
        let mut best_oracle = (f32::NEG_INFINITY, 0usize);
        for col in 0..51866 {
            let i = row * 51866 + col;
            let err = (ours_logits[i] - oracle_logits[i]).abs();
            let tol = 0.02 + 0.02 * oracle_logits[i].abs();
            if err > tol {
                viol_l += 1;
            }
            worst_l = worst_l.max(err);
            if ours_logits[i] > best_ours.0 {
                best_ours = (ours_logits[i], col);
            }
            if oracle_logits[i] > best_oracle.0 {
                best_oracle = (oracle_logits[i], col);
            }
        }
        if best_ours.1 == best_oracle.1 {
            argmax_match += 1;
        } else {
            println!(
                "argmax mismatch at row {row}: ours {} (oracle row argmax {})",
                best_ours.1, best_oracle.1
            );
        }
    }
    println!(
        "logits parity: worst={worst_l:.6} violations={viol_l} of {} argmax_match={argmax_match}/{t_steps}",
        t_steps * 51866
    );

    // F16 layer-to-layer chaos accumulates mildly (4 layers x 3 blocks):
    // envelope criterion like the encoder — bounded drift, argmax exact.
    assert!(
        viol_h <= t_steps * 1280 / 1000 && worst_h <= 0.15,
        "decoder hidden outside F16 envelope: {viol_h} violations, worst {worst_h}"
    );
    assert!(
        viol_l <= t_steps * 51866 / 1000 && worst_l <= 0.15,
        "decoder logits outside F16 envelope: {viol_l} violations, worst {worst_l}"
    );
    assert_eq!(
        argmax_match, t_steps,
        "argmax mismatch against oracle logits"
    );

    // --- Part 2: incremental decode, fresh caches, token by token ---
    let mut caches2 = decoder.alloc_caches(&ctx).unwrap();
    decoder
        .bind_encoder(&ctx, &mut weights, &mut caches2, &memory)
        .unwrap();
    for (pos, token) in input.iter().enumerate() {
        let ids = ids_to_device(&ctx, &[*token]).unwrap();
        let (_, logits) = decoder
            .forward(&ctx, &mut weights, &mut caches2, &ids, pos)
            .unwrap();
        let row = read_f16_host(&ctx, &logits);
        // Compare with the teacher-forced run's row.
        let start = pos * 51866;
        let mut worst = 0.0f32;
        for col in 0..51866 {
            let err = (row[col] - ours_logits[start + col]).abs();
            worst = worst.max(err);
        }
        if worst > 0.02 {
            println!("incremental row {pos}: worst={worst:.6}");
        }
        // Single-token vs batched GEMM reduction orders differ; drift stays
        // in the F16 envelope. Argmax agreement is asserted in Part 3.
        assert!(worst <= 0.06, "incremental row {pos} diverged: {worst}");
    }
    println!("incremental decode matches teacher-forced run (all {t_steps} rows)");

    // --- Part 3: greedy continuation check ---
    // Feed tokens one at a time and verify argmax(tokens[0..k]) ==
    // tokens[k+1] for k >= 3 (the prefix fixes language/task; generation
    // semantics masking is Stage 7, so verify raw argmax alignment only
    // where the oracle sequence itself was produced greedily).
    let mut caches3 = decoder.alloc_caches(&ctx).unwrap();
    decoder
        .bind_encoder(&ctx, &mut weights, &mut caches3, &memory)
        .unwrap();
    let mut matched = 0usize;
    let mut checked = 0usize;
    for pos in 0..t_steps {
        let ids = ids_to_device(&ctx, &[tokens[pos]]).unwrap();
        let (_, logits) = decoder
            .forward(&ctx, &mut weights, &mut caches3, &ids, pos)
            .unwrap();
        let row = read_f16_host(&ctx, &logits);
        let mut best = (f32::NEG_INFINITY, 0usize);
        for col in 0..51866 {
            if row[col] > best.0 {
                best = (row[col], col);
            }
        }
        let next = tokens[pos + 1];
        if best.1 as i32 == next {
            matched += 1;
        } else {
            // The oracle used suppression masks; mismatches here are
            // expected only when the suppressed token would have won.
            println!("step {pos}: ours {} vs oracle {next}", best.1);
        }
        checked += 1;
    }
    println!("greedy argmax matches oracle sequence: {matched}/{checked}");
    // With no suppression applied, the raw argmax should still mostly agree;
    // exact equality is asserted in Stage 7 with the mask in place.
    assert!(
        matched + 3 >= t_steps,
        "raw argmax agreement too low: {matched}/{t_steps}"
    );
    let _ = MAX_TARGET_POSITIONS;
}
