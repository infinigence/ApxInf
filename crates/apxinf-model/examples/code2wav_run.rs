//! code2wav decoder runner: decode speech-tokenizer code frames to a waveform,
//! optionally capturing every stage for a per-tensor comparison.
//!
//! ```text
//! cargo run -p apxinf-model --features cuda --release --example code2wav_run -- \
//!     <checkpoint-dir> --codes codes_T8.i32 --frames 8 --dump stages-ours/T8
//! ```
//!
//! `--codes` holds little-endian i32 code ids, frame-major
//! (`frame * 16 + quantizer`). `--dump` writes one `.npy` per captured stage;
//! `--stop-after` halts right after that stage (`--help-stages` lists them).
//! `--chunked` decodes with the reference's 300-frame/25-context chunking and
//! writes the concatenated waveform (eager path; chunk shapes vary).
//!
//! Default decode path captures one CUDA graph per frame count and replays it:
//! the preparation traversal builds every native execution (and uploads the
//! weights and index tensors it touches) and the capture traversal records the
//! fixed-shape forward, so later calls are a single graph launch plus one
//! synchronization. `--dump`, `--stop-after`, `--chunked` and `--no-session`
//! keep the eager path; both paths must produce a bit-identical waveform.

use std::path::Path;
use std::time::Instant;

use apxinf_core::{Error, Tensor};
use apxinf_cuda_new::{ExecutionSession, PreparedPhase};
use apxinf_model::cuda_qwen3_tts::code2wav::{Code2WavDecoder, DecodeIndices, STAGES};
use apxinf_model::cuda_qwen3_tts::code2wav_dump::{read_f32, Tap};

/// Static arena for one decode shape. Allocations inside a session come from
/// this arena instead of fresh device buffers. Measured preparation peaks:
/// 535.7 MiB at 48 frames, 1283.1 MiB at 115 frames (bump-only arena, so it
/// scales with frame count); the default is 115-frame peak x 1.25.
/// `APXINF_C2W_SESSION_MIB` overrides it (MiB) for other shapes.
const SESSION_MIB_DEFAULT: usize = 1664;

fn session_bytes() -> usize {
    let mib = std::env::var("APXINF_C2W_SESSION_MIB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SESSION_MIB_DEFAULT);
    mib * 1024 * 1024
}

fn read_i32(path: &str) -> Vec<i32> {
    let raw = std::fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    raw.chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index]
}

/// Captured decode for one frame count. The graph addresses its own arena and
/// the caller-owned index tensors, so both are held here: `indices` first so it
/// outlives the captured nodes that read it.
struct DecodeGraph {
    frames: usize,
    indices: DecodeIndices,
    phase: PreparedPhase,
    waveform: Tensor,
}

impl DecodeGraph {
    fn build(
        decoder: &Code2WavDecoder,
        codes: &[i32],
        frames: usize,
    ) -> apxinf_core::Result<Self> {
        let capacity = session_bytes();
        let indices = decoder.upload_indices(codes, frames)?;
        let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            capacity,
            decoder.ctx().device_id(),
        )?;
        let mut waveform: Option<Tensor> = None;
        let capture = PreparedPhase::prepare_and_capture(decoder.ctx(), session, || {
            waveform = Some(decoder.decode_indices(&indices, frames)?);
            Ok(())
        });
        let phase = match capture {
            Ok(phase) => phase,
            Err(error) => {
                return Err(Error::Other(format!(
                    "code2wav graph capture failed frames={frames} capacity={:.1} MiB: {error}",
                    capacity as f64 / (1024.0 * 1024.0)
                )));
            }
        };
        let waveform = match waveform {
            Some(waveform) => waveform,
            None => {
                return Err(Error::Other(format!(
                    "code2wav graph capture ran no forward for {frames} frames"
                )));
            }
        };
        eprintln!(
            "[code2wav] graph frames={frames} capacity={:.1} MiB peak={:.1} MiB nodes={}",
            phase.workspace_capacity() as f64 / (1024.0 * 1024.0),
            phase.workspace_used() as f64 / (1024.0 * 1024.0),
            phase.node_count().unwrap_or(0),
        );
        Ok(Self {
            frames,
            indices,
            phase,
            waveform,
        })
    }

    fn replay(&self) -> apxinf_core::Result<()> {
        std::hint::black_box(self.frames);
        std::hint::black_box(&self.indices);
        std::hint::black_box(&self.waveform);
        self.phase.replay()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut checkpoint: Option<String> = None;
    let mut codes_path: Option<String> = None;
    let mut frames: Option<usize> = None;
    let mut dump: Option<String> = None;
    let mut stop_after: Option<String> = None;
    let mut iters = 0usize;
    let mut chunked = false;
    let mut out: Option<String> = None;
    let mut session_enabled = true;

    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--codes" => {
                codes_path = Some(args[index + 1].clone());
                index += 2;
            }
            "--frames" => {
                frames = Some(args[index + 1].parse()?);
                index += 2;
            }
            "--dump" => {
                dump = Some(args[index + 1].clone());
                index += 2;
            }
            "--stop-after" => {
                stop_after = Some(args[index + 1].clone());
                index += 2;
            }
            "--iters" => {
                iters = args[index + 1].parse()?;
                index += 2;
            }
            "--out" => {
                out = Some(args[index + 1].clone());
                index += 2;
            }
            "--chunked" => {
                chunked = true;
                index += 1;
            }
            "--no-session" => {
                session_enabled = false;
                index += 1;
            }
            "--help-stages" => {
                println!("{}", STAGES.join(" "));
                return Ok(());
            }
            other => {
                if checkpoint.is_none() && !other.starts_with("--") {
                    checkpoint = Some(other.to_owned());
                    index += 1;
                } else {
                    return Err(format!("unexpected argument {other}").into());
                }
            }
        }
    }

    let checkpoint =
        checkpoint.ok_or("usage: code2wav_run <checkpoint-dir> --codes <i32> --frames <n>")?;
    // The tap performs host copies mid-traversal and `--stop-after` halts it
    // early, so neither may run inside a captured graph; `--chunked` decodes
    // chunk lengths that vary, which would need one graph per chunk. Keep all
    // three on the eager path.
    let use_graph = session_enabled && stop_after.is_none() && dump.is_none() && !chunked;
    let codes_path = codes_path.ok_or("--codes is required")?;
    let codes = read_i32(&codes_path);
    let frames = frames.unwrap_or(codes.len() / 16);
    if codes.len() != frames * 16 {
        return Err(format!(
            "codes file holds {} ids, expected {} frames x 16",
            codes.len(),
            frames
        )
        .into());
    }

    let autotune = match std::env::var("APXINF_C2W_AUTOTUNE").as_deref() {
        Ok("0") => false,
        _ => true,
    };
    let decoder = Code2WavDecoder::load(Path::new(&checkpoint), 0, autotune)?;
    eprintln!(
        "[code2wav] frames={frames} samples={} stages={}",
        decoder.samples(frames),
        STAGES.len()
    );

    if chunked {
        let t_start = Instant::now();
        let samples = decoder.chunked_decode(&codes, frames)?;
        let elapsed = t_start.elapsed();
        eprintln!(
            "[code2wav] chunked decode {} samples in {:.3} s (rtf {:.4})",
            samples.len(),
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() / (samples.len() as f64 / 24_000.0)
        );
        if let Some(path) = &out {
            let mut bytes = Vec::with_capacity(samples.len() * 4);
            for value in &samples {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(path, &bytes)?;
            eprintln!("[code2wav] wrote {path}");
        }
        return Ok(());
    }

    // First pass captures stages (and may stop early).
    let mut tap = match &dump {
        Some(directory) => Some(Tap::new(Path::new(directory), stop_after.clone())?),
        None => None,
    };
    let mut graph: Option<DecodeGraph> = None;
    let mut eager_waveform: Option<Tensor> = None;
    let t_start = Instant::now();
    if use_graph {
        graph = Some(DecodeGraph::build(&decoder, &codes, frames)?);
    } else {
        eager_waveform = Some(decoder.decode_tapped(&codes, frames, tap.as_mut())?);
    }
    if let Some(sink) = tap.as_ref() {
        eprintln!(
            "[code2wav] captured {} stage tensors into {} (stop {:?})",
            sink.written(),
            dump.as_deref().unwrap_or("-"),
            stop_after
        );
    }
    decoder.ctx().synchronize().map_err(Error::Cuda)?;
    eprintln!(
        "[code2wav] first decode in {:.3} s",
        t_start.elapsed().as_secs_f64()
    );

    if let Some(captured) = &graph {
        captured.replay()?;
        decoder.ctx().synchronize().map_err(Error::Cuda)?;
    }
    let waveform = match (&graph, &eager_waveform) {
        (Some(captured), _) => &captured.waveform,
        (None, Some(eager)) => eager,
        (None, None) => {
            return Err("code2wav decode produced no waveform".into());
        }
    };
    let values = read_f32(decoder.ctx(), waveform)?;
    let peak = values
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()));
    eprintln!(
        "[code2wav] waveform shape {:?} peak {peak:.6} first {:?}",
        waveform.shape().dims(),
        &values[..values.len().min(8)]
    );
    if let Some(path) = &out {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, &bytes)?;
        eprintln!("[code2wav] wrote {path}");
    }

    if iters > 0 {
        let mut wall: Vec<f64> = Vec::with_capacity(iters);
        for iteration in 0..iters {
            let t_iteration = Instant::now();
            match &graph {
                Some(captured) => {
                    captured.replay()?;
                    decoder.ctx().synchronize().map_err(Error::Cuda)?;
                }
                None => {
                    let tensor = decoder.decode(&codes, frames)?;
                    decoder.ctx().synchronize().map_err(Error::Cuda)?;
                    std::hint::black_box(&tensor);
                }
            }
            let elapsed = t_iteration.elapsed().as_secs_f64();
            wall.push(elapsed);
            eprintln!("[code2wav] iter {iteration} {:.4} s", elapsed);
        }
        wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "[code2wav] iters={iters} p50={:.4} s p95={:.4} s min={:.4} s",
            percentile(&wall, 0.50),
            percentile(&wall, 0.95),
            wall[0]
        );
    }
    std::hint::black_box(&graph);
    Ok(())
}
