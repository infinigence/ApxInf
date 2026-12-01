use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_cuda_new::{ExecutionSession, PreparedPhase};
use apxinf_model::cuda_qwen3_tts::code2wav::Code2WavDecoder;
use apxinf_model::cuda_qwen3_tts::code2wav_dump::read_f32;
use apxinf_model::cuda_qwen3_tts::decoder::DecoderStages;
use apxinf_model::cuda_qwen3_tts::model::Qwen3TtsModel;
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const PREFILL_TOKENS: usize = 114;
const N_Q: usize = 16;
const TALKER_EOS: i32 = 2150;
const SESSION_MIB_DEFAULT: usize = 1664;
const FREQ_GPC: &str = "/sys/class/devfreq/gpu-gpc-0/cur_freq";
const FREQ_NVD: &str = "/sys/class/devfreq/gpu-nvd-0/cur_freq";
const FREQ_BWMGR: &str = "/sys/class/devfreq/bwmgr/cur_freq";
const FREQ_INTERVAL_MS: u64 = 20;
const USAGE: &str = "usage: tts_state_probe --codec <dir> --ckpt <dir> --bins <dir> [--mode ddp|pdd|dddp|dddd] [--frames 48] [--repeat 1] [--codec-eager] [--frames-tsv <path>] [--freq-tsv <path>] [--dump-pcm <path>] [--dump-codes <path>]";

#[derive(Clone, Copy)]
enum Op {
    Decode,
    Probe,
}

impl Op {
    fn tag(self) -> char {
        match self {
            Op::Decode => 'd',
            Op::Probe => 'p',
        }
    }
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn number(args: &[String], name: &str, default: usize) -> Result<usize, Box<dyn std::error::Error>> {
    match arg_value(args, name) {
        Some(value) => Ok(value
            .parse()
            .map_err(|_| format!("{name}: not a number: {value}"))?),
        None => Ok(default),
    }
}

fn parse_ops(mode: &str) -> Result<Vec<Op>, Box<dyn std::error::Error>> {
    if mode.is_empty() {
        return Err("--mode must not be empty".into());
    }
    mode.chars()
        .map(|step| -> Result<Op, Box<dyn std::error::Error>> {
            match step {
                'd' => Ok(Op::Decode),
                'p' => Ok(Op::Probe),
                _ => Err(format!("--mode: unknown step '{step}' (use d or p)").into()),
            }
        })
        .collect()
}

fn ns_since(t0: Instant) -> u64 {
    t0.elapsed().as_nanos() as u64
}

fn read_bits(path: &Path) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
    let raw = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(raw
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn row(bits: &[u16], index: usize) -> Vec<bf16> {
    let base = index * TXT_HIDDEN;
    bits[base..base + TXT_HIDDEN]
        .iter()
        .map(|value| bf16::from_bits(*value))
        .collect()
}

fn median(values: &mut Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn quantile(values: &mut Vec<f64>, q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    if values.len() == 1 {
        return values[0];
    }
    let pos = (values.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(values.len() - 1);
    values[lo] + (values[hi] - values[lo]) * (pos - lo as f64)
}

fn millis(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn session_bytes() -> usize {
    let mib = std::env::var("APXINF_C2W_SESSION_MIB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SESSION_MIB_DEFAULT);
    mib * 1024 * 1024
}

fn read_freq_text(path: &str) -> String {
    std::fs::read_to_string(path)
        .map(|text| text.trim().to_string())
        .unwrap_or_else(|_| "NA".to_string())
}

fn spawn_freq_sampler(
    t0: Instant,
    stop: Arc<AtomicBool>,
    interval_ms: u64,
) -> std::thread::JoinHandle<Vec<String>> {
    std::thread::spawn(move || {
        let step = std::time::Duration::from_millis(interval_ms.max(1));
        let mut rows: Vec<String> = Vec::new();
        let mut deadline = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            let ns = ns_since(t0);
            rows.push(format!(
                "{ns}\t{}\t{}\t{}",
                read_freq_text(FREQ_GPC),
                read_freq_text(FREQ_NVD),
                read_freq_text(FREQ_BWMGR)
            ));
            deadline += step;
            let now = Instant::now();
            if deadline > now {
                std::thread::sleep(deadline - now);
            } else {
                deadline = now;
            }
        }
        rows
    })
}

fn codec_graph(
    decoder: &Code2WavDecoder,
    codes: &[i32],
    frames: usize,
) -> Result<(f64, Vec<f32>), Box<dyn std::error::Error>> {
    let capacity = session_bytes();
    let t_build = Instant::now();
    let indices = decoder.upload_indices(codes, frames)?;
    let session =
        ExecutionSession::with_capacity_pinning_prepared_buffers(capacity, decoder.ctx().device_id())?;
    let mut waveform: Option<Tensor> = None;
    let phase = PreparedPhase::prepare_and_capture(decoder.ctx(), session, || {
        waveform = Some(decoder.decode_indices(&indices, frames)?);
        Ok(())
    })
    .map_err(|error| {
        format!(
            "codec graph capture failed frames={frames} capacity={:.1} MiB: {error}",
            capacity as f64 / (1024.0 * 1024.0)
        )
    })?;
    let waveform = waveform.ok_or("codec graph capture ran no forward")?;
    eprintln!(
        "[state] codec_graph frames={frames} capacity={:.1} MiB peak={:.1} MiB nodes={} build={:.2}",
        capacity as f64 / (1024.0 * 1024.0),
        phase.workspace_used() as f64 / (1024.0 * 1024.0),
        phase.node_count().unwrap_or(0),
        millis(t_build)
    );
    let t_replay = Instant::now();
    phase.replay()?;
    let samples = read_f32(decoder.ctx(), &waveform)?;
    let elapsed = millis(t_replay);
    std::hint::black_box(&indices);
    std::hint::black_box(&phase);
    Ok((elapsed, samples))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    if flag(&args, "--help") || flag(&args, "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let codec_dir = arg_value(&args, "--codec").ok_or(USAGE)?;
    let checkpoint = arg_value(&args, "--ckpt").ok_or(USAGE)?;
    let bins = arg_value(&args, "--bins").ok_or(USAGE)?;
    if arg_value(&args, "--codes").is_some() {
        return Err("tts_state_probe needs the model: drop --codes".into());
    }
    let mode_str = arg_value(&args, "--mode").unwrap_or_else(|| "ddp".to_string());
    let ops = parse_ops(&mode_str)?;
    let dump_pcm = arg_value(&args, "--dump-pcm");
    let dump_codes = arg_value(&args, "--dump-codes");
    let frames_tsv = arg_value(&args, "--frames-tsv");
    let freq_tsv = arg_value(&args, "--freq-tsv");
    let codec_eager = flag(&args, "--codec-eager");
    let repeat = number(&args, "--repeat", 1)?.max(1);
    let frames = number(&args, "--frames", 48)?;
    if frames == 0 {
        return Err("--frames must be positive".into());
    }

    let decoder = Code2WavDecoder::load(Path::new(&codec_dir), 0, true)?;

    let step_bits = read_bits(&Path::new(&bins).join("step_embeds.bf16"))?;
    if step_bits.is_empty() || step_bits.len() % TXT_HIDDEN != 0 {
        return Err(format!(
            "step_embeds.bf16 holds {} bf16 values, not whole {TXT_HIDDEN}-wide rows",
            step_bits.len()
        )
        .into());
    }
    let step_rows = step_bits.len() / TXT_HIDDEN;

    let prefill_flat: Vec<bf16> = {
        let path = Path::new(&bins).join("prefill_embeds.bf16");
        match read_bits(&path) {
            Ok(bits) if bits.len() == PREFILL_TOKENS * TXT_HIDDEN => {
                bits.iter().map(|value| bf16::from_bits(*value)).collect()
            }
            _ => {
                eprintln!("[state] WARN synthesized prefill embeds");
                (0..PREFILL_TOKENS)
                    .flat_map(|index| row(&step_bits, index % step_rows))
                    .collect()
            }
        }
    };

    let model = Qwen3TtsModel::load(Path::new(&checkpoint), 0, true)?;
    let embeds = Tensor::from_bf16(
        Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]),
        &prefill_flat,
    )?;
    let embeds_dev = transfers::to_cuda(&embeds, 0)?;

    let mut stages = DecoderStages::new();
    let t_warmup = Instant::now();
    let warmup_code = model.prefill(&embeds_dev, Some(&mut stages))?;
    let prefill_warmup_ms = millis(t_warmup);
    eprintln!("[state] prefill_warmup first_code={warmup_code}");

    let final_norm = stages
        .final_norm
        .as_ref()
        .ok_or("prefill stages missing final_norm")?;
    let host_norm = transfers::to_cpu(final_norm)?;
    let norm_vals = host_norm.as_bf16()?;
    let tail = (PREFILL_TOKENS - 1) * TXT_HIDDEN;
    let prefill_last_hidden: Vec<bf16> = norm_vals[tail..tail + TXT_HIDDEN].to_vec();

    let t_prefill = Instant::now();
    let first_code = model.prefill(&embeds_dev, None)?;
    let prefill_ms = millis(t_prefill);
    eprintln!("[state] prefill first_code={first_code}");

    let mut position_base = PREFILL_TOKENS;
    let mut frame_rows: Vec<String> = Vec::new();
    frame_rows.push(
        "kind\tloop\trep\top\tframe\tloop_start_ns\tt_start_ns\tt_end_ns\tdur_ns".to_string(),
    );
    let mut agg: BTreeMap<(usize, char), Vec<f64>> = BTreeMap::new();
    let mut decode_loop_order: Vec<usize> = Vec::new();
    let mut mismatches = 0usize;
    let mut decode_drift = 0usize;
    let mut last_samples: Vec<f32> = Vec::new();
    let mut last_codes: Vec<i32> = Vec::new();
    let mut cp_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut codec_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut ran_cp_reps = 0usize;

    let stop = Arc::new(AtomicBool::new(false));
    let sampler = spawn_freq_sampler(t0, stop.clone(), FREQ_INTERVAL_MS);

    for rep in 0..repeat {
        let mut dec_codes: Vec<Vec<i32>> = Vec::new();
        let mut probe_codes: Option<Vec<i32>> = None;
        let mut hiddens: Vec<Vec<bf16>> = Vec::new();

        for (index, op) in ops.iter().enumerate() {
            let loop_no = index + 1;
            let tag = op.tag();
            if tag == 'd' && !decode_loop_order.contains(&loop_no) {
                decode_loop_order.push(loop_no);
            }
            let loop_start = ns_since(t0);
            let mut durs: Vec<f64> = Vec::with_capacity(frames);
            match op {
                Op::Decode => {
                    let mut codes: Vec<i32> = Vec::with_capacity(frames);
                    for frame in 0..frames {
                        let start = ns_since(t0);
                        let input = row(&step_bits, frame % step_rows);
                        let code = model.decode_step(&input, position_base + frame)?;
                        let end = ns_since(t0);
                        durs.push((end - start) as f64 / 1e6);
                        codes.push(code);
                        frame_rows.push(format!(
                            "frame\t{loop_no}\t{rep}\t{tag}\t{frame}\t{loop_start}\t{start}\t{end}\t{}",
                            end - start
                        ));
                    }
                    dec_codes.push(codes);
                }
                Op::Probe => {
                    let mut codes: Vec<i32> = Vec::with_capacity(frames);
                    let mut hid: Vec<Vec<bf16>> = Vec::with_capacity(frames);
                    for frame in 0..frames {
                        let start = ns_since(t0);
                        let input = row(&step_bits, frame % step_rows);
                        let (code, hidden, _logits) =
                            model.decode_step_probe(&input, position_base + frame)?;
                        let end = ns_since(t0);
                        durs.push((end - start) as f64 / 1e6);
                        codes.push(code);
                        hid.push(hidden);
                        frame_rows.push(format!(
                            "frame\t{loop_no}\t{rep}\t{tag}\t{frame}\t{loop_start}\t{start}\t{end}\t{}",
                            end - start
                        ));
                    }
                    probe_codes = Some(codes);
                    hiddens = hid;
                }
            }
            let loop_end = ns_since(t0);
            frame_rows.push(format!(
                "loop\t{loop_no}\t{rep}\t{tag}\t-1\t{loop_start}\t{loop_start}\t{loop_end}\t{}",
                loop_end - loop_start
            ));
            let mut p50_vals = durs.clone();
            let mut p95_vals = durs.clone();
            let p50 = quantile(&mut p50_vals, 0.5);
            let p95 = quantile(&mut p95_vals, 0.95);
            agg.entry((loop_no, tag)).or_default().extend_from_slice(&durs);
            eprintln!(
                "[state-loop] rep={rep} loop={loop_no} op={tag} n={} p50={p50:.3} p95={p95:.3} first={:.3}",
                durs.len(),
                durs.first().copied().unwrap_or(0.0)
            );
        }

        if let Some(reference) = &probe_codes {
            for codes in &dec_codes {
                for frame in 0..frames {
                    if codes[frame] != reference[frame] {
                        mismatches += 1;
                        eprintln!(
                            "[state] codes mismatch rep={rep} frame={frame} decode={} probe={}",
                            codes[frame], reference[frame]
                        );
                    }
                }
            }
        }
        for index in 1..dec_codes.len() {
            for frame in 0..frames {
                if dec_codes[0][frame] != dec_codes[index][frame] {
                    decode_drift += 1;
                    eprintln!(
                        "[state] decode drift rep={rep} frame={frame} loop1={} loop{}={}",
                        dec_codes[0][frame],
                        index + 1,
                        dec_codes[index][frame]
                    );
                }
            }
        }

        let mut cp_ms = 0.0;
        let mut codec_ms = 0.0;
        let mut sample_count = 0usize;
        if let (Some(talker_codes), true) = (dec_codes.first(), hiddens.len() == frames) {
            let t_cp = Instant::now();
            let mut all_codes: Vec<i32> = Vec::with_capacity(frames * N_Q);
            let predicted0 = model.predictor_step(&prefill_last_hidden, first_code)?;
            all_codes.push(first_code);
            all_codes.extend_from_slice(&predicted0);
            for frame in 0..frames - 1 {
                let predicted = model.predictor_step(&hiddens[frame], talker_codes[frame])?;
                all_codes.push(talker_codes[frame]);
                all_codes.extend_from_slice(&predicted);
            }
            cp_ms = millis(t_cp);
            cp_times.push(cp_ms);
            ran_cp_reps += 1;

            let mut valid_frames = frames;
            if let Some(eos_at) = all_codes
                .chunks_exact(N_Q)
                .position(|frame| frame[0] == TALKER_EOS)
            {
                eprintln!(
                    "[state] eos rep={rep} frame={eos_at} code={} frames {frames} -> {eos_at}",
                    all_codes[eos_at * N_Q]
                );
                all_codes.truncate(eos_at * N_Q);
                valid_frames = eos_at;
            }

            let (elapsed, decoded) = if codec_eager {
                let t_codec = Instant::now();
                let decoded = decoder.chunked_decode(&all_codes, valid_frames)?;
                (millis(t_codec), decoded)
            } else {
                codec_graph(&decoder, &all_codes, valid_frames)?
            };
            codec_ms = elapsed;
            codec_times.push(codec_ms);
            sample_count = decoded.len();
            last_samples = decoded;
            last_codes = all_codes;
        }

        eprintln!(
            "[state-rep] rep={rep} mode={mode_str} cp={cp_ms:.2} codec={codec_ms:.2} samples={sample_count} frames={frames}"
        );
        position_base += frames;
    }

    stop.store(true, Ordering::Relaxed);
    let freq_rows = sampler.join().map_err(|_| "freq sampler thread panicked")?;

    if let Some(path) = &frames_tsv {
        let mut text = String::new();
        for row in &frame_rows {
            text.push_str(row);
            text.push('\n');
        }
        std::fs::write(path, text).map_err(|error| format!("{path}: {error}"))?;
        eprintln!("[state] wrote {} frame rows -> {path}", frame_rows.len() - 1);
    }

    if let Some(path) = &freq_tsv {
        let mut text = String::from("ns\tgpc_hz\tnvd_hz\tbwmgr_hz\n");
        for row in &freq_rows {
            text.push_str(row);
            text.push('\n');
        }
        std::fs::write(path, text).map_err(|error| format!("{path}: {error}"))?;
        eprintln!("[state] wrote {} freq rows -> {path}", freq_rows.len());
    }

    if let Some(path) = &dump_pcm {
        let mut bytes: Vec<u8> = Vec::with_capacity(last_samples.len() * 4);
        for value in &last_samples {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, &bytes).map_err(|error| format!("{path}: {error}"))?;
        eprintln!("[state] wrote {} samples -> {path}", last_samples.len());
    }

    if let Some(path) = &dump_codes {
        if last_codes.is_empty() {
            eprintln!("[state] no codes to dump (mode={mode_str} produced none)");
        } else {
            let mut bytes: Vec<u8> = Vec::with_capacity(last_codes.len() * 4);
            for value in &last_codes {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(path, &bytes).map_err(|error| format!("{path}: {error}"))?;
            eprintln!(
                "[state] wrote {} code ids ({} frames x {N_Q}) -> {path}",
                last_codes.len(),
                last_codes.len() / N_Q
            );
        }
    }

    println!(
        "[state] mode={mode_str} frames={frames} repeat={repeat} steps={} codec_mismatch={mismatches} decode_drift={decode_drift} cp_reps={ran_cp_reps} prefill_warmup={prefill_warmup_ms:.2} prefill={prefill_ms:.2}",
        ops.len()
    );

    let mut keys: Vec<(usize, char)> = agg.keys().copied().collect();
    keys.sort();
    for (loop_no, tag) in keys {
        let mut values = agg.get(&(loop_no, tag)).cloned().unwrap_or_default();
        let mut p95_values = values.clone();
        let count = values.len();
        let p50 = quantile(&mut values, 0.5);
        let p95 = quantile(&mut p95_values, 0.95);
        println!(
            "[state-sum] mode={mode_str} loop={loop_no} op={tag} n={count} p50={p50:.3} p95={p95:.3}"
        );
    }

    if decode_loop_order.len() >= 2 {
        let a = decode_loop_order[0];
        let b = decode_loop_order[1];
        let mut a_vals = agg.get(&(a, 'd')).cloned().unwrap_or_default();
        let mut b_vals = agg.get(&(b, 'd')).cloned().unwrap_or_default();
        let a_p50 = quantile(&mut a_vals, 0.5);
        let b_p50 = quantile(&mut b_vals, 0.5);
        println!(
            "[state-cmp] mode={mode_str} a_loop={a} b_loop={b} a_p50={a_p50:.3} b_p50={b_p50:.3} delta={:.3}",
            b_p50 - a_p50
        );
    }

    let mut cp_median = cp_times.clone();
    let mut codec_median = codec_times.clone();
    println!(
        "[state] cp_p50={:.3} codec_p50={:.3}",
        median(&mut cp_median),
        median(&mut codec_median)
    );
    Ok(())
}
