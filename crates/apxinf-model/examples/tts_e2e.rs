use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use apxinf_core::{Shape, Tensor};
use apxinf_cuda_new::transfers;
use apxinf_cuda_new::{CudaBuffer, CudaContext, ExecutionSession, PreparedPhase};
use apxinf_model::cuda_qwen3_tts::code2wav::{Code2WavDecoder, DecodeIndices};
use apxinf_model::cuda_qwen3_tts::code2wav_dump::read_f32;
use apxinf_model::cuda_qwen3_tts::decoder::DecoderStages;
use apxinf_model::cuda_qwen3_tts::model::{DramWarm, FirstFramePrewarm, Qwen3TtsModel};
use half::bf16;

const TXT_HIDDEN: usize = 2048;
const PREFILL_TOKENS: usize = 114;
const N_Q: usize = 16;
const TALKER_EOS: i32 = 2150;
const SAMPLE_RATE: f64 = 24_000.0;
const SESSION_MIB_DEFAULT: usize = 1664;
const BWMGR_PATH: &str = "/sys/class/devfreq/bwmgr/cur_freq";
const USAGE: &str = "usage: tts_e2e --codec <dir> [--ckpt <dir> --bins <dir>] [--frames 48] [--repeat 1] [--codec-eager] [--codec-precap <n>] [--seg] [--warmup-ms <n>] [--idle-ms <n>] [--post-idle-ms <n>] [--dump-pcm <path>] [--dump-codes <path>] [--codes <path>]; env: APXINF_TTS_WARM_LOAD_SCAN=1 (closed-loop load scan to bwmgr 4266), APXINF_TTS_WARM_FIRST_FRAME=1 (first-frame decode+cp warm, default off), APXINF_TTS_WARM_ARRIVE=1";

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn number(
    args: &[String],
    name: &str,
    default: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    match arg_value(args, name) {
        Some(value) => Ok(value
            .parse()
            .map_err(|_| format!("{name}: not a number: {value}"))?),
        None => Ok(default),
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|value| value == "1" || value == "true")
        .unwrap_or(false)
}

fn env_number(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
}

fn read_bits(path: &Path) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
    let raw = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(raw
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn read_codes(path: &str) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
    let raw = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    if raw.len() % 4 != 0 {
        return Err(format!("{path}: {} bytes is not whole i32 values", raw.len()).into());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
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
// Pre-capture: fire the talker and predictor captures once, outside timing.
fn warm_first_frame_once(
    model: &Qwen3TtsModel,
    stage: &str,
    step_input: &[bf16],
    last_hidden: &[bf16],
    first_code: i32,
    position: usize,
) {
    let bwmgr_before = bwmgr_hz();
    let decode_start = Instant::now();
    match model.decode_step(step_input, position) {
        Ok(code) => {
            let decode_ms = millis(decode_start);
            let cp_start = Instant::now();
            match model.predictor_step(last_hidden, first_code) {
                Ok(codes) => {
                    let bwmgr_after = bwmgr_hz();
                    eprintln!(
                        "[warm] first_frame stage={stage} fired=yes decode_ms={decode_ms:.2} cp_ms={:.2} position={position} first_code={code} cp_codes={} bwmgr_before={bwmgr_before} bwmgr_after={bwmgr_after}",
                        millis(cp_start),
                        codes.len()
                    );
                }
                Err(error) => eprintln!(
                    "[warm] first_frame stage={stage} fired=partial decode_ms={decode_ms:.2} cp=failed reason={error}"
                ),
            }
        }
        Err(error) => eprintln!("[warm] first_frame stage={stage} fired=no reason=decode:{error}"),
    }
}

// Pre-capture: 一次首帧预捕获的两行输出。`[warm] first_frame` 那一行的字段名与
// 顺序被批脚本 grep，别改；分阶段计时另起一行。
fn print_first_frame_prewarm(stage: &str, prewarm: &FirstFramePrewarm, bwmgr_before: u64) {
    eprintln!(
        "[warm] first_frame stage={stage} fired=yes decode_ms={:.2} cp_ms={:.2} position={} first_code={} cp_codes={} bwmgr_before={bwmgr_before} bwmgr_after={}",
        prewarm.talker_capture_ms,
        prewarm.predictor_capture_ms,
        prewarm.position,
        prewarm.decode_code,
        prewarm.cp_codes,
        bwmgr_hz()
    );
    eprintln!(
        "[warm] first_frame_stages stage={stage} prefill_ms={:.2} prepare_ms={:.2} talker_capture_ms={:.2} predictor_capture_ms={:.2} total_ms={:.2} prefill_code={}",
        prewarm.prefill_ms,
        prewarm.prepare_ms,
        prewarm.talker_capture_ms,
        prewarm.predictor_capture_ms,
        prewarm.total_ms,
        prewarm.prefill_code
    );
}

/// 预热扫窗的闭环参数：下限 2.5 s（DRAM 活动后 0.6–0.9 s 才到 3200，
/// 再 0.8–0.9 s 才到 4266；短于 2.5 s 只能拿到中间档）、上限 5 s、
/// 每 50 ms 读一次内存控制器频率。4266 是占空比约 31% 的 boost 窗
/// （单窗 2.4–2.8 s、周期 8–9 s），所以「扫满时长」没有意义，读到即停。
const WARM_SCAN_MIN_MS: f64 = 2500.0;
const WARM_SCAN_MAX_MS: f64 = 5000.0;
const WARM_SCAN_POLL_MS: f64 = 50.0;
const BWMGR_BOOST_HZ: u64 = 4_266_000_000;

/// 一次闭环预热的统计：遍数/字节、起止频率、首次读到 boost 档的时刻，
/// 以及频率转移序列（`elapsed:before>after;…`）。
struct ScanStats {
    passes: usize,
    bytes: u64,
    elapsed_ms: f64,
    bwmgr_before: u64,
    bwmgr_after: u64,
    first_4266_ms: Option<f64>,
    transitions: String,
    best: u64,
    min_ms: f64,
    max_ms: f64,
}

impl ScanStats {
    fn first_4266(&self) -> String {
        match self.first_4266_ms {
            Some(value) => format!("{value:.2}"),
            None => "none".to_owned(),
        }
    }

    fn seq(&self) -> &str {
        if self.transitions.is_empty() {
            "none"
        } else {
            &self.transitions
        }
    }
}

/// 闭环预热：每遍只读访存后按不超过 50 ms 的粒度读内存控制器频率，读到
/// `BWMGR_BOOST_HZ`（Hz 原值）立即停。`min_ms` 只是统计标签，真正的放弃线是
/// `max_ms`：4266 是占空比约 31%、周期 8–9 s 的 boost 窗，单窗 2.4–2.8 s，
/// 2.5 s 的观察窗约四成概率整窗落空，所以没读到就一直扫到 `max_ms`，
/// 到 `max_ms` 仍没读到才带 `first_4266_ms = None` 返回（调用方记 `partial`）。
fn scan_to_boost(
    warm: &DramWarm,
    min_ms: f64,
    max_ms: f64,
) -> Result<ScanStats, apxinf_core::Error> {
    let start = Instant::now();
    let before = bwmgr_hz();
    let mut stats = ScanStats {
        passes: 0,
        bytes: 0,
        elapsed_ms: 0.0,
        bwmgr_before: before,
        bwmgr_after: before,
        first_4266_ms: None,
        transitions: String::new(),
        best: before,
        min_ms,
        max_ms,
    };
    let mut previous = before;
    let mut last_poll = 0.0f64;
    loop {
        stats.bytes += warm.pass()?;
        stats.passes += 1;
        let elapsed = millis(start);
        stats.elapsed_ms = elapsed;
        if elapsed - last_poll >= WARM_SCAN_POLL_MS || elapsed >= max_ms {
            last_poll = elapsed;
            let hz = bwmgr_hz();
            if hz != previous {
                if !stats.transitions.is_empty() {
                    stats.transitions.push(';');
                }
                stats
                    .transitions
                    .push_str(&format!("{elapsed:.1}:{previous}>{hz}"));
                previous = hz;
            }
            if hz > stats.best {
                stats.best = hz;
            }
            stats.bwmgr_after = hz;
            if hz >= BWMGR_BOOST_HZ {
                stats.first_4266_ms = Some(elapsed);
                return Ok(stats);
            }
            if elapsed >= max_ms {
                return Ok(stats);
            }
        }
    }
}

fn epoch_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// 内存控制器当前频率（Hz）；读不到记 0，不中断测量。
fn bwmgr_hz() -> u64 {
    std::fs::read_to_string(BWMGR_PATH)
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

/// 一段带心跳的真实空闲窗：`idle_ms` 内每 `keepalive_ms` 打一发
/// `keepalive_mib` MiB 的只读访存，只为不让内存控制器掉回空闲地板。
/// 每跳的字节与耗时都打出来，用来算空闲 DRAM 流量与功耗。
fn idle_keepalive(
    model: Option<&Qwen3TtsModel>,
    idle_ms: usize,
    keepalive_ms: usize,
    keepalive_mib: usize,
    window: &str,
) {
    if idle_ms == 0 {
        return;
    }
    let plan = match (keepalive_ms, model) {
        (0, _) => None,
        (_, None) => {
            eprintln!("[warm] keepalive window={window} fired=no reason=no_model");
            None
        }
        (_, Some(loaded)) => match loaded.dram_warm_budget(keepalive_mib * 1024 * 1024) {
            Ok(warm) => Some(warm),
            Err(error) => {
                eprintln!("[warm] keepalive window={window} fired=no reason={error}");
                None
            }
        },
    };
    let per_jump = plan.as_ref().map(|warm| warm.bytes_per_pass()).unwrap_or(0);
    let mut jumps = 0usize;
    let mut bytes = 0u64;
    let mut failures = 0usize;
    let started = Instant::now();
    let idle = Duration::from_millis(idle_ms as u64);
    let interval = Duration::from_millis(keepalive_ms as u64);
    let mut next_jump = interval;
    while started.elapsed() < idle {
        if keepalive_ms > 0 {
            if let Some(warm) = plan.as_ref() {
                if started.elapsed() >= next_jump {
                    let jump_start = Instant::now();
                    match warm.pass() {
                        Ok(read) => {
                            jumps += 1;
                            bytes += read;
                            eprintln!(
                                "[warm-jump] window={window} i={jumps} bytes={read} elapsed_ms={:.2} bwmgr={}",
                                millis(jump_start),
                                bwmgr_hz()
                            );
                        }
                        Err(error) => {
                            failures += 1;
                            eprintln!(
                                "[warm-jump] window={window} i={} failed reason={error}",
                                jumps + 1
                            );
                            break;
                        }
                    }
                    next_jump += interval;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    eprintln!(
        "[warm] keepalive window={window} fired={} interval_ms={keepalive_ms} mib={keepalive_mib} per_jump_bytes={per_jump} jumps={jumps} bytes={bytes} failures={failures} idle_ms={idle_ms} bwmgr={}",
        if jumps > 0 { "yes" } else { "no" },
        bwmgr_hz()
    );
}

fn session_bytes() -> usize {
    let mib = std::env::var("APXINF_C2W_SESSION_MIB")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SESSION_MIB_DEFAULT);
    mib * 1024 * 1024
}

fn codec_graph(
    decoder: &Code2WavDecoder,
    codes: &[i32],
    frames: usize,
) -> Result<(f64, Vec<f32>), Box<dyn std::error::Error>> {
    let capacity = session_bytes();
    let t_build = Instant::now();
    let indices = decoder.upload_indices(codes, frames)?;
    let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
        capacity,
        decoder.ctx().device_id(),
    )?;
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
        "[e2e] codec_graph frames={frames} capacity={:.1} MiB peak={:.1} MiB nodes={} build={:.2}",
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

/// 启动期按固定帧数桶预捕获的 codec 图（`--codec-precap <n>`）。
///
/// 捕获用全零 codes，命中的是**形状**而不是请求数据：图里绑定的是 `indices.ids`
/// 与 `positions` 两个设备缓冲的指针（`decode_indices` 不做 H2D），所以请求到来时
/// 只要就地改写 `ids` 再 replay 即可。持有它的三个对象一个都不能换地址——换地址
/// 图就指向旧缓冲（悬空），这也是不许「为请求新建 `DecodeIndices`」的原因。
struct CodecPrecap {
    // 字段按**声明序**析构 ⇒ `phase`（图）最先销毁、缓冲后释放，与 `codec_graph`
    // 里局部变量按**逆序**析构等价（`PreparedPhase` 文档要求 `graph` 最先析构）。
    phase: PreparedPhase,
    waveform: Tensor,
    indices: DecodeIndices,
    frames: usize,
}

impl CodecPrecap {
    fn capture(
        decoder: &Code2WavDecoder,
        frames: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let capacity = session_bytes();
        let zeros = vec![0i32; frames * N_Q];
        let t_build = Instant::now();
        // H2D 在捕获之外完成：捕获闭包只调 `decode_indices`，图里不会有拷贝节点。
        let indices = decoder.upload_indices(&zeros, frames)?;
        let session = ExecutionSession::with_capacity_pinning_prepared_buffers(
            capacity,
            decoder.ctx().device_id(),
        )?;
        let mut waveform: Option<Tensor> = None;
        let phase = PreparedPhase::prepare_and_capture(decoder.ctx(), session, || {
            waveform = Some(decoder.decode_indices(&indices, frames)?);
            Ok(())
        })
        .map_err(|error| {
            format!(
                "codec precap capture failed frames={frames} capacity={:.1} MiB: {error}",
                capacity as f64 / (1024.0 * 1024.0)
            )
        })?;
        let waveform = waveform.ok_or("codec precap capture ran no forward")?;
        let build_ms = millis(t_build);
        eprintln!(
            "[warm] codec_precap frames={frames} build={build_ms:.2} capacity={:.1} MiB peak={:.1} MiB",
            capacity as f64 / (1024.0 * 1024.0),
            phase.workspace_used() as f64 / (1024.0 * 1024.0)
        );
        Ok(Self {
            indices,
            waveform,
            phase,
            frames,
        })
    }

    /// 把真 codes 就地写进捕获时绑定的 `ids`，再 replay；输出按 `valid_frames` 截断。
    fn replay(
        &mut self,
        decoder: &Code2WavDecoder,
        codes: &[i32],
        valid_frames: usize,
    ) -> Result<(f64, Vec<f32>), Box<dyn std::error::Error>> {
        rewrite_indices(
            decoder.ctx(),
            self.indices.ids(),
            codes,
            valid_frames,
            self.frames,
        )?;
        let t_replay = Instant::now();
        self.phase.replay()?;
        let mut samples = read_f32(decoder.ctx(), &self.waveform)?;
        let elapsed = millis(t_replay);
        samples.truncate(decoder.samples(valid_frames));
        Ok((elapsed, samples))
    }
}

/// 按 `prepare_indices` 的同一布局（量化器主序 `[N_Q, frames]`，i32 小端）改写 `ids`。
///
/// `valid_frames` 之后的行保持 0：因果算子的前缀不受尾部零填充影响（G1 实测门验证，
/// 不拿读码当结论）。`positions` 一个字节不动——它本来就是 `0..frames`。
fn rewrite_indices(
    ctx: &CudaContext,
    ids: &Tensor,
    codes: &[i32],
    valid_frames: usize,
    frames: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut quantizer_major = vec![0i32; frames * N_Q];
    for code in 0..N_Q {
        for frame in 0..valid_frames {
            quantizer_major[code * frames + frame] = codes[frame * N_Q + code];
        }
    }
    let mut bytes = Vec::with_capacity(quantizer_major.len() * 4);
    for value in &quantizer_major {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let buffer = CudaBuffer::from_tensor(ids)?;
    buffer.copy_from_host_on(&bytes, ctx.stream())?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if flag(&args, "--help") || flag(&args, "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let codec_dir = arg_value(&args, "--codec").ok_or(USAGE)?;
    let dump_pcm = arg_value(&args, "--dump-pcm");
    let dump_codes = arg_value(&args, "--dump-codes");
    let codes_path = arg_value(&args, "--codes");
    let codec_eager = flag(&args, "--codec-eager");
    let codec_precap_frames = number(&args, "--codec-precap", 0)?;
    let seg = flag(&args, "--seg");
    let repeat = number(&args, "--repeat", 1)?.max(1);
    let warmup_ms = number(&args, "--warmup-ms", 0)?;
    let idle_ms = number(&args, "--idle-ms", 0)?;
    let post_idle_ms = number(&args, "--post-idle-ms", 0)?;
    let warm_load_scan = env_flag("APXINF_TTS_WARM_LOAD_SCAN");
    let warm_first_frame = env_flag("APXINF_TTS_WARM_FIRST_FRAME");
    let warm_first_frame_at_load = env_number("APXINF_TTS_WARM_FIRST_FRAME") == Some(2);
    let placeholder_at_load = env_number("APXINF_TTS_WARM_FIRST_FRAME") == Some(3);
    let placeholder_rows = env_number("APXINF_TTS_PLACEHOLDER_ROWS").unwrap_or(PREFILL_TOKENS);
    let ready_wait_ms = env_number("APXINF_TTS_READY_WAIT_MS").unwrap_or(0);
    let warm_arrive = env_flag("APXINF_TTS_WARM_ARRIVE");
    let keepalive_ms = env_number("APXINF_TTS_WARM_KEEPALIVE").unwrap_or(0);
    let keepalive_mib = env_number("APXINF_TTS_WARM_KEEPALIVE_MIB")
        .unwrap_or(4)
        .max(1);
    let frames_arg = match arg_value(&args, "--frames") {
        Some(value) => Some(
            value
                .parse::<usize>()
                .map_err(|_| format!("--frames: not a number: {value}"))?,
        ),
        None => None,
    };

    let decoder = Code2WavDecoder::load(Path::new(&codec_dir), 0, true)?;

    let external_codes = match &codes_path {
        Some(path) => Some(read_codes(path)?),
        None => None,
    };
    let frames = match (&external_codes, frames_arg) {
        (Some(_), Some(frames)) => frames,
        (Some(codes), None) => codes.len() / N_Q,
        (None, Some(frames)) => frames,
        (None, None) => 48,
    };
    if frames == 0 {
        return Err("--frames must be positive".into());
    }
    if let Some(codes) = &external_codes {
        if codes.len() != frames * N_Q {
            return Err(format!(
                "--codes holds {} ids, expected {frames} frames x {N_Q}",
                codes.len()
            )
            .into());
        }
    }

    let mut model: Option<Qwen3TtsModel> = None;
    let mut step_bits: Vec<u16> = Vec::new();
    let mut prefill_ms = 0.0f64;
    let mut first_request_start = None;
    let mut prefill_warmup_ms = 0.0f64;
    let mut position_base = PREFILL_TOKENS;
    let mut first_code = 0i32;
    let mut prefill_last_hidden: Vec<bf16> = Vec::new();
    let mut first_4266_stop: Option<Instant> = None;
    // 预捕获句柄要跨出 load 块（请求段在后面同一函数作用域里用它），所以在块外
    // 先声明；真正的 capture 仍在 load 段内、`[warm] ready` 之前执行。默认 None
    // ⇒ 不建张量、不进 capture，与不开本特性时逐字节同。
    let mut codec_precap: Option<CodecPrecap> = None;
    if external_codes.is_none() {
        let checkpoint = arg_value(&args, "--ckpt").ok_or(USAGE)?;
        let bins = arg_value(&args, "--bins").ok_or(USAGE)?;

        step_bits = read_bits(&Path::new(&bins).join("step_embeds.bf16"))?;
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
                    eprintln!("[e2e] WARN synthesized prefill embeds");
                    (0..PREFILL_TOKENS)
                        .flat_map(|index| row(&step_bits, index % step_rows))
                        .collect()
                }
            }
        };

        let loaded = Qwen3TtsModel::load(Path::new(&checkpoint), 0, true)?;

        let embeds =
            Tensor::from_bf16(Shape::new(vec![PREFILL_TOKENS, TXT_HIDDEN]), &prefill_flat)?;
        let embeds_dev = transfers::to_cuda(&embeds, 0)?;

        // W1 ②：到达时预热（`APXINF_TTS_WARM_ARRIVE=1`）。只在能真正与
        // prefill + 文本前端并行时才发射。example 的 prefill 是同步阻塞调用，
        // 且 `CudaContext` 只暴露一条 stream（所有 ops 都落在 ctx.stream()），
        // 发射预热只会串到 prefill 前面把首帧拖长，按约定不发射、原路径照走。
        if warm_arrive {
            eprintln!(
                "[warm] arrive fired=no reason=no_independent_stream overlap_window_ms=0 bwmgr={}",
                bwmgr_hz()
            );
        }

        let mut stages = DecoderStages::new();
        let t_warmup = Instant::now();
        let warmup_code = loaded.prefill(&embeds_dev, Some(&mut stages))?;
        prefill_warmup_ms = millis(t_warmup);
        eprintln!("[e2e] prefill_warmup first_code={warmup_code}");
        // 两臂都在这里无条件传完：只在扫描臂里传会让 `prefill` 系统性偏几 ms。
        loaded.ensure_fully_uploaded()?;

        // codec 图预捕获（`--codec-precap <n>`）：桶大小 n、全零 codes，捕获期无
        // H2D；在这里捕获 ⇒ 位移落在 load 段、`[warm] ready` 之前（G5 口径）。
        // 排在 load scan 之前，意图是让请求起点 EMC 与 B 臂同档（洁净批带门验证）。
        // 默认 0 时这里连一个张量都不建、一行都不打（G7 逐字节一致）。
        // 走 `--codes`（无 load 段）时不捕获，请求段照旧逐请求捕获。
        if codec_precap_frames > 0 {
            codec_precap = Some(CodecPrecap::capture(&decoder, codec_precap_frames)?);
        }
        // W1 ①：加载期纯读预热（`APXINF_TTS_WARM_LOAD_SCAN=1`）。只读权重、
        // 只写自建 scratch，不碰 KV / position / codes；排在 warmup prefill
        // 之后、计时 prefill 之前，不进任何计时窗。扫窗是闭环的：下限 2.5 s、
        // 上限 5 s，每 50 ms 读一次内存控制器频率，读到 4266 立即停（4266 是
        // 占空比约 31% 的 boost 窗，扫满时长没有意义）；到上限仍未读到记
        // `fired=partial reason=no_4266`，照常继续、不判废。`--warmup-ms` 是
        // 同一段扫描的显式开关：带环境开关时按 [2500, 5000] 夹取。
        let scan_max_ms = if warmup_ms > 0 {
            (warmup_ms as f64).clamp(WARM_SCAN_MIN_MS, WARM_SCAN_MAX_MS)
        } else {
            WARM_SCAN_MAX_MS
        };
        let scan_target_ms = if warm_load_scan || warmup_ms > 0 {
            scan_max_ms
        } else {
            0.0
        };
        if scan_target_ms > 0.0 {
            match loaded.dram_warm_all() {
                Ok(warm) => match scan_to_boost(&warm, WARM_SCAN_MIN_MS, scan_max_ms) {
                    Ok(stats) => {
                        let fired = if stats.first_4266_ms.is_some() {
                            "yes"
                        } else {
                            "partial"
                        };
                        let reason = if stats.first_4266_ms.is_some() {
                            ""
                        } else {
                            " reason=no_4266"
                        };
                        eprintln!(
                            "[warm] load_scan fired={fired}{reason} min_ms={:.1} max_ms={:.1} elapsed_ms={:.2} passes={} tensors={} bytes_per_pass={} bytes={} bwmgr_before={} bwmgr_after={} first_4266_ms={} best={} transitions={}",
                            stats.min_ms,
                            stats.max_ms,
                            stats.elapsed_ms,
                            stats.passes,
                            warm.tensors(),
                            warm.bytes_per_pass(),
                            stats.bytes,
                            stats.bwmgr_before,
                            stats.bwmgr_after,
                            stats.first_4266(),
                            stats.best,
                            stats.seq()
                        );
                        if stats.first_4266_ms.is_some() {
                            first_4266_stop = Some(Instant::now());
                        }
                        if warmup_ms > 0 {
                            eprintln!(
                                "[state] warmup_ms={:.2} passes={} tensors={} bytes_per_pass={} bytes={} scan_min_ms={:.1} scan_max_ms={:.1} bwmgr_before={} bwmgr_after={} first_4266_ms={}",
                                stats.elapsed_ms,
                                stats.passes,
                                warm.tensors(),
                                warm.bytes_per_pass(),
                                stats.bytes,
                                stats.min_ms,
                                stats.max_ms,
                                stats.bwmgr_before,
                                stats.bwmgr_after,
                                stats.first_4266()
                            );
                        }
                    }
                    Err(error) => eprintln!("[warm] load_scan fired=no reason={error}"),
                },
                Err(error) => eprintln!("[warm] load_scan fired=no reason={error}"),
            }
        }

        let final_norm = stages
            .final_norm
            .as_ref()
            .ok_or("prefill stages missing final_norm")?;
        let host_norm = transfers::to_cpu(final_norm)?;
        let norm_vals = host_norm.as_bf16()?;
        let tail = (PREFILL_TOKENS - 1) * TXT_HIDDEN;
        prefill_last_hidden = norm_vals[tail..tail + TXT_HIDDEN].to_vec();

        // 请求跟在 4266 之后多久：从扫窗停下到计时 prefill 发出，中间只有
        // 末层 norm 取回。L1 的到达态护栏要这一项（要求 <1 s 且 bwmgr=4266）。
        match first_4266_stop {
            Some(stop) => eprintln!(
                "[warm] request gap_after_4266_ms={:.2} bwmgr={} at_ns={}",
                millis(stop),
                bwmgr_hz(),
                epoch_ns()
            ),
            None => eprintln!(
                "[warm] request gap_after_4266_ms=none bwmgr={} at_ns={}",
                bwmgr_hz(),
                epoch_ns()
            ),
        }
        if warm_first_frame_at_load {
            let bwmgr_before = bwmgr_hz();
            match loaded.prewarm_first_frame(&embeds_dev, &row(&step_bits, 0), Some(&mut stages)) {
                Ok(Some(prewarm)) => print_first_frame_prewarm("prefill", &prewarm, bwmgr_before),
                Ok(None) => {
                    eprintln!("[warm] first_frame stage=prefill fired=no reason=env_off")
                }
                Err(error) => {
                    eprintln!("[warm] first_frame stage=prefill fired=no reason={error}")
                }
            }
            eprintln!(
                "[warm] request_captured since_4266_ms={:.2} bwmgr={} at_ns={}",
                first_4266_stop.map(millis).unwrap_or(-1.0),
                bwmgr_hz(),
                epoch_ns()
            );
        }
        // 启动期占位预捕获（`=3`）：输入全自造、与 `embeds_dev` 无关，所以
        // 与 `=2` 的加载期块同址、互斥。放 warmup 之后，占位那次 prefill 是
        // 纯 `run`（`prefill_prepared` 已被 warmup 置成 114），G1b 要减的那
        // 一项不含一次性权重上传。
        if placeholder_at_load {
            let bwmgr_before = bwmgr_hz();
            match loaded.prewarm_first_frame_placeholder(placeholder_rows) {
                Ok(Some(prewarm)) => {
                    print_first_frame_prewarm("placeholder", &prewarm, bwmgr_before)
                }
                Ok(None) => {
                    eprintln!("[warm] first_frame stage=placeholder fired=no reason=env_off")
                }
                Err(error) => {
                    eprintln!("[warm] first_frame stage=placeholder fired=no reason={error}")
                }
            }
        }
        if ready_wait_ms > 0 {
            let t_real = embeds_dev.shape().dims().first().copied().unwrap_or(0);
            eprintln!(
                "[warm] kv_state placeholder_rows={} t_real={} prefill_prepared_hit={} talker_pos_first_decode={}",
                if placeholder_at_load {
                    placeholder_rows.to_string()
                } else {
                    "none".to_owned()
                },
                t_real,
                if loaded.prefill_prepared_tokens() == Some(t_real) {
                    "yes"
                } else {
                    "no"
                },
                position_base
            );
            eprintln!("[warm] ready at_ns={}", epoch_ns());
            std::thread::sleep(Duration::from_millis(ready_wait_ms as u64));
            eprintln!("[warm] request at_ns={}", epoch_ns());
        }
        let t_prefill = Instant::now();
        first_request_start = Some(t_prefill);
        first_code = loaded.prefill(&embeds_dev, None)?;
        prefill_ms = millis(t_prefill);
        eprintln!("[e2e] prefill first_code={first_code}");
        model = Some(loaded);
    }

    // W1 ③：把每进程首帧的一次性代价（decode 图捕获 + predictor 图捕获，
    // R1b 的 240 + 125 ms）在 rep0 计时之前兑现。输入与 position 钉死成 rep0
    // 第一帧，所以这次 decode/cp 只是把同一行 talker KV、同一份 predictor KV
    // 幂等重写一遍：decode graph 的 position 是 device 值（decode_graph.rs 顶部
    // 注释），capture 的 prepare 又真实执行同一步，rep0 走 replay 与不预热时
    // 逐位相同。默认关；任何一步失败降级为不启用，主路径照走。
    if warm_first_frame && !placeholder_at_load {
        if let Some(loaded) = model.as_ref() {
            warm_first_frame_once(
                loaded,
                "after_prefill",
                &row(&step_bits, 0),
                &prefill_last_hidden,
                first_code,
                position_base,
            );
        }
    }

    if warm_first_frame {
        if let Some(stop) = first_4266_stop {
            eprintln!(
                "[warm] request gap_after_4266_incl_first_frame_ms={:.2} bwmgr={}",
                millis(stop),
                bwmgr_hz()
            );
        }
    }

    // W2：请求前空闲窗 + 心跳（`--idle-ms` 与 `APXINF_TTS_WARM_KEEPALIVE`）。
    // L3 的动作序列是「加载 → 预热 → 空闲（带心跳）→ 请求」，所以这段必须在
    // rep 循环之前；跑后空闲另用 `--post-idle-ms`。默认 0 整段跳过。
    idle_keepalive(
        model.as_ref(),
        idle_ms,
        keepalive_ms,
        keepalive_mib,
        "pre_request",
    );

    let mut decode_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut probe_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut cp_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut codec_times: Vec<f64> = Vec::with_capacity(repeat);
    let mut mismatches = 0usize;
    let mut audio_seconds = decoder.samples(frames) as f64 / SAMPLE_RATE;
    let mut last_samples: Vec<f32> = Vec::new();
    let mut last_codes: Vec<i32> = Vec::new();
    let mut seg_decode_all: Vec<f64> = Vec::new();
    let mut seg_cp_prefix_all: Vec<f64> = Vec::new();
    let mut seg_cp_single_all: Vec<f64> = Vec::new();

    for rep in 0..repeat {
        let step_start = Instant::now();
        let decode_ms;
        let decode_probe_ms;
        let cp_ms;
        let mut all_codes: Vec<i32>;
        let mut valid_frames = frames;
        let mut rep_decode: Vec<f64> = Vec::new();
        let mut rep_cp_prefix: f64 = 0.0;
        let mut rep_cp_single: Vec<f64> = Vec::new();
        match (&model, &external_codes) {
            (Some(model), _) => {
                let step_rows = step_bits.len() / TXT_HIDDEN;
                let mut talker_codes: Vec<i32> = Vec::with_capacity(frames);
                let t_decode = Instant::now();
                for frame in 0..frames {
                    let input = row(&step_bits, frame % step_rows);
                    talker_codes.push(model.decode_step(&input, position_base + frame)?);
                    if seg {
                        rep_decode.push(t_decode.elapsed().as_secs_f64() * 1e3);
                    }
                }
                decode_ms = millis(t_decode);
                if seg {
                    let mut prev = 0.0f64;
                    for value in rep_decode.iter_mut() {
                        let mark = *value;
                        *value = mark - prev;
                        prev = mark;
                    }
                }

                let mut hiddens: Vec<Vec<bf16>> = Vec::with_capacity(frames);
                let t_probe = Instant::now();
                for frame in 0..frames {
                    let input = row(&step_bits, frame % step_rows);
                    let (code, hidden, _logits) =
                        model.decode_step_probe(&input, position_base + frame)?;
                    if code != talker_codes[frame] {
                        mismatches += 1;
                        eprintln!(
                            "[e2e] codes mismatch rep={rep} frame={frame} decode={} probe={code}",
                            talker_codes[frame]
                        );
                    }
                    hiddens.push(hidden);
                }
                decode_probe_ms = millis(t_probe);

                let t_cp = Instant::now();
                all_codes = Vec::with_capacity(frames * N_Q);
                let predicted0 = model.predictor_step(&prefill_last_hidden, first_code)?;
                if seg {
                    rep_cp_prefix = t_cp.elapsed().as_secs_f64() * 1e3;
                }
                all_codes.push(first_code);
                all_codes.extend_from_slice(&predicted0);
                let mut cp_mark = if seg {
                    t_cp.elapsed()
                } else {
                    std::time::Duration::ZERO
                };
                for frame in 0..frames - 1 {
                    let predicted = model.predictor_step(&hiddens[frame], talker_codes[frame])?;
                    if seg {
                        let elapsed = t_cp.elapsed();
                        rep_cp_single.push(elapsed.saturating_sub(cp_mark).as_secs_f64() * 1e3);
                        cp_mark = elapsed;
                    }
                    all_codes.push(talker_codes[frame]);
                    all_codes.extend_from_slice(&predicted);
                }
                cp_ms = millis(t_cp);

                if let Some(stop) = all_codes
                    .chunks_exact(N_Q)
                    .position(|frame| frame[0] == TALKER_EOS)
                {
                    eprintln!(
                        "[e2e] eos rep={rep} frame={stop} code={} frames {frames} -> {stop}",
                        all_codes[stop * N_Q]
                    );
                    all_codes.truncate(stop * N_Q);
                    valid_frames = stop;
                }
            }
            (None, Some(codes)) => {
                decode_ms = 0.0;
                decode_probe_ms = 0.0;
                cp_ms = 0.0;
                all_codes = codes.clone();
            }
            (None, None) => return Err("--codes or --ckpt/--bins is required".into()),
        }

        let (codec_ms, samples) = if codec_eager {
            let t_codec = Instant::now();
            let samples = decoder.chunked_decode(&all_codes, valid_frames)?;
            (millis(t_codec), samples)
        } else if let Some(precap) = codec_precap.as_mut() {
            if valid_frames == 0 || valid_frames > precap.frames {
                // 桶装不下：回退到逐请求捕获（正确性优先）。这跑不参与收益统计，
                // 批脚本靠这一行剔除。
                eprintln!(
                    "[warm] codec_precap_fallback frames={valid_frames} n={}",
                    precap.frames
                );
                codec_graph(&decoder, &all_codes, valid_frames)?
            } else {
                precap.replay(&decoder, &all_codes, valid_frames)?
            }
        } else {
            codec_graph(&decoder, &all_codes, valid_frames)?
        };

        audio_seconds = samples.len() as f64 / SAMPLE_RATE;
        let (wall_kind, start) = match (rep, first_request_start, idle_ms) {
            (0, Some(start), 0) => ("prefill_to_pcm", start),
            (0, Some(_), _) => ("decode_to_pcm_after_idle", step_start),
            (0, None, _) => ("codec_only", step_start),
            (_, Some(_), _) => ("continuation", step_start),
            (_, None, _) => ("codec_only", step_start),
        };
        let wall_ms = millis(start);
        let wall_rtf = if audio_seconds > 0.0 {
            wall_ms / 1e3 / audio_seconds
        } else {
            f64::NAN
        };
        eprintln!("[e2e-wall] i={rep} kind={wall_kind} wall_ms={wall_ms:.2} rtf={wall_rtf:.4} valid_frames={valid_frames}");
        eprintln!(
            "[e2e-rep] i={rep} decode={decode_ms:.2} decode_probe={decode_probe_ms:.2} cp={cp_ms:.2} codec={codec_ms:.2} samples={}",
            samples.len()
        );
        // 全链末点：与 `total`（四段和，含 codec）同口径。两臂都打，否则
        // G1b 配不了对。默认不设 env 时不打（G7 逐字节一致）。
        if rep == 0 && ready_wait_ms > 0 {
            eprintln!("[warm] first_frame_done at_ns={}", epoch_ns());
        }
        if seg {
            let mut decode_all = rep_decode.clone();
            let mut decode_single = if rep_decode.len() > 1 {
                rep_decode[1..].to_vec()
            } else {
                Vec::new()
            };
            let mut cp_all = Vec::with_capacity(1 + rep_cp_single.len());
            cp_all.push(rep_cp_prefix);
            cp_all.extend_from_slice(&rep_cp_single);
            let mut cp_single = rep_cp_single.clone();
            eprintln!(
                "[e2e-seg] rep={rep} n_decode={} n_cp={} decode_p50={:.3} decode_p95={:.3} decode_first={:.3} decode_p50_single={:.3} cp_p50={:.3} cp_p95={:.3} cp_prefix={:.3} cp_p50_single={:.3} cp_p95_single={:.3}",
                decode_all.len(),
                cp_all.len(),
                quantile(&mut decode_all, 0.5),
                quantile(&mut decode_all, 0.95),
                rep_decode.first().copied().unwrap_or(0.0),
                quantile(&mut decode_single, 0.5),
                quantile(&mut cp_all, 0.5),
                quantile(&mut cp_all, 0.95),
                rep_cp_prefix,
                quantile(&mut cp_single, 0.5),
                quantile(&mut cp_single, 0.95),
            );
            seg_decode_all.extend_from_slice(&rep_decode);
            seg_cp_prefix_all.push(rep_cp_prefix);
            seg_cp_single_all.extend_from_slice(&rep_cp_single);
        }
        decode_times.push(decode_ms);
        probe_times.push(decode_probe_ms);
        cp_times.push(cp_ms);
        codec_times.push(codec_ms);
        position_base += frames;
        last_samples = samples;
        last_codes = all_codes;
    }

    // W2：跑后空闲保温（`--post-idle-ms` 与 `APXINF_TTS_WARM_KEEPALIVE=<ms>`，
    // 默认都关）。请求前那段空闲挪到了 rep 循环之前（L3 的动作序列是「加载 →
    // 预热 → 空闲（带心跳）→ 请求」），这里是跑完之后可选的同样一段，不进
    // 任何计时窗。
    idle_keepalive(
        model.as_ref(),
        post_idle_ms,
        keepalive_ms,
        keepalive_mib,
        "post_request",
    );

    if let Some(path) = &dump_pcm {
        let mut bytes: Vec<u8> = Vec::with_capacity(last_samples.len() * 4);
        for value in &last_samples {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, &bytes).map_err(|error| format!("{path}: {error}"))?;
        eprintln!("[e2e] wrote {} samples -> {path}", last_samples.len());
    }

    if let Some(path) = &dump_codes {
        let mut bytes: Vec<u8> = Vec::with_capacity(last_codes.len() * 4);
        for value in &last_codes {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, &bytes).map_err(|error| format!("{path}: {error}"))?;
        eprintln!(
            "[e2e] wrote {} code ids ({} frames x {N_Q}) -> {path}",
            last_codes.len(),
            last_codes.len() / N_Q
        );
    }

    if seg {
        let mut decode_all = seg_decode_all.clone();
        let mut decode_single = if seg_decode_all.len() > 1 {
            seg_decode_all[1..].to_vec()
        } else {
            Vec::new()
        };
        let mut cp_all_sorted = seg_cp_prefix_all.clone();
        cp_all_sorted.extend_from_slice(&seg_cp_single_all);
        let mut cp_prefix = seg_cp_prefix_all.clone();
        let mut cp_single = seg_cp_single_all.clone();
        eprintln!(
            "[e2e-seg-all] reps={repeat} n_decode={} decode_p50={:.3} decode_p95={:.3} decode_p50_single={:.3} n_cp={} cp_p50={:.3} cp_p95={:.3} cp_prefix_p50={:.3} cp_p50_single={:.3} cp_p95_single={:.3}",
            decode_all.len(),
            quantile(&mut decode_all, 0.5),
            quantile(&mut decode_all, 0.95),
            quantile(&mut decode_single, 0.5),
            cp_all_sorted.len(),
            quantile(&mut cp_all_sorted, 0.5),
            quantile(&mut cp_all_sorted, 0.95),
            quantile(&mut cp_prefix, 0.5),
            quantile(&mut cp_single, 0.5),
            quantile(&mut cp_single, 0.95),
        );
    }
    let decode_ms = median(&mut decode_times);
    let decode_probe_ms = median(&mut probe_times);
    let cp_ms = median(&mut cp_times);
    let codec_ms = median(&mut codec_times);
    let stage_sum_ms = prefill_ms + decode_ms + cp_ms + codec_ms;
    let stage_rtf = stage_sum_ms / 1e3 / audio_seconds;
    let codes_match = match (&model, mismatches) {
        (None, _) => "n/a",
        (Some(_), 0) => "yes",
        (Some(_), _) => "no",
    };
    let codec_mode = if codec_eager { "eager" } else { "graph" };
    println!(
        "[e2e] prefill_warmup={prefill_warmup_ms:.2} prefill={prefill_ms:.2} decode={decode_ms:.2} decode_probe={decode_probe_ms:.2} cp={cp_ms:.2} codec={codec_ms:.2} stage_sum={stage_sum_ms:.2} audio={audio_seconds:.3} stage_rtf={stage_rtf:.4} frames={frames}"
    );
    println!("[e2e] codes_match={codes_match}");
    let external_note = if external_codes.is_some() {
        " codes=external"
    } else {
        ""
    };
    println!(
        "[e2e] note: text-frontend(tok/speaker/ICL) NOT included codec={codec_mode}{external_note}"
    );

    let talker_upload = model
        .as_ref()
        .map(|model| model.weight_stats().upload_us as f64 / 1e6)
        .unwrap_or(0.0);
    let codec_upload = decoder.weights().upload_elapsed().as_secs_f64();
    println!("[e2e] upload talker={talker_upload:.2} codec={codec_upload:.2}");
    Ok(())
}
