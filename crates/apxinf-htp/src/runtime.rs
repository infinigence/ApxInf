//! FastRPC session, shared mappings and synchronization.
use crate::{
    plan::{
        compact_convert_chunk, compact_span_bytes, compact_tile_bytes, compact_total_bytes,
        compute_w8a8_meta_pair, encode_cache_header, f16_value, fnv1a_update, graph_layout_hash,
        q4_min, q4_scale, tile_bytes, tile_convert_chunk, tile_span_bytes, validate_cache_header,
        w8a8_meta_bytes, ABI, ARGMAX_LOGITS, CACHE_HEADER_BYTES, CACHE_MAX_SHARDS,
        FUSE_GATE_UP_ENABLE_SHIFT, FUSE_UP_ENABLE_SHIFT, GQA_DISABLE_SHIFT, HMX_DISABLE_SHIFT,
        KV_BIND_BATCH, KV_SHARD_BASE, MAX_HVX_WORKERS, MAX_SHARD, NO_LOGITS, PROF_READ, PROF_SHIFT,
        SET_KV_CAP, SET_POS, SHARD_DETACH_BATCH, W8A8_DISABLE_SHIFT, WINDOW_SHIFT, WORKER_SHIFT,
    },
    Graph, WeightKind, WeightSpan, MAX_BATCH, WIDE_BATCH,
};
use apxinf_core::{DType, Error, Result, Tensor};
use std::{
    ffi::{c_char, c_void, CString},
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    marker::PhantomData,
    path::{Path, PathBuf},
    ptr::NonNull,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

extern "C" {
    fn apx_open(module: *const c_char, out: *mut u64) -> i32;
    fn apx_close(h: u64) -> i32;
    fn apx_alloc(n: i32) -> *mut c_void;
    fn apx_alloc_uncached(n: i32) -> *mut c_void;
    fn apx_pin_prime_cores();
    fn apx_free(p: *mut c_void);
    fn apx_fd(p: *mut c_void) -> i32;
    fn apx_sync(fd: i32, end: i32) -> i32;
    fn apx_sync_read(fd: i32, end: i32) -> i32;
    fn apx_map(fd: i32, p: *mut c_void, n: i32) -> i32;
    fn apx_unmap(fd: i32, p: *mut c_void, n: i32) -> i32;
    fn apx_prepare(h: u64, p: *const u8, n: i32) -> i32;
    fn apx_attach(h: u64, idx: i32, fd: i32, n: i32) -> i32;
    fn apx_bind(h: u64, w: i32, idx: i32, byte: i32) -> i32;
    fn apx_reset(h: u64) -> i32;
    fn apx_run(h: u64, p: *const u8, n: i32, out: *mut u8, nr: i32) -> i32;
}
fn status(name: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Other(format!("{name}: 0x{:08x}", rc as u32)))
    }
}
fn stored_bytes(span: &WeightSpan) -> Result<usize> {
    if span.compact {
        compact_total_bytes(span.kind, span.cols, span.rows)
            .ok_or(Error::Contract("HTP compact weight size"))
    } else if span.tile {
        tile_span_bytes(span.kind, span.cols, span.rows)
            .ok_or(Error::Contract("HTP tile weight size"))
    } else if span.q4k_hdr {
        let nb = (span.cols / 256) as usize;
        let hdr_row = (nb * 152 + 127) & !127;
        hdr_row
            .checked_mul(span.rows as usize)
            .ok_or(Error::Contract("HTP weight size overflow"))
    } else {
        Ok(span.bytes as usize)
    }
}
fn decode_bytes(span: &WeightSpan) -> Result<usize> {
    if span.compact {
        compact_span_bytes(span.kind, span.cols, span.rows)
            .ok_or(Error::Contract("HTP compact decode size"))
    } else {
        stored_bytes(span)
    }
}
fn gguf_sample_hash(file: &mut File, len: u64) -> Result<u64> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let take = (len as usize).min(65536);
    let mut buf = vec![0u8; take];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut buf)?;
    h = fnv1a_update(h, &buf);
    if len > 131_072 {
        file.seek(SeekFrom::Start(len / 2 - 32_768))?;
        file.read_exact(&mut buf)?;
        h = fnv1a_update(h, &buf);
    }
    if len > 65536 {
        file.seek(SeekFrom::Start(len - 65536))?;
        file.read_exact(&mut buf)?;
        h = fnv1a_update(h, &buf);
    }
    Ok(h)
}

fn open_valid_cache(
    path: &Path,
    gguf_size: u64,
    gguf_hash: u64,
    layout_hash: u64,
    expected_shards: &[u32],
) -> Option<File> {
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; CACHE_HEADER_BYTES];
    f.read_exact(&mut hdr).ok()?;
    let actual_len = f.metadata().ok()?.len();
    if !validate_cache_header(
        &hdr,
        actual_len,
        gguf_size,
        gguf_hash,
        layout_hash,
        expected_shards,
    ) {
        return None;
    }
    Some(f)
}
struct Shared {
    p: NonNull<c_void>,
    len: i32,
    fd: i32,
    mapped: bool,
}
impl Shared {
    fn new(n: usize) -> Result<Self> {
        Self::new_inner(n, false)
    }
    fn new_uncached(n: usize) -> Result<Self> {
        Self::new_inner(n, true)
    }
    fn new_inner(n: usize, uncached: bool) -> Result<Self> {
        if n == 0 {
            return Err(Error::Contract("zero-byte HTP allocation"));
        }
        let len = i32::try_from(n).map_err(|_| Error::Contract("HTP allocation exceeds ABI"))?;
        let raw = unsafe {
            if uncached {
                apx_alloc_uncached(len)
            } else {
                apx_alloc(len)
            }
        };
        let p = NonNull::new(raw)
            .ok_or_else(|| Error::Other(format!("rpcmem allocation failed ({len} bytes)")))?;
        let s = Self {
            p,
            len,
            fd: unsafe { apx_fd(p.as_ptr()) },
            mapped: false,
        };
        if s.fd < 0 {
            return Err(Error::Contract("rpcmem_to_fd failed"));
        }
        Ok(s)
    }
    /// SAFETY: caller must ensure no DSP kernel is concurrently writing this
    /// shard and must bracket CPU reads with `apx_sync_read(fd, 0/1)`.
    unsafe fn as_slice(&self) -> &[u8] {
        std::slice::from_raw_parts(self.p.as_ptr().cast(), self.len as usize)
    }
    /// SAFETY: caller must ensure exclusive host access and bracket writes
    /// with `apx_sync(fd, 0/1)`.
    unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.p.as_ptr().cast(), self.len as usize)
    }
    fn init(&mut self, write: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        status("DMA-BUF START", unsafe { apx_sync(self.fd, 0) })?;
        // SAFETY: owned fresh mapping; no DSP user exists until attach.
        let result = write(unsafe {
            std::slice::from_raw_parts_mut(self.p.as_ptr().cast(), self.len as usize)
        });
        let sync = status("DMA-BUF END", unsafe { apx_sync(self.fd, 1) });
        result.and(sync)
    }
    fn map(&mut self) -> Result<()> {
        if self.mapped {
            return Ok(());
        }
        status("fastrpc_mmap", unsafe {
            apx_map(self.fd, self.p.as_ptr(), self.len)
        })?;
        self.mapped = true;
        Ok(())
    }
    fn unmap(&mut self) -> Result<()> {
        if !self.mapped {
            return Ok(());
        }
        status("fastrpc_munmap", unsafe {
            apx_unmap(self.fd, self.p.as_ptr(), self.len)
        })?;
        self.mapped = false;
        Ok(())
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        unsafe {
            if self.mapped && apx_unmap(self.fd, self.p.as_ptr(), self.len) != 0 {
                eprintln!("FastRPC unmap failed; retaining allocation until process teardown");
                return;
            }
            apx_free(self.p.as_ptr());
        }
    }
}

struct SwapShardRef {
    wi: usize,
    si: usize,
    fd: i32,
    ptr: usize,
    len: i32,
}
enum SwapCmd {
    Work {
        unmap: Vec<SwapShardRef>,
        map: Vec<SwapShardRef>,
    },
    Stop,
}
struct SwapDone {
    unmapped: Vec<(usize, usize)>,
    mapped: Vec<(usize, usize)>,
    err: Option<String>,
}
struct AsyncSwapper {
    tx: mpsc::Sender<SwapCmd>,
    rx: mpsc::Receiver<SwapDone>,
    join: Option<JoinHandle<()>>,
    in_flight: bool,
}
impl AsyncSwapper {
    fn spawn() -> Result<Self> {
        let (tx, cmd_rx) = mpsc::channel::<SwapCmd>();
        let (done_tx, rx) = mpsc::channel::<SwapDone>();
        let join = thread::Builder::new()
            .name("htp-kv-swap".into())
            .spawn(move || {
                unsafe { apx_pin_prime_cores() };
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        SwapCmd::Stop => break,
                        SwapCmd::Work { unmap, map } => {
                            let mut err = None;
                            let mut unmapped = Vec::with_capacity(unmap.len());
                            let mut mapped = Vec::with_capacity(map.len());
                            for s in unmap {
                                // SAFETY: `Runtime` keeps every `Shared` alive and never drops
                                // or frees a shard while `AsyncSwapper::in_flight` is true;
                                // `wait()` or `stop()` always joins before teardown/clear.
                                let rc = unsafe { apx_unmap(s.fd, s.ptr as *mut c_void, s.len) };
                                if rc != 0 {
                                    err =
                                        Some(format!("async fastrpc_munmap: 0x{:08x}", rc as u32));
                                    break;
                                }
                                unmapped.push((s.wi, s.si));
                            }
                            if err.is_none() {
                                for s in map {
                                    // SAFETY: same lifetime invariant as `unmap` above.
                                    let rc = unsafe { apx_map(s.fd, s.ptr as *mut c_void, s.len) };
                                    if rc != 0 {
                                        err = Some(format!(
                                            "async fastrpc_mmap [{} bytes]: 0x{:08x}",
                                            s.len, rc as u32
                                        ));
                                        break;
                                    }
                                    mapped.push((s.wi, s.si));
                                }
                            }
                            if done_tx
                                .send(SwapDone {
                                    unmapped,
                                    mapped,
                                    err,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|e| Error::Other(format!("spawn htp-kv-swap failed: {e}")))?;
        Ok(Self {
            tx,
            rx,
            join: Some(join),
            in_flight: false,
        })
    }
    fn submit(&mut self, unmap: Vec<SwapShardRef>, map: Vec<SwapShardRef>) -> Result<()> {
        if self.in_flight {
            return Err(Error::Contract("overlapping async KV swap"));
        }
        self.tx
            .send(SwapCmd::Work { unmap, map })
            .map_err(|_| Error::Other("htp-kv-swap thread exited".into()))?;
        self.in_flight = true;
        Ok(())
    }
    fn wait(&mut self, windows: &mut [KvWindow]) -> Result<()> {
        if !self.in_flight {
            return Ok(());
        }
        let done = self
            .rx
            .recv()
            .map_err(|_| Error::Other("htp-kv-swap thread failed".into()))?;
        self.in_flight = false;
        for (wi, si) in done.unmapped {
            windows[wi].shards[si].1.mapped = false;
        }
        for (wi, si) in done.mapped {
            windows[wi].shards[si].1.mapped = true;
        }
        if let Some(e) = done.err {
            return Err(Error::Other(e));
        }
        Ok(())
    }
    fn stop(&mut self) {
        let _ = self.tx.send(SwapCmd::Stop);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
impl Drop for AsyncSwapper {
    fn drop(&mut self) {
        self.stop();
    }
}

struct KvWindow {
    layer_begin: u32,
    layer_end: u32,
    op_begin: u32,
    op_end: u32,
    pinned: bool,
    shards: Vec<(usize, Shared)>,
    bindings: Vec<(u32, usize, u32, usize, u32)>,
}

// The DSP skeleton owns a single graph. Prevent concurrent opens even when
// independent callers construct their thread-affine runtimes on different threads.
static LIVE: AtomicBool = AtomicBool::new(false);

pub struct Runtime {
    h: u64,
    device: Vec<Shared>,
    kv_pinned_shards: Vec<(usize, Shared)>,
    kv_pinned_bindings: Vec<(u32, usize, u32, usize, u32)>,
    kv_windows: Vec<KvWindow>,
    kv_layer_start: Vec<u32>,
    kv_caches: u32,
    kv_width: u32,
    kv_output_suffix: u32,
    kv_uncached: bool,
    kv_alloc_cap: u32,
    swap_seq: Vec<usize>,
    active_kv_window: Option<usize>,
    swapper: Option<AsyncSwapper>,
    async_swap: bool,
    pos: u32,
    capacity: u32,
    vocab: u32,
    poisoned: bool,
    response: Vec<u8>,
    hvx_workers: u32,
    hmx_enabled: bool,
    hmx_gqa_enabled: bool,
    fuse_up_enabled: bool,
    fuse_gate_up_enabled: bool,
    w8a8_enabled: bool,
    trace: bool,
    prof: bool,
    _thread: PhantomData<Rc<()>>,
}
#[derive(Debug)]
pub struct Timing {
    pub dsp_us: u64,
    pub rpc_ms: f64,
    /// DSP threads admitted for this request, including the calling thread.
    pub hvx_workers: u32,
}
impl Runtime {
    fn open(module: &str, capacity: u32, vocab: u32) -> Result<Self> {
        if !module.ends_with("_skel.so")
            || !module
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err(Error::Contract("invalid DSP skeleton basename"));
        }
        let c = CString::new(module).map_err(|_| Error::Contract("invalid HTP module"))?;
        let hvx_workers = match std::env::var_os("APXINF_HTP_HVX_WORKERS") {
            None => MAX_HVX_WORKERS,
            Some(value) => value
                .to_str()
                .and_then(|n| n.parse::<u32>().ok())
                .filter(|n| (1..=MAX_HVX_WORKERS).contains(n))
                .ok_or(Error::Contract("APXINF_HTP_HVX_WORKERS must be 1–6"))?,
        };
        let hmx_enabled = match std::env::var_os("APXINF_HTP_HMX") {
            None => true,
            Some(value) => match value.to_str() {
                Some("0") => false,
                Some("1") => true,
                _ => return Err(Error::Contract("APXINF_HTP_HMX must be 0 or 1")),
            },
        };
        let hmx_gqa_enabled = match std::env::var_os("APXINF_HTP_HMX_GQA") {
            None => true,
            Some(value) => match value.to_str() {
                Some("0") => false,
                Some("1") => true,
                _ => return Err(Error::Contract("APXINF_HTP_HMX_GQA must be 0 or 1")),
            },
        };
        let fuse_up_enabled = match std::env::var_os("APXINF_HTP_FUSE_UP") {
            None => false,
            Some(value) => match value.to_str() {
                Some("0") => false,
                Some("1") => true,
                _ => return Err(Error::Contract("APXINF_HTP_FUSE_UP must be 0 or 1")),
            },
        };
        let fuse_gate_up_enabled = match std::env::var_os("APXINF_HTP_FUSE_GATE_UP").as_deref() {
            None => true,
            Some(value) if value == "0" => false,
            Some(value) if value == "1" => true,
            Some(_) => return Err(Error::Contract("APXINF_HTP_FUSE_GATE_UP must be 0 or 1")),
        };
        let w8a8_enabled = match std::env::var_os("APXINF_HTP_W8A8").as_deref() {
            None => true,
            Some(value) if value == "0" => false,
            Some(value) if value == "1" => true,
            Some(_) => return Err(Error::Contract("APXINF_HTP_W8A8 must be 0 or 1")),
        };
        let trace = std::env::var_os("APXINF_HTP_TRACE").as_deref() == Some("1".as_ref());
        let prof = std::env::var_os("APXINF_HTP_PROF").as_deref() == Some("1".as_ref());
        let async_swap = std::env::var_os("APXINF_HTP_ASYNC_SWAP").as_deref() != Some("0".as_ref());
        let mut h = 0;
        if LIVE.swap(true, Ordering::AcqRel) {
            return Err(Error::Contract("one HTP graph may be loaded per process"));
        }
        if let Err(e) = status("FastRPC open", unsafe { apx_open(c.as_ptr(), &mut h) }) {
            LIVE.store(false, Ordering::Release);
            return Err(e);
        }
        Ok(Self {
            h,
            device: Vec::new(),
            kv_pinned_shards: Vec::new(),
            kv_pinned_bindings: Vec::new(),
            kv_windows: Vec::new(),
            kv_layer_start: Vec::new(),
            kv_caches: 0,
            kv_width: 0,
            kv_output_suffix: 0,
            kv_uncached: false,
            kv_alloc_cap: capacity,
            swap_seq: Vec::new(),
            active_kv_window: None,
            swapper: None,
            async_swap,
            pos: 0,
            capacity,
            vocab,
            poisoned: false,
            response: Vec::new(),
            hvx_workers,
            hmx_enabled,
            hmx_gqa_enabled,
            fuse_up_enabled,
            fuse_gate_up_enabled,
            w8a8_enabled,
            trace,
            prof,
            _thread: PhantomData,
        })
    }
    fn attach(&mut self, mut b: Shared) -> Result<usize> {
        let idx = self.device.len();
        if idx >= KV_SHARD_BASE {
            return Err(Error::Contract("too many checkpoint shards"));
        }
        b.map()
            .map_err(|e| Error::Other(format!("shard {idx} [{} bytes] {e}", b.len)))?;
        // Keep it alive even if the RPC is interrupted before acknowledging attach.
        self.device.push(b);
        let b = &self.device[idx];
        status(&format!("shard {idx} attach"), unsafe {
            apx_attach(self.h, idx as i32, b.fd, b.len)
        })?;
        Ok(idx)
    }
    fn probe_byte(&mut self, idx: usize, offset: usize) -> Result<u8> {
        let req = words(&[ABI, 2, idx as u32, offset as u32]);
        let mut out = [0; 36];
        status("DSP mapping probe", unsafe {
            apx_run(self.h, req.as_ptr(), req.len() as i32, out.as_mut_ptr(), 36)
        })?;
        timing(&out, 2, 0)?;
        Ok(out[32])
    }
    /// Load a graph onto the cDSP. Weight spans are streamed directly into
    /// shared mappings; no ordinary host tensor backing is created.
    pub fn load(file: File, graph: &Graph, module: &str) -> Result<Self> {
        Self::load_with_cache(file, graph, module, None)
    }
    /// Load a graph with an optional `.apxhtp` repack disk cache.
    pub fn load_with_cache(
        mut file: File,
        graph: &Graph,
        module: &str,
        cache_path: Option<&Path>,
    ) -> Result<Self> {
        let t_load = Instant::now();
        let file_len = file.metadata()?.len();
        let blob = graph.encode(file_len)?;
        let mut r = Self::open(module, graph.capacity, graph.vocab)?;
        let blob_len =
            i32::try_from(blob.len()).map_err(|_| Error::Contract("HTP graph blob exceeds ABI"))?;
        status("DSP prepare", unsafe {
            apx_prepare(r.h, blob.as_ptr(), blob_len)
        })?;
        let mut batches: Vec<(Vec<(usize, WeightSpan, usize)>, usize)> = Vec::new();
        let mut batch = Vec::new();
        let mut bytes = 0usize;
        let mut total_resident = 0u64;
        let mut total_decode = 0u64;
        let mut gather_weights = vec![false; graph.weights.len()];
        for op in &graph.ops {
            if let crate::Op::Gather(_, w) = *op {
                if let Some(slot) = gather_weights.get_mut(w as usize) {
                    *slot = true;
                }
            }
        }
        for (i, &span) in graph.weights.iter().enumerate() {
            let offset = align(bytes, 128);
            let span_len = stored_bytes(&span)?;
            total_resident += span_len as u64;
            let dec = decode_bytes(&span)? as u64;
            if gather_weights[i] && span.rows > 0 {
                // Decode reads a single embedding row per token, not the whole table.
                total_decode += dec / span.rows as u64;
            } else {
                total_decode += dec;
            }
            if !batch.is_empty() && offset + span_len > 64 * 1024 * 1024 {
                batches.push((std::mem::take(&mut batch), align(bytes, 16384)));
                bytes = 0;
            }
            let offset = align(bytes, 128);
            bytes = offset + span_len;
            batch.push((i, span, offset));
        }
        if !batch.is_empty() {
            batches.push((batch, align(bytes, 16384)));
        }
        let shard_sizes: Vec<u32> = batches.iter().map(|(_, n)| *n as u32).collect();
        let has_compact = graph.weights.iter().any(|w| w.compact);
        let cache_file = if has_compact { cache_path } else { None };
        let layout_hash = graph_layout_hash(graph);
        let gguf_hash = if cache_file.is_some() {
            Some(gguf_sample_hash(&mut file, file_len)?)
        } else {
            None
        };
        let mut warm = match (cache_file, gguf_hash) {
            (Some(p), Some(h)) if shard_sizes.len() <= CACHE_MAX_SHARDS => {
                open_valid_cache(p, file_len, h, layout_hash, &shard_sizes)
            }
            _ => None,
        };
        let cache_state = if warm.is_some() {
            "hit"
        } else if cache_file.is_some() {
            "miss"
        } else {
            "off"
        };
        if let Some(ref mut cf) = warm {
            for (batch, n) in &batches {
                r.upload_from_cache(cf, batch, *n)?;
            }
        } else {
            let mut tmp_writer = match (cache_file, gguf_hash) {
                (Some(p), Some(h)) if shard_sizes.len() <= CACHE_MAX_SHARDS => {
                    let tmp = PathBuf::from(format!("{}.tmp.{}", p.display(), std::process::id()));
                    match File::create(&tmp) {
                        Ok(mut f) => {
                            let hdr = encode_cache_header(
                                file_len,
                                h,
                                layout_hash,
                                total_resident,
                                total_decode,
                                &shard_sizes,
                            );
                            if f.write_all(&hdr).is_ok() {
                                Some((tmp, f))
                            } else {
                                let _ = std::fs::remove_file(&tmp);
                                None
                            }
                        }
                        Err(_) => None,
                    }
                }
                _ => None,
            };
            for (batch, n) in &batches {
                let mut dump = tmp_writer.as_mut().map(|(_, f)| f);
                r.upload(&mut file, batch, *n, dump.as_deref_mut())?;
            }
            if let (Some((tmp, mut f)), Some(dest)) = (tmp_writer, cache_file) {
                if f.flush().is_ok() && f.sync_data().is_ok() {
                    drop(f);
                    if let Err(e) = std::fs::rename(&tmp, dest) {
                        eprintln!("HTP cache rename failed: {e}");
                        let _ = std::fs::remove_file(&tmp);
                    }
                } else {
                    drop(f);
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
        let kv_uncached =
            std::env::var_os("APXINF_HTP_KV_UNCACHED").as_deref() == Some("1".as_ref());
        let kv_eager = std::env::var_os("APXINF_HTP_KV_EAGER").as_deref() == Some("1".as_ref());
        let initial_kv_cap = if !kv_eager && graph.capacity > 32768 {
            32768u32
        } else {
            graph.capacity
        };
        let layer_start = compute_kv_layer_start(graph)?;
        r.kv_caches = graph.caches;
        r.kv_width = graph.kv_width;
        r.kv_output_suffix = graph.output_suffix as u32;
        r.kv_uncached = kv_uncached;
        r.kv_layer_start = layer_start;
        r.kv_alloc_cap = initial_kv_cap;
        if initial_kv_cap != graph.capacity {
            r.set_dsp_kv_cap(initial_kv_cap)?;
        }
        let (pinned_shards, pinned_bindings, kv_windows) = build_kv_windows_from_meta(
            r.kv_caches,
            r.kv_width,
            r.kv_output_suffix,
            &r.kv_layer_start,
            initial_kv_cap,
            kv_uncached,
            r.async_swap,
        )?;
        let kv_count = kv_windows.len();
        let pinned_layers = kv_windows
            .first()
            .filter(|w| w.pinned)
            .map(|w| w.layer_end)
            .unwrap_or(0);
        if !pinned_shards.is_empty() {
            let h = r.h;
            r.kv_pinned_shards = pinned_shards;
            for (idx, shard) in r.kv_pinned_shards.iter_mut() {
                shard.map().map_err(|e| {
                    Error::Other(format!("pinned KV shard {idx} [{} bytes] {e}", shard.len))
                })?;
                status(&format!("pinned KV shard {idx} attach"), unsafe {
                    apx_attach(h, *idx as i32, shard.fd, shard.len)
                })?;
            }
            bind_kv_batch(h, &pinned_bindings, "pinned KV bind")?;
            r.kv_pinned_bindings = pinned_bindings;
        }
        r.swap_seq = kv_windows
            .iter()
            .enumerate()
            .filter_map(|(wi, w)| (!w.pinned).then_some(wi))
            .collect();
        r.kv_windows = kv_windows;
        if r.swap_seq.len() > 1 {
            unsafe { apx_pin_prime_cores() };
            if r.async_swap {
                r.swapper = Some(AsyncSwapper::spawn()?);
            }
        }
        if let Some(&first_swap) = r.swap_seq.first() {
            r.activate_kv_window(first_swap)?;
        }
        if r.trace {
            let layout_name = if has_compact { "layout5" } else { "layout4" };
            let kv_mode = if kv_count == 0 {
                "internal"
            } else if kv_count == 1 {
                "static-dmabuf"
            } else if pinned_layers > 0 {
                if r.async_swap {
                    "partial-pin-async-dmabuf"
                } else {
                    "partial-pin-dmabuf"
                }
            } else {
                "windowed-dmabuf"
            };
            eprintln!(
                "HTP_LOAD layout={layout_name} cache={cache_state} ctx={} kv_mode={kv_mode} kv_windows={kv_count} pinned_layers={pinned_layers} kv_uncached={} load_ms={:.1} resident_bytes={total_resident} decode_bytes={total_decode}",
                graph.capacity,
                u8::from(kv_uncached),
                t_load.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(r)
    }
    fn set_dsp_kv_cap(&self, cap: u32) -> Result<()> {
        let req = words(&[ABI, SET_KV_CAP, cap, 0]);
        let mut out = [0u8; 32];
        status("DSP set_kv_cap", unsafe {
            apx_run(self.h, req.as_ptr(), req.len() as i32, out.as_mut_ptr(), 32)
        })
    }
    fn ensure_kv_capacity(&mut self, needed: u32) -> Result<()> {
        if needed <= self.kv_alloc_cap || self.capacity <= 512 {
            return Ok(());
        }
        let new_cap = if needed <= 65536 { 65536u32 } else { 131072u32 }.min(self.capacity);
        let copy_bytes = (self.pos as usize)
            .checked_mul(self.kv_width as usize)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Contract("KV copy size overflow"))?;
        let (mut new_pinned_shards, new_pinned_bindings, mut new_windows) =
            build_kv_windows_from_meta(
                self.kv_caches,
                self.kv_width,
                self.kv_output_suffix,
                &self.kv_layer_start,
                new_cap,
                self.kv_uncached,
                self.async_swap,
            )?;
        // Stop any in-flight swapper before touching old KV shards so every
        // `SwapShardRef` raw pointer has completed before CPU reads or unmaps.
        if let Some(mut sw) = self.swapper.take() {
            let wait_res = sw.wait(&mut self.kv_windows);
            sw.stop();
            wait_res?;
        }
        // Copy existing `pos` tokens per layer before detaching old shards.
        if copy_bytes > 0 {
            let mut all_old: Vec<(u32, usize, u32, usize, u32)> = self.kv_pinned_bindings.clone();
            for w in &self.kv_windows {
                all_old.extend_from_slice(&w.bindings);
            }
            let mut all_new: Vec<(u32, usize, u32, usize, u32)> = new_pinned_bindings.clone();
            for w in &new_windows {
                all_new.extend_from_slice(&w.bindings);
            }
            // Invalidate ARM64 CPU caches for old shards so cDSP writes are visible.
            for (_, s) in &self.kv_pinned_shards {
                status("KV grow read sync start", unsafe { apx_sync_read(s.fd, 0) })?;
            }
            for w in &self.kv_windows {
                for (_, s) in &w.shards {
                    status("KV grow read sync start", unsafe { apx_sync_read(s.fd, 0) })?;
                }
            }
            let copy_res = (|| -> Result<()> {
                for (_, s) in &mut new_pinned_shards {
                    status("KV grow sync start", unsafe { apx_sync(s.fd, 0) })?;
                }
                for w in &mut new_windows {
                    for (_, s) in &mut w.shards {
                        status("KV grow sync start", unsafe { apx_sync(s.fd, 0) })?;
                    }
                }
                let find_old = |idx: usize| -> Option<&Shared> {
                    if let Some((_, s)) = self.kv_pinned_shards.iter().find(|(i, _)| *i == idx) {
                        return Some(s);
                    }
                    for w in &self.kv_windows {
                        if let Some((_, s)) = w.shards.iter().find(|(i, _)| *i == idx) {
                            return Some(s);
                        }
                    }
                    None
                };
                fn find_new_mut<'a>(
                    pinned: &'a mut [(usize, Shared)],
                    windows: &'a mut [KvWindow],
                    idx: usize,
                ) -> Option<&'a mut Shared> {
                    if let Some((_, s)) = pinned.iter_mut().find(|(i, _)| *i == idx) {
                        return Some(s);
                    }
                    for w in windows.iter_mut() {
                        if let Some((_, s)) = w.shards.iter_mut().find(|(i, _)| *i == idx) {
                            return Some(s);
                        }
                    }
                    None
                }
                let copy_shard_range =
                    |src: &Shared, src_off: u32, dst: &mut Shared, dst_off: u32| -> Result<()> {
                        let s0 = src_off as usize;
                        let s1 = s0
                            .checked_add(copy_bytes)
                            .ok_or(Error::Contract("KV copy range overflow"))?;
                        let d0 = dst_off as usize;
                        let d1 = d0
                            .checked_add(copy_bytes)
                            .ok_or(Error::Contract("KV copy range overflow"))?;
                        // SAFETY: old shards are read-synced and idle; new shards are
                        // freshly allocated and write-synced.
                        let src_bytes = unsafe { src.as_slice() }
                            .get(s0..s1)
                            .ok_or(Error::Contract("KV copy source out of bounds"))?;
                        let dst_bytes = unsafe { dst.as_mut_slice() }
                            .get_mut(d0..d1)
                            .ok_or(Error::Contract("KV copy destination out of bounds"))?;
                        dst_bytes.copy_from_slice(src_bytes);
                        Ok(())
                    };
                for &(layer, ok_sh, ok_off, ov_sh, ov_off) in &all_old {
                    let &(_, nk_sh, nk_off, nv_sh, nv_off) = all_new
                        .iter()
                        .find(|(l, ..)| *l == layer)
                        .ok_or(Error::Contract("missing layer binding during KV grow"))?;
                    let old_k = find_old(ok_sh).ok_or(Error::Contract("missing old K shard"))?;
                    let new_k = find_new_mut(&mut new_pinned_shards, &mut new_windows, nk_sh)
                        .ok_or(Error::Contract("missing new K shard"))?;
                    copy_shard_range(old_k, ok_off, new_k, nk_off)?;
                    let old_v = find_old(ov_sh).ok_or(Error::Contract("missing old V shard"))?;
                    let new_v = find_new_mut(&mut new_pinned_shards, &mut new_windows, nv_sh)
                        .ok_or(Error::Contract("missing new V shard"))?;
                    copy_shard_range(old_v, ov_off, new_v, nv_off)?;
                }
                for (_, s) in &mut new_pinned_shards {
                    status("KV grow sync end", unsafe { apx_sync(s.fd, 1) })?;
                }
                for w in &mut new_windows {
                    for (_, s) in &mut w.shards {
                        status("KV grow sync end", unsafe { apx_sync(s.fd, 1) })?;
                    }
                }
                Ok(())
            })();
            let mut end_err: Option<Error> = None;
            for (_, s) in &self.kv_pinned_shards {
                if let Err(e) = status("KV grow read sync end", unsafe { apx_sync_read(s.fd, 1) }) {
                    end_err.get_or_insert(e);
                }
            }
            for w in &self.kv_windows {
                for (_, s) in &w.shards {
                    if let Err(e) =
                        status("KV grow read sync end", unsafe { apx_sync_read(s.fd, 1) })
                    {
                        end_err.get_or_insert(e);
                    }
                }
            }
            copy_res?;
            if let Some(e) = end_err {
                return Err(e);
            }
        }
        // Any failure from detaching old shards onward leaves DSP bindings
        // inconsistent; poison until the full swap finishes.
        self.poisoned = true;
        let mut detach_ids = Vec::new();
        for &(idx, _) in &self.kv_pinned_shards {
            detach_ids.push(idx as u32);
        }
        if let Some(cur) = self.active_kv_window.take() {
            for &(idx, _) in &self.kv_windows[cur].shards {
                detach_ids.push(idx as u32);
            }
        }
        if !detach_ids.is_empty() {
            let mut req = Vec::with_capacity(4 + detach_ids.len());
            req.push(ABI);
            req.push(SHARD_DETACH_BATCH);
            req.push(detach_ids.len() as u32);
            req.push(0);
            req.extend(detach_ids);
            let req_bytes = words(&req);
            let req_len = i32::try_from(req_bytes.len())
                .map_err(|_| Error::Contract("KV detach request exceeds ABI"))?;
            let mut out = [0u8; 32];
            status("KV grow detach old", unsafe {
                apx_run(self.h, req_bytes.as_ptr(), req_len, out.as_mut_ptr(), 32)
            })?;
        }
        for w in &mut self.kv_windows {
            for (_, s) in &mut w.shards {
                let _ = s.unmap();
            }
        }
        self.kv_windows.clear();
        for (_, s) in &mut self.kv_pinned_shards {
            let _ = s.unmap();
        }
        self.kv_pinned_shards.clear();
        self.kv_pinned_bindings.clear();
        // Update DSP kv_alloc_cap and install new shards/windows.
        self.set_dsp_kv_cap(new_cap)?;
        self.kv_alloc_cap = new_cap;
        if !new_pinned_shards.is_empty() {
            let h = self.h;
            self.kv_pinned_shards = new_pinned_shards;
            for (idx, shard) in self.kv_pinned_shards.iter_mut() {
                shard.map().map_err(|e| {
                    Error::Other(format!(
                        "grown pinned KV shard {idx} [{} bytes] {e}",
                        shard.len
                    ))
                })?;
                status(&format!("grown pinned KV shard {idx} attach"), unsafe {
                    apx_attach(h, *idx as i32, shard.fd, shard.len)
                })?;
            }
            bind_kv_batch(h, &new_pinned_bindings, "grown pinned KV bind")?;
            self.kv_pinned_bindings = new_pinned_bindings;
        }
        self.swap_seq = new_windows
            .iter()
            .enumerate()
            .filter_map(|(wi, w)| (!w.pinned).then_some(wi))
            .collect();
        self.kv_windows = new_windows;
        if self.swap_seq.len() > 1 {
            unsafe { apx_pin_prime_cores() };
            if self.async_swap {
                self.swapper = Some(AsyncSwapper::spawn()?);
            }
        }
        if let Some(&first_swap) = self.swap_seq.first() {
            self.activate_kv_window(first_swap)?;
        }
        self.poisoned = false;
        if self.trace {
            eprintln!(
                "HTP_KV_GROW pos={} new_cap={new_cap} windows={}",
                self.pos,
                self.kv_windows.len()
            );
        }
        Ok(())
    }
    fn detach_kv_window(&mut self, wi: usize) -> Result<()> {
        let mut req = Vec::with_capacity(4 + self.kv_windows[wi].shards.len());
        req.push(ABI);
        req.push(SHARD_DETACH_BATCH);
        req.push(self.kv_windows[wi].shards.len() as u32);
        req.push(0);
        for &(idx, _) in &self.kv_windows[wi].shards {
            req.push(idx as u32);
        }
        let req_bytes = words(&req);
        let mut out = [0u8; 32];
        status("KV shard detach batch", unsafe {
            apx_run(
                self.h,
                req_bytes.as_ptr(),
                req_bytes.len() as i32,
                out.as_mut_ptr(),
                32,
            )
        })?;
        if self.active_kv_window == Some(wi) {
            self.active_kv_window = None;
        }
        Ok(())
    }
    fn attach_bind_kv_window(&mut self, wi: usize) -> Result<()> {
        let h = self.h;
        for (idx, shard) in &self.kv_windows[wi].shards {
            debug_assert!(shard.mapped);
            status(&format!("KV shard {idx} attach"), unsafe {
                apx_attach(h, *idx as i32, shard.fd, shard.len)
            })?;
        }
        bind_kv_batch(h, &self.kv_windows[wi].bindings, "KV bind batch")?;
        self.active_kv_window = Some(wi);
        Ok(())
    }
    fn wait_swapper(&mut self) -> Result<()> {
        if let Some(sw) = self.swapper.as_mut() {
            sw.wait(&mut self.kv_windows)?;
        }
        Ok(())
    }
    fn prepare_async_prefetch(&mut self, cur_wi: usize) -> Result<()> {
        if self.swap_seq.len() <= 1 || self.swapper.is_none() {
            return Ok(());
        }
        let next_swap = if self.kv_windows[cur_wi].pinned {
            self.swap_seq[0]
        } else {
            let pos = self.swap_seq.iter().position(|&x| x == cur_wi).unwrap_or(0);
            self.swap_seq[(pos + 1) % self.swap_seq.len()]
        };
        if self.kv_windows[cur_wi].pinned {
            if let Some(attached) = self.active_kv_window {
                if attached != next_swap {
                    self.detach_kv_window(attached)?;
                }
            }
        }
        let mut unmap = Vec::new();
        for &wi in &self.swap_seq {
            if wi != cur_wi && wi != next_swap && Some(wi) != self.active_kv_window {
                for (si, &(_, ref s)) in self.kv_windows[wi].shards.iter().enumerate() {
                    if s.mapped {
                        unmap.push(SwapShardRef {
                            wi,
                            si,
                            fd: s.fd,
                            ptr: s.p.as_ptr() as usize,
                            len: s.len,
                        });
                    }
                }
            }
        }
        let mut map = Vec::new();
        for (si, &(_, ref s)) in self.kv_windows[next_swap].shards.iter().enumerate() {
            if !s.mapped {
                map.push(SwapShardRef {
                    wi: next_swap,
                    si,
                    fd: s.fd,
                    ptr: s.p.as_ptr() as usize,
                    len: s.len,
                });
            }
        }
        if !unmap.is_empty() || !map.is_empty() {
            if let Some(sw) = self.swapper.as_mut() {
                sw.submit(unmap, map)?;
            }
        }
        Ok(())
    }
    fn activate_kv_window(&mut self, target: usize) -> Result<()> {
        if self.kv_windows[target].pinned {
            return Ok(());
        }
        self.wait_swapper()?;
        if self.active_kv_window == Some(target) {
            return Ok(());
        }
        if let Some(cur) = self.active_kv_window {
            self.detach_kv_window(cur)?;
            for (_, shard) in self.kv_windows[cur].shards.iter_mut() {
                shard.unmap()?;
            }
        }
        for (idx, shard) in self.kv_windows[target].shards.iter_mut() {
            if !shard.mapped {
                shard.map().map_err(|e| {
                    Error::Other(format!("KV shard {idx} [{} bytes] {e}", shard.len))
                })?;
            }
        }
        self.attach_bind_kv_window(target)
    }
    fn upload_from_cache(
        &mut self,
        cf: &mut File,
        batch: &[(usize, WeightSpan, usize)],
        n: usize,
    ) -> Result<()> {
        let mut b = Shared::new(n)?;
        let mut sentinels = Vec::with_capacity(batch.len() * 2);
        b.init(|dst| {
            cf.read_exact(dst)?;
            for &(_, span, offset) in batch {
                let span_len = stored_bytes(&span)?;
                let w = &dst[offset..offset + span_len];
                sentinels.push((offset, w[0]));
                sentinels.push((offset + w.len() - 1, w[w.len() - 1]));
            }
            Ok(())
        })?;
        let idx = self.attach(b)?;
        if let (Some(&first), Some(&last)) = (sentinels.first(), sentinels.last()) {
            for (off, value) in [first, last] {
                if self.probe_byte(idx, off)? != value {
                    return Err(Error::Other(format!(
                        "shard {idx} cache verification mismatch at {off}"
                    )));
                }
            }
        }
        for &(i, _, off) in batch {
            let w_idx =
                i32::try_from(i).map_err(|_| Error::Contract("weight index exceeds ABI"))?;
            let s_idx =
                i32::try_from(idx).map_err(|_| Error::Contract("shard index exceeds ABI"))?;
            let byte_off =
                i32::try_from(off).map_err(|_| Error::Contract("weight offset exceeds ABI"))?;
            status("DSP weight bind", unsafe {
                apx_bind(self.h, w_idx, s_idx, byte_off)
            })?;
        }
        Ok(())
    }
    fn upload(
        &mut self,
        file: &mut File,
        batch: &[(usize, WeightSpan, usize)],
        n: usize,
        cache_out: Option<&mut File>,
    ) -> Result<()> {
        let mut b = Shared::new(n)?;
        let mut sentinels = Vec::new();
        b.init(|dst| {
            for &(_, span, offset) in batch {
                file.seek(SeekFrom::Start(span.offset))?;
                let span_len = stored_bytes(&span)?;
                let w = &mut dst[offset..offset + span_len];
                if span.compact {
                    let raw_rb = match span.kind {
                        WeightKind::Q4K => (span.cols / 256) as usize * 144,
                        WeightKind::Q6K => (span.cols / 256) as usize * 210,
                        WeightKind::F32 => {
                            return Err(Error::Contract("invalid compact weight kind"))
                        }
                    };
                    let tb = compact_tile_bytes(span.kind, span.cols)
                        .ok_or(Error::Contract("invalid compact tile geometry"))?;
                    let n_tiles = (span.rows / 32) as usize;
                    let data_bytes = n_tiles * tb;
                    let meta_bytes = w8a8_meta_bytes(span.kind, span.cols, span.rows);
                    let mut raw = vec![0u8; span.rows as usize * raw_rb];
                    file.read_exact(&mut raw)?;
                    let (w_tiles, w_meta) = w.split_at_mut(data_bytes);
                    let n_threads = std::thread::available_parallelism()
                        .map(|n| n.get().min(8))
                        .unwrap_or(4);
                    if meta_bytes > 0 {
                        let ng = (span.cols / 2048) as usize;
                        let n_pairs = (span.rows / 64) as usize;
                        let pair_meta_bytes = ng * crate::plan::W8A8_META_PAIR_BYTES;
                        let pairs_per_chunk = (n_pairs + n_threads - 1) / n_threads;
                        let raw_ref = &raw;
                        std::thread::scope(|s| {
                            let mut t_rest = w_tiles;
                            let mut m_rest = w_meta;
                            let mut p0 = 0usize;
                            while p0 < n_pairs {
                                let np = (n_pairs - p0).min(pairs_per_chunk);
                                let (t_slice, tr) = t_rest.split_at_mut(np * 2 * tb);
                                let (m_slice, mr) = m_rest.split_at_mut(np * pair_meta_bytes);
                                t_rest = tr;
                                m_rest = mr;
                                let r0 = p0 * 64;
                                s.spawn(move || {
                                    for lp in 0..np {
                                        let src64 = &raw_ref[(r0 + lp * 64) * raw_rb
                                            ..(r0 + (lp + 1) * 64) * raw_rb];
                                        compact_convert_chunk(
                                            span.kind,
                                            span.cols,
                                            &src64[..32 * raw_rb],
                                            &mut t_slice[lp * 2 * tb..(lp * 2 + 1) * tb],
                                        );
                                        compact_convert_chunk(
                                            span.kind,
                                            span.cols,
                                            &src64[32 * raw_rb..],
                                            &mut t_slice[(lp * 2 + 1) * tb..(lp + 1) * 2 * tb],
                                        );
                                        compute_w8a8_meta_pair(
                                            span.kind,
                                            span.cols,
                                            src64,
                                            &mut m_slice
                                                [lp * pair_meta_bytes..(lp + 1) * pair_meta_bytes],
                                        );
                                    }
                                });
                                p0 += np;
                            }
                        });
                    } else {
                        let tiles_per_chunk = (n_tiles + n_threads - 1) / n_threads;
                        let raw_ref = &raw;
                        std::thread::scope(|s| {
                            let mut t_rest = w_tiles;
                            let mut ti = 0usize;
                            while ti < n_tiles {
                                let nt = (n_tiles - ti).min(tiles_per_chunk);
                                let (t_slice, tr) = t_rest.split_at_mut(nt * tb);
                                t_rest = tr;
                                s.spawn(move || {
                                    for j in 0..nt {
                                        let src32 = &raw_ref
                                            [(ti + j) * 32 * raw_rb..(ti + j + 1) * 32 * raw_rb];
                                        compact_convert_chunk(
                                            span.kind,
                                            span.cols,
                                            src32,
                                            &mut t_slice[j * tb..(j + 1) * tb],
                                        );
                                    }
                                });
                                ti += nt;
                            }
                        });
                    }
                } else if span.tile {
                    let (raw_rb, tb) = match span.kind {
                        WeightKind::Q4K => (
                            (span.cols / 256) as usize * 144,
                            tile_bytes(span.kind, span.cols).unwrap(),
                        ),
                        WeightKind::Q6K => (
                            (span.cols / 256) as usize * 210,
                            tile_bytes(span.kind, span.cols).unwrap(),
                        ),
                        WeightKind::F32 => return Err(Error::Contract("invalid tile weight kind")),
                    };
                    if span.rows % 32 != 0 || w.len() != (span.rows / 32) as usize * tb {
                        return Err(Error::Contract("invalid tile weight span"));
                    }
                    let tiles_per_chunk = (1024 * 1024 / (32 * raw_rb)).max(1);
                    let chunk_rows = tiles_per_chunk * 32;
                    let mut raw = vec![0u8; chunk_rows * raw_rb];
                    let mut row = 0usize;
                    while row < span.rows as usize {
                        let nr = (span.rows as usize - row).min(chunk_rows);
                        file.read_exact(&mut raw[..nr * raw_rb])?;
                        for j in 0..nr / 32 {
                            let src = &raw[j * 32 * raw_rb..(j + 1) * 32 * raw_rb];
                            let dst_off = ((row / 32) + j) * tb;
                            tile_convert_chunk(
                                span.kind,
                                span.cols,
                                src,
                                &mut w[dst_off..dst_off + tb],
                            );
                        }
                        row += nr;
                    }
                } else if span.q4k_hdr {
                    let nb = (span.cols / 256) as usize;
                    let raw_row = nb * 144;
                    let hdr_row = (nb * 152 + 127) & !127;
                    let chunk_rows = (256 * 1024 / raw_row).max(1);
                    let mut raw = vec![0u8; chunk_rows * raw_row];
                    let mut row = 0usize;
                    while row < span.rows as usize {
                        let nr = (span.rows as usize - row).min(chunk_rows);
                        file.read_exact(&mut raw[..nr * raw_row])?;
                        for j in 0..nr {
                            let src = &raw[j * raw_row..(j + 1) * raw_row];
                            let dst_row = &mut w[(row + j) * hdr_row..(row + j + 1) * hdr_row];
                            let (codes, rest) = dst_row.split_at_mut(nb * 128);
                            for b in 0..nb {
                                let blk = &src[b * 144..(b + 1) * 144];
                                codes[b * 128..(b + 1) * 128].copy_from_slice(&blk[16..144]);
                                let hp = &mut rest[b * 24..b * 24 + 24];
                                let d = f16_value(u16::from_le_bytes([blk[0], blk[1]]));
                                let m = f16_value(u16::from_le_bytes([blk[2], blk[3]]));
                                hp[0..4].copy_from_slice(&d.to_le_bytes());
                                hp[4..8].copy_from_slice(&m.to_le_bytes());
                                let s = &blk[4..16];
                                for g in 0..8 {
                                    hp[8 + g] = q4_scale(s, g);
                                    hp[16 + g] = q4_min(s, g);
                                }
                            }
                            for x in rest[nb * 24..].iter_mut() {
                                *x = 0;
                            }
                        }
                        row += nr;
                    }
                } else if span.q4k_c1 {
                    let nb = (span.cols / 256) as usize;
                    let row_bytes = nb * 144;
                    let chunk_rows = (256 * 1024 / row_bytes).max(1);
                    let mut raw = vec![0u8; chunk_rows * row_bytes];
                    let mut row = 0usize;
                    while row < span.rows as usize {
                        let nr = (span.rows as usize - row).min(chunk_rows);
                        file.read_exact(&mut raw[..nr * row_bytes])?;
                        for j in 0..nr {
                            let src = &raw[j * row_bytes..(j + 1) * row_bytes];
                            let dst_row = &mut w[(row + j) * row_bytes..(row + j + 1) * row_bytes];
                            let (codes, headers) = dst_row.split_at_mut(nb * 128);
                            for block in 0..nb {
                                let blk = &src[block * 144..(block + 1) * 144];
                                codes[block * 128..(block + 1) * 128].copy_from_slice(&blk[16..]);
                                headers[block * 16..(block + 1) * 16].copy_from_slice(&blk[..16]);
                            }
                        }
                        row += nr;
                    }
                } else {
                    file.read_exact(w)?;
                }
                sentinels.push((offset, w[0]));
                sentinels.push((offset + w.len() - 1, w[w.len() - 1]));
            }
            if let Some(out) = cache_out {
                out.write_all(dst)?;
            }
            Ok(())
        })?;
        let idx = self.attach(b)?;
        // Verify first/last bytes of each physical shard after cache transfer.
        if let (Some(&first), Some(&last)) = (sentinels.first(), sentinels.last()) {
            for (off, value) in [first, last] {
                if self.probe_byte(idx, off)? != value {
                    return Err(Error::Other(format!(
                        "shard {idx} verification mismatch at {off}"
                    )));
                }
            }
        }
        for &(i, _, off) in batch {
            let w_idx =
                i32::try_from(i).map_err(|_| Error::Contract("weight index exceeds ABI"))?;
            let s_idx =
                i32::try_from(idx).map_err(|_| Error::Contract("shard index exceeds ABI"))?;
            let byte_off =
                i32::try_from(off).map_err(|_| Error::Contract("weight offset exceeds ABI"))?;
            status("DSP weight bind", unsafe {
                apx_bind(self.h, w_idx, s_idx, byte_off)
            })?;
        }
        Ok(())
    }
    pub fn reset(&mut self) -> Result<()> {
        if self.poisoned || self.h == 0 {
            return Err(Error::Contract("cannot reset a failed runtime"));
        }
        if self.pos == 0 {
            return Ok(());
        }
        self.poisoned = true;
        status("DSP reset", unsafe { apx_reset(self.h) })?;
        self.poisoned = false;
        self.pos = 0;
        Ok(())
    }
    pub fn pos(&self) -> u32 {
        self.pos
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// Rewind KV position to any prefix length `new_pos <= pos` in O(1).
    pub fn truncate(&mut self, new_pos: u32) -> Result<()> {
        if self.poisoned || self.h == 0 {
            return Err(Error::Contract("cannot truncate a failed runtime"));
        }
        if new_pos > self.pos {
            return Err(Error::Contract("cannot truncate past current position"));
        }
        if new_pos == self.pos {
            return Ok(());
        }
        if new_pos == 0 {
            return self.reset();
        }
        let req = words(&[ABI, SET_POS, new_pos, 0]);
        let mut out = [0u8; 32];
        self.poisoned = true;
        status("DSP set_pos", unsafe {
            apx_run(self.h, req.as_ptr(), req.len() as i32, out.as_mut_ptr(), 32)
        })?;
        self.poisoned = false;
        self.pos = new_pos;
        Ok(())
    }
    fn base_wire(&self, mode: u32, windowed: bool) -> u32 {
        mode | (self.hvx_workers << WORKER_SHIFT)
            | (u32::from(!self.hmx_enabled) << HMX_DISABLE_SHIFT)
            | (u32::from(!self.hmx_gqa_enabled) << GQA_DISABLE_SHIFT)
            | (u32::from(self.fuse_up_enabled) << FUSE_UP_ENABLE_SHIFT)
            | (u32::from(self.fuse_gate_up_enabled) << FUSE_GATE_UP_ENABLE_SHIFT)
            | (u32::from(!self.w8a8_enabled) << W8A8_DISABLE_SHIFT)
            | (u32::from(windowed) << WINDOW_SHIFT)
            | (u32::from(self.prof) << PROF_SHIFT)
    }
    pub fn forward(&mut self, ids: &[u32], all: bool) -> Result<(Tensor, Timing)> {
        // Full-logits responses keep the 64-row transport cap; last-row
        // requests (prefill) may use the 512-token wide batch (`WIDE_BATCH`).
        let limit = if all { MAX_BATCH } else { WIDE_BATCH };
        if self.h == 0
            || self.poisoned
            || ids.is_empty()
            || ids.len() > limit
            || ids.len() > (self.capacity - self.pos) as usize
            || ids.iter().any(|&i| i >= self.vocab)
        {
            return Err(Error::Contract("invalid DSP forward request"));
        }
        let count = ids.len() as u32;
        self.ensure_kv_capacity(self.pos + count)?;
        let mode = u32::from(all);
        let rows = if all { ids.len() } else { 1 };
        let nbytes = (self.vocab as usize)
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(32))
            .ok_or(Error::Contract("DSP response size overflow"))?;
        let resp_len =
            i32::try_from(nbytes).map_err(|_| Error::Contract("DSP response size exceeds ABI"))?;
        let start = Instant::now();
        let mut total_dsp_us = 0u64;
        let mut last_workers = self.hvx_workers;
        let mut swap_ms = 0.0f64;
        let n_win = self.kv_windows.len();
        self.poisoned = true;
        if n_win <= 1 {
            let wire = self.base_wire(mode, false);
            let mut req = words(&[ABI, wire, count, self.pos]);
            req.extend(words(ids));
            if self.response.len() != nbytes {
                self.response.resize(nbytes, 0);
            }
            let req_len = i32::try_from(req.len())
                .map_err(|_| Error::Contract("DSP request size exceeds ABI"))?;
            status("DSP graph run", unsafe {
                apx_run(
                    self.h,
                    req.as_ptr(),
                    req_len,
                    self.response.as_mut_ptr(),
                    resp_len,
                )
            })?;
            let (d, w) = timing(&self.response, mode, self.hvx_workers)?;
            total_dsp_us = d;
            last_workers = w;
        } else {
            let wire = self.base_wire(mode, true);
            let pos = self.pos;
            let mut ack = [0u8; 32];
            for wi in 0..n_win {
                let ts = Instant::now();
                self.activate_kv_window(wi)?;
                if self.async_swap && self.swapper.is_some() {
                    self.prepare_async_prefetch(wi)?;
                }
                swap_ms += ts.elapsed().as_secs_f64() * 1000.0;
                let w = &self.kv_windows[wi];
                let is_last = wi + 1 == n_win;
                let is_pinned = w.pinned;
                let lef = w.layer_end | if is_last { 0x8000_0000 } else { 0 };
                let mut req = words(&[ABI, wire, count, pos]);
                req.extend(words(ids));
                req.extend(words(&[w.op_begin, w.op_end, w.layer_begin, lef]));
                if is_last {
                    if self.response.len() != nbytes {
                        self.response.resize(nbytes, 0);
                    }
                    let rc = unsafe {
                        apx_run(
                            self.h,
                            req.as_ptr(),
                            req.len() as i32,
                            self.response.as_mut_ptr(),
                            self.response.len() as i32,
                        )
                    };
                    let ts2 = Instant::now();
                    let sw_res = self.wait_swapper();
                    swap_ms += ts2.elapsed().as_secs_f64() * 1000.0;
                    status("DSP graph run", rc)?;
                    sw_res?;
                    let (d, wk) = timing(&self.response, mode, self.hvx_workers)?;
                    total_dsp_us += d;
                    last_workers = wk;
                } else {
                    let rc = unsafe {
                        apx_run(self.h, req.as_ptr(), req.len() as i32, ack.as_mut_ptr(), 32)
                    };
                    let ts2 = Instant::now();
                    let sw_res = self.wait_swapper();
                    swap_ms += ts2.elapsed().as_secs_f64() * 1000.0;
                    status("DSP graph window", rc)?;
                    sw_res?;
                    if self.async_swap && self.swapper.is_some() && !is_pinned {
                        let ts3 = Instant::now();
                        self.detach_kv_window(wi)?;
                        swap_ms += ts3.elapsed().as_secs_f64() * 1000.0;
                    }
                    let (d, wk) = timing(&ack, mode, self.hvx_workers)?;
                    total_dsp_us += d;
                    last_workers = wk;
                }
            }
        }
        let rpc_ms = start.elapsed().as_secs_f64() * 1000.;
        let (dsp_us, hvx_workers) = (total_dsp_us, last_workers);
        // DSP logits are native little-endian F32; the ABI response buffer
        // already has the exact Tensor layout, so reuse it instead of a copy.
        #[cfg(target_endian = "little")]
        let out = {
            let bytes = &self.response[32..];
            let all_finite = bytes.chunks_exact(4).all(|b| {
                let bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                (bits & 0x7f80_0000) != 0x7f80_0000
            });
            if !all_finite {
                return Err(Error::Contract("non-finite DSP output"));
            }
            Tensor::from_raw(
                vec![rows, self.vocab as usize].into(),
                DType::F32,
                apxinf_core::Device::Cpu,
                bytes.to_vec(),
            )?
        };
        #[cfg(not(target_endian = "little"))]
        let out = {
            let mut out = Tensor::zeros(vec![rows, self.vocab as usize], DType::F32);
            for (dst, src) in out
                .as_f32_mut()?
                .iter_mut()
                .zip(self.response[32..].chunks_exact(4))
            {
                *dst = f32::from_le_bytes(src.try_into().unwrap());
                if !dst.is_finite() {
                    return Err(Error::Contract("non-finite DSP output"));
                }
            }
            out
        };
        if self.trace {
            if n_win > 1 {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3} swap_ms={swap_ms:.3}",
                    self.pos, self.hvx_workers,
                );
            } else {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3}",
                    self.pos, self.hvx_workers,
                );
            }
        }
        if self.prof {
            self.dump_prof(count);
        }
        self.pos += count;
        self.poisoned = false;
        Ok((
            out,
            Timing {
                dsp_us,
                rpc_ms,
                hvx_workers,
            },
        ))
    }
    /// Evaluate a prefix chunk that will not consume logits (e.g. a non-final
    /// prefill chunk). Updates KV/position without running the output suffix;
    /// `forward` with all=true remains the all-logits entry point.
    pub fn forward_prefix(&mut self, ids: &[u32]) -> Result<Timing> {
        if self.h == 0
            || self.poisoned
            || ids.is_empty()
            || ids.len() > WIDE_BATCH
            || ids.len() > (self.capacity - self.pos) as usize
            || ids.iter().any(|&i| i >= self.vocab)
        {
            return Err(Error::Contract("invalid DSP prefix request"));
        }
        let count = ids.len() as u32;
        self.ensure_kv_capacity(self.pos + count)?;
        let mode = NO_LOGITS;
        let start = Instant::now();
        let mut total_dsp_us = 0u64;
        let mut last_workers = self.hvx_workers;
        let mut swap_ms = 0.0f64;
        let n_win = self.kv_windows.len();
        if self.response.len() != 32 {
            self.response.resize(32, 0);
        }
        self.poisoned = true;
        if n_win <= 1 {
            let wire = self.base_wire(mode, false);
            let mut req = words(&[ABI, wire, count, self.pos]);
            req.extend(words(ids));
            let req_len = i32::try_from(req.len())
                .map_err(|_| Error::Contract("DSP request size exceeds ABI"))?;
            status("DSP graph run", unsafe {
                apx_run(
                    self.h,
                    req.as_ptr(),
                    req_len,
                    self.response.as_mut_ptr(),
                    32,
                )
            })?;
            let (d, w) = timing(&self.response, mode, self.hvx_workers)?;
            total_dsp_us = d;
            last_workers = w;
        } else {
            let wire = self.base_wire(mode, true);
            let pos = self.pos;
            for wi in 0..n_win {
                let ts = Instant::now();
                self.activate_kv_window(wi)?;
                if self.async_swap && self.swapper.is_some() {
                    self.prepare_async_prefetch(wi)?;
                }
                swap_ms += ts.elapsed().as_secs_f64() * 1000.0;
                let w = &self.kv_windows[wi];
                let is_last = wi + 1 == n_win;
                let is_pinned = w.pinned;
                let lef = w.layer_end | if is_last { 0x8000_0000 } else { 0 };
                let mut req = words(&[ABI, wire, count, pos]);
                req.extend(words(ids));
                req.extend(words(&[w.op_begin, w.op_end, w.layer_begin, lef]));
                let rc = unsafe {
                    apx_run(
                        self.h,
                        req.as_ptr(),
                        req.len() as i32,
                        self.response.as_mut_ptr(),
                        32,
                    )
                };
                let ts2 = Instant::now();
                let sw_res = self.wait_swapper();
                swap_ms += ts2.elapsed().as_secs_f64() * 1000.0;
                status("DSP graph window", rc)?;
                sw_res?;
                if !is_last && self.async_swap && self.swapper.is_some() && !is_pinned {
                    let ts3 = Instant::now();
                    self.detach_kv_window(wi)?;
                    swap_ms += ts3.elapsed().as_secs_f64() * 1000.0;
                }
                let (d, wk) = timing(&self.response, mode, self.hvx_workers)?;
                total_dsp_us += d;
                last_workers = wk;
            }
        }
        let rpc_ms = start.elapsed().as_secs_f64() * 1000.;
        let (dsp_us, hvx_workers) = (total_dsp_us, last_workers);
        if self.trace {
            if n_win > 1 {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3} swap_ms={swap_ms:.3}",
                    self.pos, self.hvx_workers,
                );
            } else {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3}",
                    self.pos, self.hvx_workers,
                );
            }
        }
        if self.prof {
            self.dump_prof(count);
        }
        self.pos += count;
        self.poisoned = false;
        Ok(Timing {
            dsp_us,
            rpc_ms,
            hvx_workers,
        })
    }
    /// Evaluate a single decode token and return its greedy argmax token ID
    /// directly from the cDSP (4-byte payload instead of 522 KB logits).
    pub fn forward_argmax(&mut self, id: u32) -> Result<(u32, Timing)> {
        self.forward_argmax_batch(&[id])
    }
    /// Evaluate a batch of tokens (up to `WIDE_BATCH`) and return the greedy
    /// argmax token ID of the final row directly from the cDSP (4-byte payload).
    pub fn forward_argmax_batch(&mut self, ids: &[u32]) -> Result<(u32, Timing)> {
        if self.h == 0
            || self.poisoned
            || ids.is_empty()
            || ids.len() > WIDE_BATCH
            || ids.len() > (self.capacity - self.pos) as usize
            || ids.iter().any(|&i| i >= self.vocab)
        {
            return Err(Error::Contract("invalid DSP argmax request"));
        }
        let count = ids.len() as u32;
        self.ensure_kv_capacity(self.pos + count)?;
        let mode = ARGMAX_LOGITS;
        if self.response.len() != 36 {
            self.response.resize(36, 0);
        }
        let start = Instant::now();
        let mut total_dsp_us = 0u64;
        let mut last_workers = self.hvx_workers;
        let mut swap_ms = 0.0f64;
        let n_win = self.kv_windows.len();
        self.poisoned = true;
        if n_win <= 1 {
            let wire = self.base_wire(mode, false);
            let mut req = [0u8; 20];
            req[0..4].copy_from_slice(&ABI.to_le_bytes());
            req[4..8].copy_from_slice(&wire.to_le_bytes());
            req[8..12].copy_from_slice(&count.to_le_bytes());
            req[12..16].copy_from_slice(&self.pos.to_le_bytes());
            req[16..20].copy_from_slice(&ids[0].to_le_bytes());
            let mut req_vec: Option<Vec<u8>> = None;
            let (ptr, len) = if count == 1 {
                (req.as_ptr(), 20i32)
            } else {
                let mut v = words(&[ABI, wire, count, self.pos]);
                v.extend(words(ids));
                let l = v.len() as i32;
                req_vec = Some(v);
                (req_vec.as_ref().unwrap().as_ptr(), l)
            };
            let rc = unsafe { apx_run(self.h, ptr, len, self.response.as_mut_ptr(), 36) };
            drop(req_vec);
            if rc == 5 {
                return Err(Error::Contract("non-finite DSP output"));
            }
            status("DSP graph run", rc)?;
            let (d, w) = timing(&self.response, mode, self.hvx_workers)?;
            total_dsp_us = d;
            last_workers = w;
        } else {
            let wire = self.base_wire(mode, true);
            let pos = self.pos;
            let mut ack = [0u8; 32];
            for wi in 0..n_win {
                let ts = Instant::now();
                self.activate_kv_window(wi)?;
                if self.async_swap && self.swapper.is_some() {
                    self.prepare_async_prefetch(wi)?;
                }
                swap_ms += ts.elapsed().as_secs_f64() * 1000.0;
                let w = &self.kv_windows[wi];
                let is_last = wi + 1 == n_win;
                let is_pinned = w.pinned;
                let lef = w.layer_end | if is_last { 0x8000_0000 } else { 0 };
                let mut req = words(&[ABI, wire, count, pos]);
                req.extend(words(ids));
                req.extend(words(&[w.op_begin, w.op_end, w.layer_begin, lef]));
                if is_last {
                    let rc = unsafe {
                        apx_run(
                            self.h,
                            req.as_ptr(),
                            req.len() as i32,
                            self.response.as_mut_ptr(),
                            36,
                        )
                    };
                    let ts2 = Instant::now();
                    let sw_res = self.wait_swapper();
                    swap_ms += ts2.elapsed().as_secs_f64() * 1000.0;
                    if rc == 5 {
                        return Err(Error::Contract("non-finite DSP output"));
                    }
                    status("DSP graph run", rc)?;
                    sw_res?;
                    let (d, wk) = timing(&self.response, mode, self.hvx_workers)?;
                    total_dsp_us = total_dsp_us + d;
                    last_workers = wk;
                } else {
                    let rc = unsafe {
                        apx_run(self.h, req.as_ptr(), req.len() as i32, ack.as_mut_ptr(), 32)
                    };
                    let ts2 = Instant::now();
                    let sw_res = self.wait_swapper();
                    swap_ms += ts2.elapsed().as_secs_f64() * 1000.0;
                    status("DSP graph window", rc)?;
                    sw_res?;
                    if self.async_swap && self.swapper.is_some() && !is_pinned {
                        let ts3 = Instant::now();
                        self.detach_kv_window(wi)?;
                        swap_ms += ts3.elapsed().as_secs_f64() * 1000.0;
                    }
                    let (d, wk) = timing(&ack, mode, self.hvx_workers)?;
                    total_dsp_us += d;
                    last_workers = wk;
                }
            }
        }
        let rpc_ms = start.elapsed().as_secs_f64() * 1000.;
        let (dsp_us, hvx_workers) = (total_dsp_us, last_workers);
        let token = u32::from_le_bytes(self.response[32..36].try_into().unwrap());
        if token >= self.vocab {
            return Err(Error::Contract("DSP argmax token out of vocabulary"));
        }
        if self.trace {
            if n_win > 1 {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3} swap_ms={swap_ms:.3} mode=argmax",
                    self.pos, self.hvx_workers,
                );
            } else {
                eprintln!(
                    "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3} mode=argmax",
                    self.pos, self.hvx_workers,
                );
            }
        }
        if self.prof {
            self.dump_prof(count);
        }
        self.pos += count;
        self.poisoned = false;
        Ok((
            token,
            Timing {
                dsp_us,
                rpc_ms,
                hvx_workers,
            },
        ))
    }
    fn dump_prof(&self, tokens: u32) {
        let req = words(&[ABI, PROF_READ, 0, 0]);
        let mut out = [0u8; 224];
        let rc = unsafe {
            apx_run(
                self.h,
                req.as_ptr(),
                req.len() as i32,
                out.as_mut_ptr(),
                out.len() as i32,
            )
        };
        if rc != 0 {
            eprintln!("HTP_PROF read failed rc=0x{:08x}", rc as u32);
            return;
        }
        let u = |i: usize| -> u64 {
            let off = 32 + i * 8;
            u64::from_le_bytes(out[off..off + 8].try_into().unwrap())
        };
        let ms = |i: usize| u(i) as f64 / 1000.0;
        let tot: u64 = (0..11).map(u).sum();
        if tokens == 1 {
            eprintln!(
                "HTP_PROF_DEC tok=1 sum={:.2}ms gather={:.2} rms={:.2} qkv={:.2} attn_o={:.2} ffn_gu={:.2} ffn_down={:.2} rope={:.2} gqa={:.2} swiglu={:.2} add={:.2} lm_head={:.2}",
                tot as f64 / 1000.0,
                ms(0), ms(1), ms(2), ms(3), ms(4), ms(5), ms(6), ms(7), ms(8), ms(9), ms(10),
            );
            return;
        }
        eprintln!(
            "HTP_PROF tok={tokens} w8a8={} sum={:.2}ms gather={:.2} rms={:.2} w8_pack={:.2} w8_pipe={:.2} w8_out={:.2} lin_other={:.2} rope={:.2} gqa={:.2} swiglu={:.2} add={:.2} suffix={:.2} w8_calls={}",
            u32::from(self.w8a8_enabled),
            tot as f64 / 1000.0,
            ms(0), ms(1), ms(2), ms(3), ms(4), ms(5), ms(6), ms(7), ms(8), ms(9), ms(10),
            u(11),
        );
        eprintln!(
            "HTP_PROF_W8 tok={tokens} dma0={:.2} dma_ovl={:.2} hvx_self={:.2} hvx_wait={:.2} hmx_ovl={:.2} hmx_drain={:.2}",
            ms(12), ms(13), ms(14), ms(15), ms(16), ms(17),
        );
        if (18..24).any(|i| u(i) > 0) {
            eprintln!(
                "HTP_PROF_FLASH tok={tokens} prep_q={:.2} dma_wait={:.2} prep_k={:.2} qk0_pv={:.2} soft_pipe={:.2} oacc_out={:.2}",
                ms(18), ms(19), ms(20), ms(21), ms(22), ms(23),
            );
        }
    }
    pub fn shutdown(&mut self) -> Result<()> {
        // SAFETY: join the async swapper before closing cDSP or clearing/unmapping
        // any `Shared` buffer referenced by `SwapShardRef::ptr`.
        if let Some(mut sw) = self.swapper.take() {
            let _ = sw.wait(&mut self.kv_windows);
            sw.stop();
        }
        if self.h != 0 {
            status("DSP close", unsafe { apx_close(self.h) })?;
            self.h = 0;
            self.active_kv_window = None;
            for w in &mut self.kv_windows {
                for (_, shard) in &mut w.shards {
                    let _ = shard.unmap();
                }
            }
            self.kv_windows.clear();
            for (_, shard) in &mut self.kv_pinned_shards {
                let _ = shard.unmap();
            }
            self.kv_pinned_shards.clear();
            self.device.clear();
            LIVE.store(false, Ordering::Release);
        }
        Ok(())
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        if let Err(e) = self.shutdown() {
            eprintln!("{e}; retaining mapped resources until process teardown");
            std::mem::forget(std::mem::take(&mut self.kv_windows));
            std::mem::forget(std::mem::take(&mut self.kv_pinned_shards));
            std::mem::forget(std::mem::take(&mut self.device));
        }
    }
}
fn bind_kv_batch(h: u64, bindings: &[(u32, usize, u32, usize, u32)], label: &str) -> Result<()> {
    if bindings.is_empty() {
        return Ok(());
    }
    let mut req = Vec::with_capacity(4 + bindings.len() * 5);
    req.push(ABI);
    req.push(KV_BIND_BATCH);
    req.push(bindings.len() as u32);
    req.push(0);
    for &(layer, k_shard, k_off, v_shard, v_off) in bindings {
        req.push(layer);
        req.push(k_shard as u32);
        req.push(k_off);
        req.push(v_shard as u32);
        req.push(v_off);
    }
    let req_bytes = words(&req);
    let mut out = [0u8; 32];
    status(label, unsafe {
        apx_run(
            h,
            req_bytes.as_ptr(),
            req_bytes.len() as i32,
            out.as_mut_ptr(),
            32,
        )
    })
}
type KvPlan = (
    Vec<(usize, Shared)>,
    Vec<(u32, usize, u32, usize, u32)>,
    Vec<KvWindow>,
);
fn alloc_layer_range(
    sl0: usize,
    sl1: usize,
    per_layer_total: usize,
    layer_kv_bytes: usize,
    layers_per_shard: usize,
    next_shard_idx: &mut usize,
    uncached: bool,
) -> Result<(Vec<(usize, Shared)>, Vec<(u32, usize, u32, usize, u32)>)> {
    let mut shards = Vec::new();
    let mut bindings = Vec::new();
    let mut sl = sl0;
    while sl < sl1 {
        let sr = (sl + layers_per_shard).min(sl1);
        let n_l = sr - sl;
        let shard_bytes = align(n_l * per_layer_total, 16384);
        if *next_shard_idx >= MAX_SHARD {
            return Err(Error::Contract("exceeded APX_MAX_SHARD for KV cache"));
        }
        let shard = if uncached {
            Shared::new_uncached(shard_bytes)?
        } else {
            Shared::new(shard_bytes)?
        };
        let idx = *next_shard_idx;
        *next_shard_idx += 1;
        for i in 0..n_l {
            let k_off = (i * per_layer_total) as u32;
            let v_off = k_off + layer_kv_bytes as u32;
            bindings.push(((sl + i) as u32, idx, k_off, idx, v_off));
        }
        shards.push((idx, shard));
        sl = sr;
    }
    Ok((shards, bindings))
}
fn compute_kv_layer_start(graph: &Graph) -> Result<Vec<u32>> {
    if graph.capacity <= 512 {
        return Ok(Vec::new());
    }
    let layers = graph.caches as usize;
    let mut layer_start = vec![0u32; layers];
    let mut rope_ops = vec![0usize; layers];
    for (idx, op) in graph.ops.iter().take(graph.output_suffix).enumerate() {
        if let crate::Op::RopeCache { layer, .. } = *op {
            let l = layer as usize;
            if l >= layers {
                return Err(Error::Contract("KV layer index out of bounds"));
            }
            rope_ops[l] = idx;
        }
    }
    layer_start[0] = 0;
    for l in 1..layers {
        let s = rope_ops[l]
            .checked_sub(4)
            .ok_or(Error::Contract("unexpected op tape before RopeCache"))?;
        if s <= rope_ops[l - 1] {
            return Err(Error::Contract("overlapping layer op ranges"));
        }
        layer_start[l] = s as u32;
    }
    Ok(layer_start)
}
fn build_kv_windows_from_meta(
    caches: u32,
    kv_width: u32,
    output_suffix: u32,
    layer_start: &[u32],
    alloc_cap: u32,
    uncached: bool,
    async_swap: bool,
) -> Result<KvPlan> {
    if alloc_cap <= 512 || layer_start.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let layers = caches as usize;
    let layer_kv_bytes = align(
        (alloc_cap as usize)
            .checked_mul(kv_width as usize)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Contract("KV cache size overflow"))?,
        128,
    );
    let per_layer_total = layer_kv_bytes
        .checked_mul(2)
        .ok_or(Error::Contract("KV cache size overflow"))?;
    let total_kv = layers
        .checked_mul(per_layer_total)
        .ok_or(Error::Contract("KV cache size overflow"))?;
    const STATIC_KV_BUDGET: usize = 2048 * 1024 * 1024;
    const PIN_BUDGET: usize = 1792 * 1024 * 1024;
    const SWAP_VA_CAP: usize = 2304 * 1024 * 1024;
    const MAX_KV_SHARD: usize = 256 * 1024 * 1024;
    if per_layer_total > MAX_KV_SHARD {
        return Err(Error::Contract("single-layer KV exceeds 256 MiB shard cap"));
    }
    let layers_per_shard = (MAX_KV_SHARD / per_layer_total).max(1);

    let mut next_shard_idx = KV_SHARD_BASE;
    if total_kv <= STATIC_KV_BUDGET {
        let (shards, bindings) = alloc_layer_range(
            0,
            layers,
            per_layer_total,
            layer_kv_bytes,
            layers_per_shard,
            &mut next_shard_idx,
            uncached,
        )?;
        let win = KvWindow {
            layer_begin: 0,
            layer_end: layers as u32,
            op_begin: 0,
            op_end: output_suffix,
            pinned: false,
            shards,
            bindings,
        };
        return Ok((Vec::new(), Vec::new(), vec![win]));
    }

    // Partial pinning: keep early layers permanently mapped in cDSP VA and
    // rotate only the remaining tail layers in swap windows.
    // With async ping-pong double-buffering (strictly <= 35L on 64K / 18L on 128K):
    //   64K (64 MiB/L): 28 pinned (1792 MiB) + 4 single-shard windows [3,4,3,4] -> peak 35L (2240 MiB).
    //   128K (128 MiB/L): 10 pinned (1280 MiB) + 8 windows [4L each] -> peak 18L (2304 MiB).
    let max_pin = (PIN_BUDGET / per_layer_total).min(layers.saturating_sub(1));
    let default_pin = if total_kv > 4096 * 1024 * 1024 {
        (1280 * 1024 * 1024 / per_layer_total).min(max_pin)
    } else {
        max_pin
    };
    let pinned_layers = match std::env::var_os("APXINF_HTP_PIN_LAYERS") {
        None => default_pin,
        Some(v) if v.is_empty() => default_pin,
        Some(v) => v
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(Error::Contract("invalid APXINF_HTP_PIN_LAYERS"))?
            .min(layers.saturating_sub(1)),
    };
    let rem_layers = layers - pinned_layers;
    let swap_budget = SWAP_VA_CAP
        .saturating_sub(pinned_layers * per_layer_total)
        .max(per_layer_total);
    let max_swap = (swap_budget / per_layer_total).max(1);
    let n_swap = if async_swap {
        // Two swap windows may be mapped concurrently during ping-pong overlap.
        let half = (max_swap / 2).max(1);
        let min_win = if total_kv > 4096 * 1024 * 1024 { 8 } else { 4 };
        ((rem_layers + half - 1) / half)
            .max(min_win)
            .min(rem_layers)
    } else {
        (rem_layers + max_swap - 1) / max_swap
    };
    let base_swap = rem_layers / n_swap;
    let extra = rem_layers % n_swap;

    let mut windows = Vec::with_capacity(usize::from(pinned_layers > 0) + n_swap);
    let mut pinned_shards = Vec::new();
    let mut pinned_bindings = Vec::new();
    if pinned_layers > 0 {
        let (ps, pb) = alloc_layer_range(
            0,
            pinned_layers,
            per_layer_total,
            layer_kv_bytes,
            layers_per_shard,
            &mut next_shard_idx,
            uncached,
        )?;
        pinned_shards = ps;
        pinned_bindings = pb;
        windows.push(KvWindow {
            layer_begin: 0,
            layer_end: pinned_layers as u32,
            op_begin: layer_start[0] as u32,
            op_end: layer_start[pinned_layers] as u32,
            pinned: true,
            shards: Vec::new(),
            bindings: Vec::new(),
        });
    }
    let mut l0 = pinned_layers;
    for wi in 0..n_swap {
        let take = if extra > 0 && extra * 2 <= n_swap {
            // Interleave extra layers across non-adjacent windows so ping-pong
            // overlap pairs stay balanced (e.g. [4,3,4,3] -> max pair 7L, not 8L).
            base_swap + usize::from(wi % 2 == 0 && (wi / 2) < extra)
        } else {
            base_swap + usize::from(wi < extra)
        };
        let l1 = l0 + take;
        let op_begin = layer_start[l0] as u32;
        let op_end = if l1 < layers {
            layer_start[l1]
        } else {
            output_suffix
        };
        let (shards, bindings) = alloc_layer_range(
            l0,
            l1,
            per_layer_total,
            layer_kv_bytes,
            layers_per_shard,
            &mut next_shard_idx,
            uncached,
        )?;
        windows.push(KvWindow {
            layer_begin: l0 as u32,
            layer_end: l1 as u32,
            op_begin,
            op_end,
            pinned: false,
            shards,
            bindings,
        });
        l0 = l1;
    }
    Ok((pinned_shards, pinned_bindings, windows))
}
fn align(n: usize, to: usize) -> usize {
    (n + to - 1) & !(to - 1)
}
fn words(w: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() * 4);
    for &i in w {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}
fn timing(out: &[u8], mode: u32, requested_workers: u32) -> Result<(u64, u32)> {
    if out.len() < 32 {
        return Err(Error::Contract("short DSP response"));
    }
    let u32 = |off| u32::from_le_bytes(out[off..off + 4].try_into().unwrap());
    let u64 = |off| u64::from_le_bytes(out[off..off + 8].try_into().unwrap());
    let wire = u32(12);
    let workers = wire >> WORKER_SHIFT;
    if [u32(0), u32(4), u32(8), wire & ((1 << WORKER_SHIFT) - 1)] != [0x41505847, ABI, 79, mode]
        || workers > requested_workers
        || (workers == 0) != (requested_workers == 0)
    {
        return Err(Error::Contract("invalid v79 response ABI"));
    }
    let elapsed = u64(24)
        .checked_sub(u64(16))
        .filter(|&t| requested_workers == 0 || t > 0)
        .ok_or(Error::Contract("invalid DSP time interval"))?;
    Ok((elapsed, workers))
}
