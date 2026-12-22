//! FastRPC session, shared mappings and synchronization.
use crate::{
    plan::{
        f16_value, q4_min, q4_scale, tile_bytes, tile_convert_chunk, tile_span_bytes, ABI,
        FUSE_GATE_UP_ENABLE_SHIFT, FUSE_UP_ENABLE_SHIFT, GQA_DISABLE_SHIFT, HMX_DISABLE_SHIFT,
        MAX_HVX_WORKERS, NO_LOGITS, WORKER_SHIFT,
    },
    Graph, WeightKind, WeightSpan, MAX_BATCH, WIDE_BATCH,
};
use apxinf_core::{DType, Error, Result, Tensor};
use std::{
    ffi::{c_char, c_void, CString},
    fs::File,
    io::{Read, Seek, SeekFrom},
    marker::PhantomData,
    ptr::NonNull,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

extern "C" {
    fn apx_open(module: *const c_char, out: *mut u64) -> i32;
    fn apx_close(h: u64) -> i32;
    fn apx_alloc(n: i32) -> *mut c_void;
    fn apx_free(p: *mut c_void);
    fn apx_fd(p: *mut c_void) -> i32;
    fn apx_sync(fd: i32, end: i32) -> i32;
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
    if span.tile {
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
struct Shared {
    p: NonNull<c_void>,
    len: i32,
    fd: i32,
    mapped: bool,
}
impl Shared {
    fn new(n: usize) -> Result<Self> {
        let len = i32::try_from(n).map_err(|_| Error::Contract("HTP allocation exceeds ABI"))?;
        let p = NonNull::new(unsafe { apx_alloc(len) })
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
        status("fastrpc_mmap", unsafe {
            apx_map(self.fd, self.p.as_ptr(), self.len)
        })?;
        self.mapped = true;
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

// The DSP skeleton owns a single graph. Prevent concurrent opens even when
// independent callers construct their thread-affine runtimes on different threads.
static LIVE: AtomicBool = AtomicBool::new(false);

pub struct Runtime {
    h: u64,
    device: Vec<Shared>,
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
    trace: bool,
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
            None => false,
            Some(value) if value == "0" => false,
            Some(value) if value == "1" => true,
            Some(_) => return Err(Error::Contract("APXINF_HTP_FUSE_GATE_UP must be 0 or 1")),
        };
        let trace = std::env::var_os("APXINF_HTP_TRACE").as_deref() == Some("1".as_ref());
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
            trace,
            _thread: PhantomData,
        })
    }
    fn attach(&mut self, mut b: Shared) -> Result<usize> {
        let idx = self.device.len();
        if idx >= 64 {
            return Err(Error::Contract("too many checkpoints shards"));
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
    pub fn load(mut file: File, graph: &Graph, module: &str) -> Result<Self> {
        let blob = graph.encode(file.metadata()?.len())?;
        let mut r = Self::open(module, graph.capacity, graph.vocab)?;
        status("DSP prepare", unsafe {
            apx_prepare(r.h, blob.as_ptr(), blob.len() as i32)
        })?;
        let mut batch = Vec::new();
        let mut bytes = 0;
        for (i, &span) in graph.weights.iter().enumerate() {
            let offset = align(bytes, 128);
            let span_len = stored_bytes(&span)?;
            if !batch.is_empty() && offset + span_len > 64 * 1024 * 1024 {
                r.upload(&mut file, &batch, bytes)?;
                batch.clear();
                bytes = 0;
            }
            let offset = align(bytes, 128);
            bytes = offset + span_len;
            batch.push((i, span, offset));
        }
        if !batch.is_empty() {
            r.upload(&mut file, &batch, bytes)?;
        }
        Ok(r)
    }
    fn upload(
        &mut self,
        file: &mut File,
        batch: &[(usize, WeightSpan, usize)],
        n: usize,
    ) -> Result<()> {
        let n = align(n, 16384);
        let mut b = Shared::new(n)?;
        let mut sentinels = Vec::new();
        b.init(|dst| {
            for &(_, span, offset) in batch {
                file.seek(SeekFrom::Start(span.offset))?;
                let span_len = stored_bytes(&span)?;
                let w = &mut dst[offset..offset + span_len];
                if span.tile {
                    let (raw_rb, tb) = match span.kind {
                        WeightKind::Q4K => ((span.cols / 256) as usize * 144, tile_bytes(span.kind, span.cols).unwrap()),
                        WeightKind::Q6K => ((span.cols / 256) as usize * 210, tile_bytes(span.kind, span.cols).unwrap()),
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
                            tile_convert_chunk(span.kind, span.cols, src, &mut w[dst_off..dst_off + tb]);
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
            Ok(())
        })?;
        let idx = self.attach(b)?;
        // Verify first/last bytes of each physical shard after cache transfer.
        for &(off, value) in [sentinels.first().unwrap(), sentinels.last().unwrap()] {
            if self.probe_byte(idx, off)? != value {
                return Err(Error::Other(format!(
                    "shard {idx} verification mismatch at {off}"
                )));
            }
        }
        for &(i, _, off) in batch {
            status("DSP weight bind", unsafe {
                apx_bind(self.h, i as i32, idx as i32, off as i32)
            })?;
        }
        Ok(())
    }
    pub fn reset(&mut self) -> Result<()> {
        if self.poisoned || self.h == 0 {
            return Err(Error::Contract("cannot reset a failed runtime"));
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
    pub fn forward(&mut self, ids: &[u32], all: bool) -> Result<(Tensor, Timing)> {
        // Full-logits responses keep the 64-row transport cap; last-row
        // requests (prefill) may use the 128-token wide batch.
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
        let mode = u32::from(all);
        let wire = mode
            | (self.hvx_workers << WORKER_SHIFT)
            | (u32::from(!self.hmx_enabled) << HMX_DISABLE_SHIFT)
            | (u32::from(!self.hmx_gqa_enabled) << GQA_DISABLE_SHIFT)
            | (u32::from(self.fuse_up_enabled) << FUSE_UP_ENABLE_SHIFT)
            | (u32::from(self.fuse_gate_up_enabled) << FUSE_GATE_UP_ENABLE_SHIFT);
        let mut req = words(&[ABI, wire, count, self.pos]);
        req.extend(words(ids));
        let rows = if all { ids.len() } else { 1 };
        let nbytes = 32 + 4 * self.vocab as usize * rows;
        if self.response.len() != nbytes {
            self.response.resize(nbytes, 0);
        }
        let start = Instant::now();
        self.poisoned = true;
        status("DSP graph run", unsafe {
            apx_run(
                self.h,
                req.as_ptr(),
                req.len() as i32,
                self.response.as_mut_ptr(),
                self.response.len() as i32,
            )
        })?;
        let rpc_ms = start.elapsed().as_secs_f64() * 1000.;
        let (dsp_us, hvx_workers) = timing(&self.response, mode, self.hvx_workers)?;
        // DSP logits are native little-endian F32; the ABI response buffer
        // already has the exact Tensor layout, so reuse it instead of a copy.
        #[cfg(target_endian = "little")]
        let out = {
            let bytes = &self.response[32..];
            let all_finite = bytes.chunks_exact(4).all(|b| {
                let x = f32::from_le_bytes(b.try_into().unwrap());
                x.is_finite()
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
            eprintln!(
                "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3}",
                self.pos, self.hvx_workers,
            );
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
        let mode = NO_LOGITS;
        let wire = mode
            | (self.hvx_workers << WORKER_SHIFT)
            | (u32::from(!self.hmx_enabled) << HMX_DISABLE_SHIFT)
            | (u32::from(!self.hmx_gqa_enabled) << GQA_DISABLE_SHIFT)
            | (u32::from(self.fuse_up_enabled) << FUSE_UP_ENABLE_SHIFT)
            | (u32::from(self.fuse_gate_up_enabled) << FUSE_GATE_UP_ENABLE_SHIFT);
        let mut req = words(&[ABI, wire, count, self.pos]);
        req.extend(words(ids));
        if self.response.len() != 32 {
            self.response.resize(32, 0);
        }
        let start = Instant::now();
        self.poisoned = true;
        status("DSP graph run", unsafe {
            apx_run(
                self.h,
                req.as_ptr(),
                req.len() as i32,
                self.response.as_mut_ptr(),
                self.response.len() as i32,
            )
        })?;
        let rpc_ms = start.elapsed().as_secs_f64() * 1000.;
        let (dsp_us, hvx_workers) = timing(&self.response, mode, self.hvx_workers)?;
        if self.trace {
            eprintln!(
                "HTP_TRACE pos={} tokens={count} workers={hvx_workers}/{} dsp_us={dsp_us} rpc_ms={rpc_ms:.3}",
                self.pos, self.hvx_workers,
            );
        }
        self.pos += count;
        self.poisoned = false;
        Ok(Timing {
            dsp_us,
            rpc_ms,
            hvx_workers,
        })
    }
    pub fn shutdown(&mut self) -> Result<()> {
        if self.h != 0 {
            status("DSP close", unsafe { apx_close(self.h) })?;
            self.h = 0;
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
            std::mem::forget(std::mem::take(&mut self.device));
        }
    }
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
