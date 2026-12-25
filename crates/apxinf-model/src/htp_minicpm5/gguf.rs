//! Bounded GGUF directory reader. Only tensor spans are retained; no weight copy.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, BufReader, Read, Seek},
    path::Path,
};

pub(super) const F32: u32 = 0;
pub(super) const Q4_K: u32 = 12;
pub(super) const Q6_K: u32 = 14;
#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub(super) cols: u32,
    pub(super) rows: u32,
    pub(super) kind: u32,
    pub(super) offset: u64,
    pub(super) bytes: u32,
}
#[derive(Debug)]
enum Value {
    Uint(u32),
    Float(f32),
    Text(String),
    Ignored,
}
pub(super) struct Checkpoint {
    pub(super) file: File,
    tensor: BTreeMap<String, Span>,
    meta: BTreeMap<String, Value>,
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn take<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn u32(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(take(r)?))
}
fn u64(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(take(r)?))
}
fn text(r: &mut impl Read) -> io::Result<String> {
    let n = u64(r)?;
    if n > 4 * 1024 * 1024 {
        return Err(invalid("oversize GGUF string"));
    }
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|_| invalid("invalid metadata UTF-8"))
}
fn skip(r: &mut impl BufRead, mut n: u64) -> io::Result<()> {
    if n > 32 * 1024 * 1024 {
        return Err(invalid("oversize GGUF metadata"));
    }
    while n != 0 {
        let avail = r.fill_buf()?.len();
        if avail == 0 {
            return Err(invalid("truncated GGUF metadata"));
        }
        let take = avail.min(n as usize);
        r.consume(take);
        n -= take as u64;
    }
    Ok(())
}
fn width(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}
fn value(r: &mut impl BufRead, ty: u32) -> io::Result<Value> {
    Ok(match ty {
        4 => Value::Uint(u32(r)?),
        6 => Value::Float(f32::from_bits(u32(r)?)),
        8 => Value::Text(text(r)?),
        9 => {
            let t = u32(r)?;
            let n = u64(r)?;
            if n > 1_000_000 {
                return Err(invalid("oversize GGUF array"));
            }
            if let Some(w) = width(t) {
                skip(r, w * n)?;
            } else if t == 8 {
                for _ in 0..n {
                    let len = u64(r)?;
                    skip(r, len)?;
                }
            } else {
                return Err(invalid("unsupported GGUF array type"));
            }
            Value::Ignored
        }
        t => {
            skip(
                r,
                width(t).ok_or_else(|| invalid("unsupported GGUF metadata type"))?,
            )?;
            Value::Ignored
        }
    })
}
pub(super) fn row_bytes(cols: u32, kind: u32) -> Option<u32> {
    match kind {
        F32 => cols.checked_mul(4),
        Q4_K if cols % 256 == 0 => (cols / 256).checked_mul(144),
        Q6_K if cols % 256 == 0 => (cols / 256).checked_mul(210),
        _ => None,
    }
}
impl Checkpoint {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut r = BufReader::new(file);
        if &take::<4>(&mut r)? != b"GGUF" || u32(&mut r)? != 3 {
            return Err(invalid("expected GGUF v3"));
        }
        let n = u64(&mut r)?;
        let k = u64(&mut r)?;
        if !(1..=512).contains(&n) || k > 256 {
            return Err(invalid("unexpected GGUF directory count"));
        }
        let mut meta = BTreeMap::new();
        for _ in 0..k {
            let key = text(&mut r)?;
            let ty = u32(&mut r)?;
            if meta.insert(key, value(&mut r, ty)?).is_some() {
                return Err(invalid("duplicate GGUF metadata"));
            }
        }
        let align = match meta.get("general.alignment") {
            Some(Value::Uint(x)) => u64::from(*x),
            None => 32,
            _ => return Err(invalid("bad GGUF alignment type")),
        };
        if !align.is_power_of_two() || !(4..=4096).contains(&align) {
            return Err(invalid("bad GGUF alignment"));
        }
        let mut tensor = BTreeMap::new();
        for _ in 0..n {
            let key = text(&mut r)?;
            let rank = u32(&mut r)?;
            if !(1..=2).contains(&rank) {
                return Err(invalid(format!("unsupported tensor rank: {key}")));
            }
            let cols = u32::try_from(u64(&mut r)?).map_err(|_| invalid("column overflow"))?;
            let rows = if rank == 1 {
                1
            } else {
                u32::try_from(u64(&mut r)?).map_err(|_| invalid("row overflow"))?
            };
            let kind = u32(&mut r)?;
            let offset = u64(&mut r)?;
            let bytes = row_bytes(cols, kind)
                .and_then(|b| b.checked_mul(rows))
                .filter(|&b| b != 0)
                .ok_or_else(|| invalid(format!("unsupported shape/dtype {key} kind={kind}")))?;
            if offset % align != 0
                || tensor
                    .insert(
                        key,
                        Span {
                            cols,
                            rows,
                            kind,
                            offset,
                            bytes,
                        },
                    )
                    .is_some()
            {
                return Err(invalid("misaligned or duplicate tensor"));
            }
        }
        let base = (r
            .stream_position()?
            .checked_add(align - 1)
            .ok_or_else(|| invalid("GGUF cursor overflow"))?)
            & !(align - 1);
        let mut ranges = Vec::new();
        for span in tensor.values_mut() {
            span.offset = span
                .offset
                .checked_add(base)
                .ok_or_else(|| invalid("GGUF offset overflow"))?;
            let end = span
                .offset
                .checked_add(u64::from(span.bytes))
                .filter(|x| *x <= len)
                .ok_or_else(|| invalid("GGUF tensor extends past EOF"))?;
            ranges.push((span.offset, end));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|x| x[1].0 < x[0].1) {
            return Err(invalid("overlapping GGUF tensors"));
        }
        Ok(Self {
            file: r.into_inner(),
            tensor,
            meta,
        })
    }
    pub(super) fn require_u32(&self, key: &str, expected: u32) -> io::Result<()> {
        if matches!(self.meta.get(key),Some(Value::Uint(n)) if *n==expected) {
            Ok(())
        } else {
            Err(invalid(format!("invalid {key}; expected {expected}")))
        }
    }
    pub(super) fn require_f32(&self, key: &str, expected: f32) -> io::Result<()> {
        if matches!(self.meta.get(key),Some(Value::Float(n)) if n.to_bits()==expected.to_bits()) {
            Ok(())
        } else {
            Err(invalid(format!("invalid {key}; expected {expected}")))
        }
    }
    pub(super) fn require_text(&self, key: &str, expected: &str) -> io::Result<()> {
        if matches!(self.meta.get(key),Some(Value::Text(s)) if s==expected) {
            Ok(())
        } else {
            Err(invalid(format!("invalid {key}; expected {expected}")))
        }
    }
    pub(super) fn weight(
        &self,
        key: &str,
        cols: u32,
        rows: u32,
        kinds: &[u32],
    ) -> io::Result<Span> {
        self.tensor
            .get(key)
            .copied()
            .filter(|s| s.cols == cols && s.rows == rows && kinds.contains(&s.kind))
            .ok_or_else(|| invalid(format!("missing or incompatible tensor {key}")))
    }
    pub(super) fn count(&self) -> usize {
        self.tensor.len()
    }
    pub(super) fn find_unknown(&self, known: &std::collections::BTreeSet<u64>) -> Option<&str> {
        self.tensor
            .iter()
            .find(|(_, s)| !known.contains(&s.offset))
            .map(|(k, _)| k.as_str())
    }
}
