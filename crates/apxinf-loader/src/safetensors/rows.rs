//! Direct row reads from a single named tensor.

use super::{is_index, parse_dtype, read_index, resolve_checkpoint, TensorInfo};
use apxinf_core::DType;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

/// An open tensor in a single file or an indexed checkpoint.
///
/// Only the selected shard and tensor are checked. Rows span the first axis.
/// Reads preserve the original little-endian bytes and dtype. The caller owns
/// the staging buffer and controls its size. Keep the checkpoint immutable.
pub struct TensorRows {
    file: File,
    shape: Vec<usize>,
    dtype: DType,
    offset: u64,
    stride: usize,
}

impl TensorRows {
    /// Resolve a directory, index or explicit file. Read only the metadata.
    pub fn open(path: &Path, name: &str) -> Result<Self, String> {
        let path = resolve_checkpoint(path)?;
        let shard = if is_index(&path) {
            let (index, _) = read_index(&path)?;
            let relative = index
                .weight_map
                .get(name)
                .ok_or_else(|| format!("no index entry for '{name}'"))?;
            path.with_file_name(relative)
        } else {
            path
        };
        let mut file = File::open(&shard).map_err(|e| format!("open {}: {e}", shard.display()))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)
            .map_err(|e| format!("header length: {e}"))?;
        let len = u64::from_le_bytes(prefix);
        if !(2..=100_000_000).contains(&len) || len > file_len.saturating_sub(8) {
            return Err(format!(
                "invalid header length {len} for '{}'",
                shard.display()
            ));
        }
        let mut bytes = vec![0; len as usize];
        file.read_exact(&mut bytes)
            .map_err(|e| format!("header: {e}"))?;
        let mut header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid header: {e}"))?;
        header.remove("__metadata__");
        let entry = header
            .remove(name)
            .ok_or_else(|| format!("missing tensor '{name}' in {}", shard.display()))?;
        let info: TensorInfo =
            serde_json::from_value(entry).map_err(|e| format!("tensor '{name}': {e}"))?;
        let dtype = parse_dtype(&info.dtype)
            .ok_or_else(|| format!("unsupported dtype '{}' for '{name}'", info.dtype))?;
        let invalid = || format!("invalid row layout for tensor '{name}'");
        let Some((&rows, tail)) = info.shape.split_first() else {
            return Err(invalid());
        };
        let stride = tail
            .iter()
            .try_fold(dtype.size_in_bytes(), |n, d| n.checked_mul(*d))
            .ok_or_else(invalid)?;
        let [start, end] = info.data_offsets;
        if rows == 0
            || stride == 0
            || start >= end
            || end as u64 > file_len - 8 - len
            || rows.checked_mul(stride) != Some(end - start)
        {
            return Err(invalid());
        }
        Ok(Self {
            file,
            shape: info.shape,
            dtype,
            offset: 8 + len + start as u64,
            stride,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn row_bytes(&self) -> usize {
        self.stride
    }

    /// Fill an exact-size buffer from a nonempty, contiguous row range.
    /// Discard its contents if the read fails.
    pub fn read_into(&mut self, range: Range<usize>, buffer: &mut [u8]) -> Result<(), String> {
        if range.is_empty()
            || range.end > self.shape[0]
            || buffer.len() != range.len() * self.stride
        {
            return Err(format!(
                "invalid row range {range:?} or buffer size {}",
                buffer.len()
            ));
        }
        // The entire span was checked at open, including the row product.
        let offset = self.offset + (range.start * self.stride) as u64;
        self.file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.read_exact(buffer))
            .map_err(|e| format!("read rows {range:?}: {e}"))
    }
}
