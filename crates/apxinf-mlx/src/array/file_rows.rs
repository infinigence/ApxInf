//! Gather rows from immutable files into fresh, contiguous Metal arrays.

use super::{check, count, dims, error, ffi, Array, MlxDType, Stream};
use apxinf_core::{Error, Result};
use std::{ffi::CString, os::unix::ffi::OsStrExt, path::PathBuf, ptr};

/// One row-major tensor in a file. The first dimension is the number of rows.
#[derive(Clone, Debug)]
pub struct FileRows {
    pub file: usize,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub dtype: MlxDType,
}

/// Thread-bound, read-only file handles. Files must stay unchanged until drop.
pub struct MetalFiles {
    stream: Stream,
    raw: ffi::Handle,
    lengths: Vec<usize>,
}

impl Drop for MetalFiles {
    fn drop(&mut self) {
        // SAFETY: this is the only owner. No read outlives its call.
        unsafe { ffi::apx_mlx_files_free(self.raw) }
    }
}

const LOADS: usize = 64;
const BUFFERS: usize = 8;

fn submit_groups(
    reads: &mut [ffi::FileRead],
    mut submit: impl FnMut(&[ffi::FileBatch]) -> Result<()>,
) -> Result<()> {
    reads.sort_unstable_by_key(|r| (r.file, r.source_offset));
    for group in reads.chunks(BUFFERS * LOADS) {
        let batches: Vec<_> = group
            .chunks(LOADS)
            .map(|chunk| ffi::FileBatch {
                reads: chunk.as_ptr(),
                count: chunk.len(),
            })
            .collect();
        submit(&batches)?;
    }
    Ok(())
}

impl FileRows {
    fn checked_stride(&self, lengths: &[usize], rows: &[u32]) -> Result<usize> {
        let &length = lengths
            .get(self.file)
            .ok_or(Error::Contract("unknown file"))?;
        if self.shape.is_empty()
            || self.shape.len() > 32
            || self.shape.contains(&0)
            || self.dtype == MlxDType::Bool
            || rows.is_empty()
            || rows.iter().any(|&row| row as usize >= self.shape[0])
        {
            return Err(Error::Contract("invalid file row shape, dtype or index"));
        }
        dims(&self.shape)?;
        let stride = count(&self.shape[1..])?
            .checked_mul(self.dtype.size_in_bytes())
            .ok_or(Error::Contract("file row size overflow"))?;
        if self.offset > length || self.shape[0] > (length - self.offset) / stride {
            return Err(Error::Contract("row tensor exceeds file length"));
        }
        Ok(stride)
    }
}

impl MetalFiles {
    /// Open every input once. File indices correspond to the order of paths.
    pub fn open(stream: &Stream, paths: &[PathBuf]) -> Result<Self> {
        if stream.metal_index() != Some(0) || paths.is_empty() {
            return Err(Error::Contract(
                "Metal I/O needs Metal device 0 and input files",
            ));
        }
        let mut lengths = Vec::with_capacity(paths.len());
        let mut names = Vec::with_capacity(paths.len());
        for path in paths {
            let metadata = path.metadata()?;
            if !metadata.is_file() {
                return Err(Error::Contract("Metal I/O requires regular files"));
            }
            lengths.push(metadata.len() as usize);
            names.push(
                CString::new(path.as_os_str().as_bytes()).map_err(|_| error("NUL in file path"))?,
            );
        }
        let paths: Vec<_> = names.iter().map(|s| s.as_ptr()).collect();
        let mut raw = ptr::null_mut();
        // SAFETY: all path strings are live through the synchronous open.
        check(unsafe { ffi::apx_mlx_files_open(paths.as_ptr(), paths.len(), &mut raw) })?;
        Ok(Self {
            stream: stream.clone(),
            raw,
            lengths,
        })
    }

    /// Read the same leading-axis indices from each tensor. Output rows preserve
    /// order and duplicates. Each output must occupy more than 256 bytes.
    pub fn read_rows(&self, tensors: &[FileRows], rows: &[u32]) -> Result<Vec<Array>> {
        if tensors.is_empty() {
            return Err(Error::Contract("no file tensors requested"));
        }
        let mut arrays = Vec::with_capacity(tensors.len());
        let mut reads = Vec::new();
        for tensor in tensors {
            let stride = tensor.checked_stride(&self.lengths, rows)?;
            let bytes = stride
                .checked_mul(rows.len())
                .ok_or(Error::Contract("gather size overflow"))?;
            let mut shape = dims(&tensor.shape)?;
            shape[0] = i32::try_from(rows.len()).map_err(|_| error("too many rows"))?;
            let mut raw = ptr::null_mut();
            let mut buffer = ptr::null_mut();
            // SAFETY: the fresh array and its uninitialized buffer never escape
            // this function before every byte has been filled. Array::own only
            // queries shape and dtype. No prior MLX operation aliases this array.
            unsafe {
                check(ffi::apx_mlx_io_alloc(
                    shape.as_ptr(),
                    shape.len(),
                    tensor.dtype as i32,
                    bytes,
                    &mut raw,
                    &mut buffer,
                ))?;
                arrays.push(Array::own(self.stream.clone(), raw)?);
            }
            for (dest, &row) in rows.iter().enumerate() {
                reads.push(ffi::FileRead {
                    file: tensor.file,
                    source_offset: tensor.offset + row as usize * stride,
                    dest_offset: dest * stride,
                    bytes: stride,
                    buffer,
                });
            }
        }
        submit_groups(&mut reads, |group| {
            // SAFETY: all destinations are disjoint and remain owned by arrays.
            // Group pointers borrow the live, sorted reads slice for this call.
            // The bridge drains all submitted commands on both success and error.
            check(unsafe { ffi::apx_mlx_files_read(self.raw, group.as_ptr(), group.len()) })
        })?;
        Ok(arrays)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranges(n: usize) -> Vec<ffi::FileRead> {
        (0..n)
            .map(|i| ffi::FileRead {
                file: i % 3,
                source_offset: (n - i) * 512,
                dest_offset: i * 512,
                bytes: 512,
                buffer: ptr::null_mut(),
            })
            .collect()
    }

    #[test]
    fn file_rows_respect_both_limits_and_keep_destinations() -> Result<()> {
        for n in [1, 8 * 4, 8 * 6, 64, 65, 88, 511, 512, 513, 384 * 6] {
            let mut reads = ranges(n);
            let mut groups = Vec::new();
            submit_groups(&mut reads, |group| {
                assert!((1..=8).contains(&group.len()));
                assert!(group.iter().all(|b| (1..=64).contains(&b.count)));
                groups.push(group.iter().map(|b| b.count).collect::<Vec<_>>());
                Ok(())
            })?;
            assert_eq!(groups.len(), n.div_ceil(512));
            assert_eq!(groups.iter().flatten().sum::<usize>(), n);
            if n == 88 {
                assert_eq!(groups, [vec![64, 24]]);
            }
            assert!(reads
                .windows(2)
                .all(|w| (w[0].file, w[0].source_offset) <= (w[1].file, w[1].source_offset)));
            for r in reads {
                assert_eq!(r.dest_offset + r.source_offset, n * 512);
                assert_eq!(r.file, r.dest_offset / 512 % 3);
            }
        }
        Ok(())
    }

    #[test]
    fn file_rows_abort_before_next_group_on_error() {
        let mut calls = 0;
        assert!(submit_groups(&mut ranges(1025), |_| {
            calls += 1;
            Err(Error::Contract("test read failure"))
        })
        .is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn file_rows_check_bounds_before_allocation() {
        let mut x = FileRows {
            file: 1,
            offset: 9,
            shape: vec![4, 32, 2],
            dtype: MlxDType::U32,
        };
        assert_eq!(x.checked_stride(&[0, 1033], &[3, 0, 3]).unwrap(), 256);
        assert!(x.checked_stride(&[0], &[0]).is_err());
        assert!(x.checked_stride(&[0, 1032], &[0]).is_err());
        assert!(x.checked_stride(&[0, 1033], &[4]).is_err());
        assert!(x.checked_stride(&[0, 1033], &[]).is_err());
        x.offset = usize::MAX;
        assert!(x.checked_stride(&[0, 1033], &[0]).is_err());
        x.shape = vec![1, i32::MAX as usize, i32::MAX as usize, 256];
        assert!(x.checked_stride(&[0, usize::MAX], &[0]).is_err());
    }

    #[test]
    #[ignore = "requires Apple Silicon and a Metal I/O volume"]
    fn file_rows_read_preserves_order_across_command_groups() -> Result<()> {
        let path = std::env::temp_dir().join(format!("apxinf-rows-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Cleanup(path.clone());
        use std::io::Write;
        file.write_all(&[0; 512])?;
        for row in 0..3 {
            file.write_all(&[row; 512])?;
        }
        file.sync_all()?;
        let files = MetalFiles::open(&Stream::metal(0)?, &[path])?;
        let x = FileRows {
            file: 0,
            offset: 512,
            shape: vec![3, 512],
            dtype: MlxDType::U8,
        };
        for n in [1, 64, 65, 88, 512, 513] {
            let ids: Vec<_> = (0..n).map(|i| 2 - (i % 3) as u32).collect();
            let arrays = files.read_rows(std::slice::from_ref(&x), &ids)?;
            assert_eq!(arrays[0].shape(), &[n, 512]);
            let expected: Vec<_> = ids.into_iter().flat_map(|i| [i as u8; 512]).collect();
            assert_eq!(arrays[0].to_bytes()?, expected);
        }
        Ok(())
    }
}
