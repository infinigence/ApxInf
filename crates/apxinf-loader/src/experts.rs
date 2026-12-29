//! Bounded, per-layer residency for streamed mixture-of-experts weights.
//!
//! The caller owns the slot buffers and the execution stream. This module only
//! maps already selected expert IDs to slots and loads their bytes on misses.

use crate::MappedFile;
use rayon::prelude::*;
use std::io::{Error, ErrorKind, Result};

/// A wide verification step is still decode, even when it touches many experts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// One previously absent expert and its exclusive destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fill {
    pub expert: usize,
    pub slot: usize,
}

#[derive(Default)]
struct Usage {
    recent: f64,
    sustained: f64,
    last: u64,
    slot: Option<usize>,
}

impl Usage {
    // Keep both histories across eviction. A short burst should decay faster
    // than the evidence of repeated reuse over many verification steps.
    fn decayed(&self, step: u64) -> (f64, f64) {
        let age = (step - self.last) as f64;
        (
            self.recent * (-age / 8.0).exp2(),
            self.sustained * (-age / 64.0).exp2(),
        )
    }

    fn score(&self, step: u64) -> f64 {
        let (recent, sustained) = self.decayed(step);
        recent + sustained * 0.18
    }
}

/// An opt-in cache for one immutable set of expert weights in one layer.
/// Recreate it if the backing weights or slot buffers change.
pub struct ExpertSlots {
    usage: Vec<Usage>,
    // Oldest first, to break ties in the decayed scores.
    resident: Vec<usize>,
    free: Vec<usize>,
    step: u64,
    batch_limit: usize,
}

impl ExpertSlots {
    /// Bound resident experts by capacity and each fill by the number of misses.
    pub fn new(experts: usize, capacity: usize, batch_limit: usize) -> Result<Self> {
        if capacity == 0 || capacity > experts || batch_limit == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid expert cache geometry",
            ));
        }
        Ok(Self {
            usage: (0..experts).map(|_| Usage::default()).collect(),
            resident: Vec::with_capacity(capacity),
            free: (0..capacity).collect(),
            step: 0,
            batch_limit,
        })
    }

    /// Return one slot per input ID, preserving order and repeats. Slots are
    /// valid until the next call. The fill callback must drain previous device
    /// consumers before writing and finish all writes and checks before returning.
    /// A failed fill invalidates every destination of this request, even if an
    /// earlier chunk succeeded. Existing hits remain usable on retry.
    pub fn ensure(
        &mut self,
        ids: &[usize],
        phase: Phase,
        mut fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<Vec<usize>> {
        let capacity = self.free.len() + self.resident.len();
        let mut needed = Vec::with_capacity(ids.len().min(capacity));
        for &id in ids {
            if id >= self.usage.len() {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("unknown expert {id}"),
                ));
            }
            if !needed.contains(&id) {
                if needed.len() == capacity {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "expert working set exceeds slot capacity",
                    ));
                }
                needed.push(id);
            }
        }
        if needed.is_empty() {
            return Ok(Vec::new());
        }

        self.step += 1;
        let weight = if phase == Phase::Prefill && needed.len() > self.batch_limit {
            0.125
        } else {
            1.0
        };
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for id in needed {
            let usage = &mut self.usage[id];
            let (recent, sustained) = usage.decayed(self.step);
            usage.recent = recent + weight;
            usage.sustained = sustained + weight;
            usage.last = self.step;
            if usage.slot.is_some() {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }

        // Remove hits from the victim pool before selecting even the first
        // victim. A hit at the end of the route must survive earlier misses.
        self.resident.retain(|&id| self.usage[id].last != self.step);
        let evict = misses.len().saturating_sub(self.free.len());
        if evict > 0 {
            let mut candidates: Vec<_> = self
                .resident
                .iter()
                .map(|&id| (id, self.usage[id].score(self.step)))
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            let victims = candidates[..evict]
                .iter()
                .rev()
                .map(|&(id, _)| self.usage[id].slot.take().unwrap());
            self.free.splice(..0, victims);
            self.resident.retain(|&id| self.usage[id].slot.is_some());
        }
        self.resident.extend(hits);

        // Leave destinations on the free list until the entire fill commits.
        let writes: Vec<_> = misses
            .into_iter()
            .zip(self.free.iter().rev())
            .map(|(expert, &slot)| Fill { expert, slot })
            .collect();
        for chunk in writes.chunks(self.batch_limit) {
            fill(chunk)?;
        }
        self.free.truncate(self.free.len() - writes.len());
        for Fill { expert, slot } in writes {
            self.usage[expert].slot = Some(slot);
            self.resident.push(expert);
        }
        Ok(ids.iter().map(|&id| self.usage[id].slot.unwrap()).collect())
    }
}

/// One weight or scale slice from the caller's checked checkpoint index.
/// The destination length is the exact size of the slice.
pub struct ExpertSlice<'a> {
    pub source: &'a MappedFile,
    pub offset: usize,
    pub crc32: u32,
    pub destination: &'a mut [u8],
}

/// Read disjoint slices into slot buffers in parallel. The caller must discard
/// all destinations on error. CRC checks cover each complete, unpadded slice.
pub fn read_checked(slices: &mut [ExpertSlice<'_>]) -> Result<()> {
    for slice in slices.iter() {
        let end = slice.offset.checked_add(slice.destination.len());
        if slice.destination.is_empty()
            || !matches!(end, Some(n) if n <= slice.source.as_ref().len())
        {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid expert slice"));
        }
    }
    slices.par_iter_mut().try_for_each(|slice| {
        let end = slice.offset + slice.destination.len();
        let bytes = &slice.source.as_ref()[slice.offset..end];
        if crc32fast::hash(bytes) != slice.crc32 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("CRC mismatch at expert offset {}", slice.offset),
            ));
        }
        slice.destination.copy_from_slice(bytes);
        Ok(())
    })
}
