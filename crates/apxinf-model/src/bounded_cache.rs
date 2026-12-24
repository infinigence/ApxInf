//! Payload-neutral, entry/byte-bounded LRU policy for model-owned caches.
//!
//! Extracted from Final's Qwen visual-result cache. A family defines keys,
//! payloads and retained byte cost; this module never interprets tensors,
//! checkpoints or devices. The owner must partition incompatible models and
//! order device work before releasing entries. Bytes measure retained payload,
//! not temporary allocations or clones held by an in-flight request.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLimits {
    pub max_entries: usize,
    pub max_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheInfo {
    pub entries: usize,
    pub bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct Entry<K, V> {
    key: K,
    value: V,
    bytes: usize,
}

/// Most recently used entries are at the front. Lookup is linear, suitable
/// for the small, explicitly bounded caches used by single-device models.
pub struct BoundedLruCache<K, V> {
    entries: VecDeque<Entry<K, V>>,
    limits: CacheLimits,
    info: CacheInfo,
}

impl<K: PartialEq, V> BoundedLruCache<K, V> {
    pub fn new(limits: CacheLimits) -> Self {
        Self {
            entries: VecDeque::new(),
            limits,
            info: CacheInfo::default(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.limits.max_entries != 0 && self.limits.max_bytes != 0
    }

    pub fn info(&self) -> CacheInfo {
        self.info
    }

    pub fn limits(&self) -> CacheLimits {
        self.limits
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let Some(index) = self.entries.iter().position(|entry| entry.key == *key) else {
            self.info.misses = self.info.misses.saturating_add(1);
            return None;
        };
        self.info.hits = self.info.hits.saturating_add(1);
        self.touch(index);
        Some(&self.entries.front().unwrap().value)
    }

    /// Admit an independently owned payload, evicting before allocation.
    /// An oversized/disabled admission never calls `create`. Existing keys
    /// retain their original payload and become recent without invoking it.
    /// A failed creation leaves the cache valid; already evicted entries stay
    /// evicted. The caller still owns its original, uncached result.
    pub fn insert_with<E>(
        &mut self,
        key: K,
        bytes: usize,
        create: impl FnOnce() -> Result<V, E>,
    ) -> Result<Option<&V>, E> {
        self.try_insert_with(key, bytes, || create().map(Some))
    }

    /// Like `insert_with`, but permits an optional cache copy to be skipped
    /// when its allocator reports out-of-memory. Other errors still propagate.
    pub fn try_insert_with<E>(
        &mut self,
        key: K,
        bytes: usize,
        create: impl FnOnce() -> Result<Option<V>, E>,
    ) -> Result<Option<&V>, E> {
        if !self.enabled() || bytes == 0 || bytes > self.limits.max_bytes {
            return Ok(None);
        }
        if let Some(index) = self.entries.iter().position(|entry| entry.key == key) {
            self.touch(index);
            return Ok(Some(&self.entries.front().unwrap().value));
        }
        while self.entries.len() >= self.limits.max_entries
            || self.info.bytes > self.limits.max_bytes - bytes
        {
            self.evict_oldest();
        }
        let Some(value) = create()? else {
            return Ok(None);
        };
        self.entries.push_front(Entry { key, value, bytes });
        self.info.bytes += bytes;
        self.info.entries = self.entries.len();
        Ok(Some(&self.entries.front().unwrap().value))
    }

    pub fn set_limits(&mut self, limits: CacheLimits) {
        self.limits = limits;
        while self.entries.len() > limits.max_entries || self.info.bytes > limits.max_bytes {
            self.evict_oldest();
        }
    }

    /// Drop retained values, preserving lifetime hit/miss/eviction counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.info.entries = 0;
        self.info.bytes = 0;
    }

    fn touch(&mut self, index: usize) {
        let entry = self.entries.remove(index).unwrap();
        self.entries.push_front(entry);
    }

    fn evict_oldest(&mut self) {
        let entry = self.entries.pop_back().expect("nonempty over-budget cache");
        self.info.bytes -= entry.bytes;
        self.info.entries = self.entries.len();
        self.info.evictions = self.info.evictions.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};
    fn put(cache: &mut BoundedLruCache<&str, u8>, key: &'static str, bytes: usize, value: u8) {
        cache
            .insert_with(key, bytes, || Ok::<_, ()>(value))
            .unwrap();
    }
    #[test]
    fn byte_budget_and_hit_recency_evict_the_oldest() {
        let mut c = BoundedLruCache::new(CacheLimits {
            max_entries: 4,
            max_bytes: 10,
        });
        put(&mut c, "A", 4, 1);
        put(&mut c, "B", 4, 2);
        assert_eq!(c.get(&"A"), Some(&1));
        put(&mut c, "C", 6, 3);
        assert_eq!(c.info().bytes, 10);
        assert_eq!(c.info().evictions, 1);
        assert_eq!(c.get(&"B"), None);
        assert_eq!(c.get(&"A"), Some(&1));
        assert_eq!(c.get(&"C"), Some(&3));
    }

    #[test]
    fn optional_copy_oom_skips_admission_but_other_errors_propagate() {
        let mut cache = BoundedLruCache::new(CacheLimits {
            max_entries: 1,
            max_bytes: 8,
        });
        put(&mut cache, "old", 4, 1);
        assert!(cache
            .try_insert_with("oom", 4, || Ok::<_, &str>(None))
            .unwrap()
            .is_none());
        assert_eq!((cache.info().entries, cache.info().bytes), (0, 0));
        assert_eq!(
            cache
                .try_insert_with("device-error", 4, || Err("device error"))
                .unwrap_err(),
            "device error"
        );
        assert_eq!((cache.info().entries, cache.info().bytes), (0, 0));
        put(&mut cache, "retry", 4, 2);
        assert_eq!(cache.get(&"retry"), Some(&2));
    }
    #[test]
    fn entry_budget_and_partial_hits_are_independent_of_payload_type() {
        let mut c = BoundedLruCache::new(CacheLimits {
            max_entries: 2,
            max_bytes: 100,
        });
        for (key, value) in [(1, vec![10]), (2, vec![20])] {
            c.insert_with(key, 1, || Ok::<_, ()>(value)).unwrap();
        }
        let hits: Vec<_> = [1, 3, 2].iter().map(|k| c.get(k).cloned()).collect();
        assert_eq!(hits, vec![Some(vec![10]), None, Some(vec![20])]);
        c.insert_with(3, 1, || Ok::<_, ()>(vec![30])).unwrap();
        assert!(c.get(&1).is_none());
        assert_eq!(c.get(&2), Some(&vec![20]));
    }
    #[test]
    fn rejected_or_duplicate_insert_never_allocates() {
        let mut c = BoundedLruCache::new(CacheLimits {
            max_entries: 1,
            max_bytes: 4,
        });
        put(&mut c, "A", 4, 1);
        assert!(c
            .insert_with("B", 5, || -> Result<u8, ()> { panic!("oversized") })
            .unwrap()
            .is_none());
        assert_eq!(c.get(&"A"), Some(&1));
        assert_eq!(
            c.insert_with("A", 4, || -> Result<u8, ()> { panic!("duplicate") })
                .unwrap(),
            Some(&1)
        );
        c.set_limits(CacheLimits {
            max_entries: 0,
            max_bytes: usize::MAX,
        });
        assert!(!c.enabled());
        assert_eq!(c.info().entries, 0);
        assert!(c
            .insert_with("B", 1, || -> Result<u8, ()> { panic!("disabled") })
            .unwrap()
            .is_none());
    }
    #[test]
    fn failure_and_budget_changes_preserve_accounting_and_payload_ownership() {
        let limits = CacheLimits {
            max_entries: 2,
            max_bytes: 8,
        };
        let mut c = BoundedLruCache::new(limits);
        let value = Rc::new(Cell::new(7));
        let retained = Rc::downgrade(&value);
        c.insert_with(1, 8, || Ok::<_, ()>(value)).unwrap();
        let live = c.get(&1).unwrap().clone();
        assert!(c
            .insert_with(2, 8, || Err::<Rc<Cell<i32>>, _>("failed"))
            .is_err());
        assert_eq!(c.info().bytes, 0);
        assert_eq!(c.info().entries, 0);
        assert_eq!(retained.upgrade().unwrap().get(), 7);
        drop(live);
        assert!(retained.upgrade().is_none());
        c.set_limits(CacheLimits {
            max_entries: 2,
            max_bytes: usize::MAX,
        });
        c.insert_with(3, usize::MAX, || Ok::<_, ()>(Rc::new(Cell::new(3))))
            .unwrap();
        c.insert_with(4, 1, || Ok::<_, ()>(Rc::new(Cell::new(4))))
            .unwrap();
        assert_eq!(c.info().bytes, 1);
        c.clear();
        assert_eq!(c.info().bytes, 0);
    }
}
