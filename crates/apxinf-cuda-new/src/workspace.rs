//! Persistent graph memory and session-owned prepared native executions.

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use apxinf_core::{Error, Result};

use crate::buffer::CudaBuffer;

const WORKSPACE_ALIGNMENT: usize = 256;
/// Synthetic arena views start here. Bit 55 lies above every 48- and 52-bit
/// user virtual address, so a synthetic view can never alias real host or
/// device memory in alias checks, and such a pointer can never be valid.
pub(crate) const VIRTUAL_ADDRESS_BASE: usize = 1 << 55;

/// Provider scratch blocks are rounded up to this granularity, so per-block
/// overhead stays under one granularity unit instead of up to 2× at each
/// power-of-two boundary. It is a power of two and a multiple of the 256-byte
/// alignment the native bind path enforces.
const PROVIDER_SCRATCH_GRANULARITY: usize = 1 << 20;

/// For sessions that opt in to stale binding retirement, an execution is
/// removed after this many unused prepare traversals. One missed traversal is
/// tolerated; variable-length runners should leave retirement disabled.
pub(crate) const STALE_GENERATIONS: u64 = 2;

/// Upper bound on a relaxed session's typed execution caches. Relaxed sessions
/// see a fresh key per decode step for specs that encode dynamic lengths, so
/// the cache is cleared wholesale once it grows past this size instead of
/// accumulating native plans and workspaces without bound.
const RELAXED_CACHE_MAX_ENTRIES: usize = 4096;

#[derive(Default)]
struct WorkspaceState {
    generation: u64,
    active_allocations: usize,
    live_requested_bytes: usize,
    peak_requested_bytes: usize,
    high_water_bytes: usize,
    free_blocks: BTreeMap<usize, usize>,
    allocations: Vec<(usize, usize)>,
    layout: Option<Arc<Vec<(usize, usize)>>>,
    layout_cursor: usize,
}

struct WorkspaceLease {
    state: Arc<Mutex<WorkspaceState>>,
    _storage: Option<CudaBuffer>,
    start: usize,
    extent: usize,
    requested_bytes: usize,
    generation: u64,
}

impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state.generation != self.generation || state.active_allocations == 0 {
            return;
        }
        state.active_allocations -= 1;
        state.live_requested_bytes = state
            .live_requested_bytes
            .saturating_sub(self.requested_bytes);
        if self.extent != 0 {
            state.free_blocks.entry(self.start).or_insert(self.extent);
            merge_adjacent_free_blocks(&mut state.free_blocks);
        }
    }
}

/// Persistent device arena used by a fixed-shape CUDA graph.
/// Native operator executions are deliberately not stored here.
pub struct GraphWorkspace {
    storage: Option<CudaBuffer>,
    capacity: usize,
    state: Arc<Mutex<WorkspaceState>>,
}

impl GraphWorkspace {
    pub fn new(capacity_bytes: usize, device: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(Error::Other(
                "static inference workspace capacity must be non-zero".into(),
            ));
        }
        Ok(Self {
            storage: Some(CudaBuffer::alloc(capacity_bytes, device).map_err(Error::Cuda)?),
            capacity: capacity_bytes,
            state: Arc::new(Mutex::new(WorkspaceState {
                free_blocks: BTreeMap::from([(0, capacity_bytes)]),
                ..WorkspaceState::default()
            })),
        })
    }

    /// A virtual arena that records allocations and the free-list high-water
    /// mark without reserving device memory. Views have synthetic addresses
    /// for alias/offset validation, never valid CUDA pointers. Only measurement
    /// prepare may use them; operators skip device work. `capacity` bounds the
    /// logical offset space only.
    pub fn new_virtual(capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(Error::Other(
                "static inference workspace capacity must be non-zero".into(),
            ));
        }
        capacity_bytes
            .checked_add(VIRTUAL_ADDRESS_BASE)
            .ok_or_else(|| Error::Other("virtual activation address space overflow".into()))?;
        Ok(Self {
            storage: None,
            capacity: capacity_bytes,
            state: Arc::new(Mutex::new(WorkspaceState {
                free_blocks: BTreeMap::from([(0, capacity_bytes)]),
                ..WorkspaceState::default()
            })),
        })
    }

    pub fn is_virtual(&self) -> bool {
        self.storage.is_none()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.lock_state()
            .map(|state| state.high_water_bytes)
            .unwrap_or(0)
    }

    pub fn peak_used(&self) -> usize {
        self.lock_state()
            .map(|state| state.peak_requested_bytes)
            .unwrap_or(0)
    }

    fn reset(&self) -> Result<()> {
        let capacity = self.capacity;
        let mut state = self.lock_state()?;
        state.generation = state
            .generation
            .checked_add(1)
            .ok_or_else(|| Error::Other("workspace generation overflow".into()))?;
        state.active_allocations = 0;
        state.live_requested_bytes = 0;
        state.peak_requested_bytes = 0;
        state.high_water_bytes = 0;
        state.allocations.clear();
        state.layout_cursor = 0;
        state.free_blocks.clear();
        state.free_blocks.insert(0, capacity);
        Ok(())
    }

    pub fn allocate(&self, bytes: usize, device: usize) -> Result<CudaBuffer> {
        if let Some(storage) = &self.storage {
            if device != storage.device() {
                return Err(Error::Other(format!(
                    "static inference workspace is on CUDA {}, but operation targets CUDA {device}",
                    storage.device()
                )));
            }
        }
        let extent = align_extent(bytes)?;
        let mut state = self.lock_state()?;
        let start = if let Some(layout) = &state.layout {
            let &(planned_bytes, start) = layout.get(state.layout_cursor).ok_or_else(|| {
                Error::Other("activation allocation sequence exceeds its measured layout".into())
            })?;
            if planned_bytes != bytes {
                return Err(Error::Other(format!("activation size changed at allocation {}: measured {planned_bytes}, got {bytes}", state.layout_cursor)));
            }
            // The lifetime of a lease may differ between prepare and capture.
            // Require the planned extent to be free before binding its address.
            let block = state
                .free_blocks
                .iter()
                .find_map(|(&offset, &len)| {
                    (offset <= start && start + extent <= offset + len).then_some((offset, len))
                })
                .ok_or_else(|| {
                    Error::Other(format!(
                        "measured activation offset {start} is still live at allocation {}",
                        state.layout_cursor
                    ))
                })?;
            state.free_blocks.remove(&block.0);
            if start > block.0 {
                state.free_blocks.insert(block.0, start - block.0);
            }
            if start + extent < block.0 + block.1 {
                state
                    .free_blocks
                    .insert(start + extent, block.0 + block.1 - start - extent);
            }
            state.layout_cursor += 1;
            start
        } else {
            take_free_block(&mut state.free_blocks, extent).ok_or(Error::WorkspaceExhausted {
                required: extent,
                capacity: self.capacity(),
            })?
        };
        state.allocations.push((bytes, start));
        state.active_allocations = state
            .active_allocations
            .checked_add(1)
            .ok_or_else(|| Error::Other("workspace active allocation overflow".into()))?;
        state.live_requested_bytes = state
            .live_requested_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::Other("workspace live byte overflow".into()))?;
        let allocation_end = start
            .checked_add(bytes)
            .ok_or_else(|| Error::Other("workspace high-water overflow".into()))?;
        state.high_water_bytes = state.high_water_bytes.max(allocation_end);
        state.peak_requested_bytes = state.peak_requested_bytes.max(state.live_requested_bytes);
        let lease = Arc::new(WorkspaceLease {
            state: Arc::clone(&self.state),
            _storage: self.storage.clone(),
            start,
            extent,
            requested_bytes: bytes,
            generation: state.generation,
        });
        drop(state);
        match &self.storage {
            Some(storage) => {
                let retained_owner: Arc<dyn Any + Send + Sync> = Arc::new(storage.clone());
                storage
                    .view_with_owner(start, bytes, lease, retained_owner)
                    .map_err(Error::Cuda)
            }
            None => Ok(CudaBuffer::dummy(bytes, device, start, lease)),
        }
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, WorkspaceState>> {
        self.state
            .lock()
            .map_err(|_| Error::Other("static inference workspace state mutex is poisoned".into()))
    }
}

fn align_extent(bytes: usize) -> Result<usize> {
    if bytes == 0 {
        return Ok(0);
    }
    bytes
        .checked_add(WORKSPACE_ALIGNMENT - 1)
        .map(|end| end & !(WORKSPACE_ALIGNMENT - 1))
        .ok_or_else(|| Error::Other("static inference workspace extent overflow".into()))
}

fn take_free_block(free_blocks: &mut BTreeMap<usize, usize>, extent: usize) -> Option<usize> {
    let mut selected = None;
    for (start, block_extent) in free_blocks.iter() {
        if *block_extent >= extent
            && selected.is_none_or(|(_, selected_extent)| *block_extent < selected_extent)
        {
            selected = Some((*start, *block_extent));
        }
    }
    let (start, block_extent) = selected?;
    free_blocks.remove(&start);
    if block_extent > extent {
        free_blocks.insert(start + extent, block_extent - extent);
    }
    Some(start)
}

fn merge_adjacent_free_blocks(free_blocks: &mut BTreeMap<usize, usize>) {
    let mut merged = BTreeMap::new();
    for (&start, &extent) in free_blocks.iter() {
        if let Some((&last_start, &last_extent)) = merged.last_key_value() {
            if last_start + last_extent == start {
                *merged.get_mut(&last_start).expect("last key exists") = last_extent + extent;
                continue;
            }
        }
        merged.insert(start, extent);
    }
    *free_blocks = merged;
}

/// Runner-owned temporary storage shared by serial operators and profiles.
/// Separate streams/devices receive disjoint blocks. Clones share ownership;
/// executions retain their actual block so growth never invalidates old graphs.
///
/// Users of a shared block must be serialized on that block's stream: a
/// captured graph must be replayed on the stream it was captured from, and two
/// executions borrowing the same block must not be enqueued concurrently on
/// different streams. Blocks are keyed by the raw stream handle, so a caller
/// must not reuse a stream handle after destroying a stream while work from the
/// old stream is still in flight.
#[derive(Clone, Default)]
pub struct ProviderWorkspace {
    buffers: Rc<RefCell<HashMap<(usize, usize), CudaBuffer>>>,
    geometric_growth: bool,
}

impl ProviderWorkspace {
    fn capacity_for(&self, bytes: usize) -> Result<usize> {
        // Serial switch branches keep the actual bound blocks alive. Geometric
        // growth bounds the sum of those blocks across adjacent input lengths.
        let rounded = round_up_to(bytes, PROVIDER_SCRATCH_GRANULARITY)?;
        if self.geometric_growth {
            Ok(rounded.checked_next_power_of_two().unwrap_or(rounded))
        } else {
            Ok(rounded)
        }
    }
}

// Type-erased caches retain typed lookup while supporting generation pruning.
trait ExecutionCache: Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn retire_unused(&mut self, generation: u64);
}

struct TypedExecutionCache<K, V>(HashMap<K, (Rc<V>, Cell<u64>)>);

impl<K: Eq + Hash + 'static, V: Any> ExecutionCache for TypedExecutionCache<K, V> {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn retire_unused(&mut self, generation: u64) {
        self.0
            .retain(|_, (_, used)| generation.saturating_sub(used.get()) < STALE_GENERATIONS);
    }
}

struct ExecutionSessionInner {
    workspace: Rc<GraphWorkspace>,
    scratch: ProviderWorkspace,
    caches: RefCell<HashMap<TypeId, Box<dyn ExecutionCache>>>,
    generation: Cell<u64>,
    retire_stale_bindings: bool,
    prepared_sequence: RefCell<Vec<usize>>,
    sequence_cursor: Cell<usize>,
    /// Opt-in: pin arena blocks during `prepare` the way capture does.
    pin_prepared_buffers: bool,
    /// Relaxed (eager, dynamic-shape) session: the arena is unused, outputs
    /// allocate through the pooled path, and cache lookups skip sequence
    /// bookkeeping. Capture is rejected on a relaxed session.
    relaxed: bool,
}

impl ExecutionSessionInner {
    fn lookup<K, V>(&self, key: &K) -> Option<Rc<V>>
    where
        K: Eq + Hash + 'static,
        V: Any,
    {
        let caches = self.caches.borrow();
        let cache = caches
            .get(&TypeId::of::<(K, V)>())?
            .as_any()
            .downcast_ref::<TypedExecutionCache<K, V>>()?;
        let (value, used) = cache.0.get(key)?;
        used.set(self.generation.get());
        Some(value.clone())
    }

    fn store<K, V>(&self, key: K, value: Rc<V>)
    where
        K: Eq + Hash + 'static,
        V: Any,
    {
        let mut caches = self.caches.borrow_mut();
        let cache = caches
            .entry(TypeId::of::<(K, V)>())
            .or_insert_with(|| Box::new(TypedExecutionCache::<K, V>(HashMap::new())));
        // Values and per-entry generation marks have interior mutability only
        // for lookup; insertion uses the concrete cache's Any identity below.
        let cache = cache
            .as_any_mut()
            .downcast_mut::<TypedExecutionCache<K, V>>()
            .expect("execution cache type identity collision");
        if self.relaxed && cache.0.len() >= RELAXED_CACHE_MAX_ENTRIES {
            cache.0.clear();
        }
        cache
            .0
            .insert(key, (value, Cell::new(self.generation.get())));
    }
}

/// Owns reusable prepared resources for one eager/capture/replay session.
/// Only operators with real prepare state (currently GEMM and Attention) use
/// the typed cache and prepared sequence. Stateless operators launch directly.
/// Cached executions are retained until the session is dropped by default.
#[derive(Clone)]
pub struct ExecutionSession {
    inner: Rc<ExecutionSessionInner>,
}

impl ExecutionSession {
    pub fn new(workspace: GraphWorkspace) -> Self {
        Self::build(workspace, false, ProviderWorkspace::default())
    }

    pub fn with_capacity(capacity_bytes: usize, device: usize) -> Result<Self> {
        GraphWorkspace::new(capacity_bytes, device).map(Self::new)
    }

    /// Relaxed eager session for dynamic-shape inference (e.g. an
    /// autoregressive decode loop whose attention length grows every step).
    /// The workspace arena is unused in this mode: outputs allocate through
    /// the pooled path, so the capacity only needs to cover bookkeeping.
    pub fn dynamic(device: usize) -> Result<Self> {
        GraphWorkspace::new(1 << 16, device).map(|workspace| Self {
            inner: Rc::new(ExecutionSessionInner {
                workspace: Rc::new(workspace),
                scratch: ProviderWorkspace::default(),
                caches: RefCell::new(HashMap::new()),
                generation: Cell::new(0),
                retire_stale_bindings: false,
                prepared_sequence: RefCell::new(Vec::new()),
                sequence_cursor: Cell::new(0),
                pin_prepared_buffers: false,
                relaxed: true,
            }),
        })
    }

    /// Like [`Self::new`], but preparation pins arena blocks for the length of
    /// its traversal exactly as capture does.
    ///
    /// Direct-launch operators take their outputs from the arena, so prepare
    /// and capture must see identical buffer lifetimes: otherwise the free
    /// list, and with it every later output address, diverges and the captured
    /// `ExecutionKey`s no longer match the prepared ones. Sessions created with
    /// [`Self::new`] keep the original behavior, where preparation retains
    /// nothing.
    pub fn new_pinning_prepared_buffers(workspace: GraphWorkspace) -> Self {
        Self::build(workspace, true, ProviderWorkspace::default())
    }

    pub fn with_capacity_pinning_prepared_buffers(
        capacity_bytes: usize,
        device: usize,
    ) -> Result<Self> {
        GraphWorkspace::new(capacity_bytes, device).map(Self::new_pinning_prepared_buffers)
    }

    pub(crate) fn for_serial_switches(capacity_bytes: usize, device: usize) -> Result<Self> {
        let workspace = GraphWorkspace::new(capacity_bytes, device)?;
        let scratch = ProviderWorkspace {
            geometric_growth: true,
            ..ProviderWorkspace::default()
        };
        Ok(Self::build(workspace, true, scratch))
    }

    pub fn with_provider_workspace(workspace: GraphWorkspace, scratch: ProviderWorkspace) -> Self {
        Self::build(workspace, false, scratch)
    }

    fn build(
        workspace: GraphWorkspace,
        pin_prepared_buffers: bool,
        scratch: ProviderWorkspace,
    ) -> Self {
        Self {
            inner: Rc::new(ExecutionSessionInner {
                workspace: Rc::new(workspace),
                scratch,
                caches: RefCell::new(HashMap::new()),
                generation: Cell::new(0),
                retire_stale_bindings: false,
                prepared_sequence: RefCell::new(Vec::new()),
                sequence_cursor: Cell::new(0),
                pin_prepared_buffers,
                relaxed: false,
            }),
        }
    }

    /// Opt in to retiring executions after two unused prepare traversals.
    ///
    /// Runner authors should enable this only when obsolete bindings should be
    /// discarded as the session is reused. Leave it disabled for variable-length
    /// decode: later steps may be needed again after several shorter requests.
    /// This does not change activation workspace or provider scratch sharing;
    /// captured graphs retain the executions and storage they reference.
    /// Configure the session before cloning it.
    ///
    /// # Panics
    /// Panics if the session has already been cloned and is still shared.
    pub fn retire_stale_bindings(mut self) -> Self {
        Rc::get_mut(&mut self.inner)
            .expect("configure stale binding retirement before cloning the session")
            .retire_stale_bindings = true;
        self
    }

    /// A session whose arena records allocations without reserving device
    /// memory. Intended for `prepare_right_sized`: the measurement traversal
    /// runs against the virtual arena, then the arena is rebuilt with real
    /// storage at the measured peak. Operators skip device work and native
    /// selection on this pass; requested online tuning runs on the real pass.
    pub fn with_virtual_capacity(capacity_bytes: usize) -> Result<Self> {
        GraphWorkspace::new_virtual(capacity_bytes).map(Self::new)
    }

    pub fn workspace(&self) -> &GraphWorkspace {
        &self.inner.workspace
    }

    /// Whether this session runs in relaxed (eager, dynamic-shape) mode.
    pub(crate) fn is_relaxed(&self) -> bool {
        self.inner.relaxed
    }

    /// Number of shared provider scratch blocks currently held by the pool.
    #[cfg(test)]
    pub(crate) fn provider_scratch_blocks(&self) -> usize {
        self.inner.scratch.buffers.borrow().len()
    }

    pub fn capacity(&self) -> usize {
        self.inner.workspace.capacity()
    }

    pub fn used(&self) -> usize {
        self.inner.workspace.used()
    }

    /// Measure `operation` on this session's virtual arena, then replace the
    /// arena with real storage of exactly the measured size and run
    /// `operation` again. Returns the second traversal's result.
    ///
    /// The session must have been created with a virtual arena
    /// ([`Self::with_virtual_capacity`] or [`GraphWorkspace::new_virtual`]);
    /// its capacity bounds logical offsets only and reserves no device
    /// memory. The first traversal records each allocation's size and offset
    /// and submits no device work. The rebuilt arena holds the aligned
    /// high-water mark with no margin, because every later prepare, run and
    /// capture traversal binds each allocation to its recorded offset and
    /// rejects changed sizes, order or count, or reuse of a region still held
    /// by a live lease. Provider scratch, stale-binding retirement and prepare
    /// pinning carry over to the rebuilt session.
    ///
    /// The contract on `operation`:
    ///
    /// * It must run a complete prepare traversal via [`prepare_with_session`]
    ///   against the `&ExecutionSession` it receives.
    /// * Allocation sizes and order must be shape-deterministic; native
    ///   implementation choice must not change model tensor geometry.
    /// * It is invoked twice. Persistent device state it mutates must be reset
    ///   at the start of each traversal, and host-side caches that refer to
    ///   device data must be populated before the call: host uploads into real
    ///   device memory are rejected during measurement.
    ///
    /// A captured CUDA graph cannot be re-pointed at a different arena, so call
    /// this before capture. Native plans and online tuning are created only by
    /// the second traversal, against final real pointers.
    pub fn prepare_right_sized<T>(
        &mut self,
        device: usize,
        mut operation: impl FnMut(&Self) -> Result<T>,
    ) -> Result<T> {
        if !self.inner.workspace.is_virtual() {
            return Err(Error::Other(
                "prepare_right_sized requires a session created with a virtual arena".into(),
            ));
        }
        operation(self)?;
        let layout = Arc::new(self.workspace().lock_state()?.allocations.clone());
        let peak = layout.iter().try_fold(0usize, |peak, &(bytes, start)| {
            Ok::<_, Error>(
                peak.max(
                    start
                        .checked_add(align_extent(bytes)?)
                        .ok_or_else(|| Error::Other("activation layout extent overflow".into()))?,
                ),
            )
        })?;
        let exact = peak.max(WORKSPACE_ALIGNMENT);
        // Rebuild the activation arena only; the provider workspace (native
        // GEMM/Attention scratch) is shared with the caller and survives, so a
        // runner that shares one scratch across profiles keeps that bound.
        let mut rebuilt = Self::build(
            GraphWorkspace::new(exact, device)?,
            self.inner.pin_prepared_buffers,
            self.inner.scratch.clone(),
        );
        Rc::get_mut(&mut rebuilt.inner)
            .expect("a newly built session is not shared")
            .retire_stale_bindings = self.inner.retire_stale_bindings;
        rebuilt.workspace().lock_state()?.layout = Some(layout);
        *self = rebuilt;
        operation(self)
    }

    /// Traverse the real execution once before graph capture.
    ///
    /// This allocates deterministic workspace slices, prepares native resources,
    /// and records the order of prepared operators. Reuses matching bindings
    /// and retires unused bindings after traversal; captured graphs retain
    /// their own resources.
    /// Stateless operators execute directly and do not enter the cache or sequence.
    pub fn prepare<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        prepare_with_session(self, operation)
    }

    /// Execute a traversal using resources installed by [`Self::prepare`].
    ///
    /// During CUDA graph capture this rejects missing or reordered operator
    /// executions instead of creating plans or tuning candidates in capture.
    pub fn run<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        with_session(self, operation)
    }
}

thread_local! {
    static ACTIVE_SESSION: Cell<*const ExecutionSessionInner> = const { Cell::new(std::ptr::null()) };
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    static PREPARING: Cell<bool> = const { Cell::new(false) };
    static PINNING_PREPARE: Cell<bool> = const { Cell::new(false) };
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CAPTURE_TARGET: Cell<Option<CaptureTarget>> = const { Cell::new(None) };
    static CAPTURED_RESOURCES: RefCell<Vec<Rc<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct CaptureTarget {
    device: usize,
    stream: usize,
}

struct ActiveSessionGuard {
    session: *const ExecutionSessionInner,
    preparing: bool,
    pinning_prepare: bool,
    measuring: bool,
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        ACTIVE_SESSION.with(|active| active.set(self.session));
        PREPARING.with(|preparing| preparing.set(self.preparing));
        PINNING_PREPARE.with(|pinning| pinning.set(self.pinning_prepare));
        MEASURING.with(|measuring| measuring.set(self.measuring));
    }
}

fn with_session_phase<T>(
    session: &ExecutionSession,
    prepare: bool,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    ACTIVE_SESSION.with(|active| {
        if !active.get().is_null() {
            return Err(Error::Other(
                "nested execution sessions are not supported".into(),
            ));
        }
        if session.workspace().is_virtual() && (!prepare || is_capturing()) {
            return Err(Error::Other(
                "virtual activation arena is only valid for measurement".into(),
            ));
        }
        session.inner.workspace.reset()?;
        if prepare {
            // Record a new traversal while preserving matching cached bindings.
            let generation = session
                .inner
                .generation
                .get()
                .checked_add(1)
                .ok_or_else(|| Error::Other("execution generation overflow".into()))?;
            session.inner.generation.set(generation);
            session.inner.prepared_sequence.borrow_mut().clear();
        }
        session.inner.sequence_cursor.set(0);
        let previous = active.replace(Rc::as_ptr(&session.inner));
        let previous_preparing = PREPARING.with(|preparing| preparing.replace(prepare));
        let pinning_prepare = prepare && session.inner.pin_prepared_buffers;
        let previous_pinning = PINNING_PREPARE.with(|pinning| pinning.replace(pinning_prepare));
        let previous_measuring = MEASURING
            .with(|measuring| measuring.replace(prepare && session.workspace().is_virtual()));
        let _guard = ActiveSessionGuard {
            session: previous,
            preparing: previous_preparing,
            pinning_prepare: previous_pinning,
            measuring: previous_measuring,
        };
        let retained_before = CAPTURED_RESOURCES.with(|resources| resources.borrow().len());
        // Captures need the activation arena and each used execution, not the
        // mutable binding cache. Retaining the whole session would pin a later
        // eager generation merely because an older graph is still alive.
        retain_resource(&session.inner.workspace);
        let result = operation();
        if pinning_prepare && !is_capturing() {
            // Preparation only pins blocks for the length of its own traversal;
            // a capture starts its own retention list. Holding them past this
            // point would keep the session and its arena alive on this thread
            // until some later capture happened to clear the list.
            CAPTURED_RESOURCES.with(|resources| resources.borrow_mut().truncate(retained_before));
        }
        if result.is_ok() {
            let state = session.workspace().lock_state()?;
            if state
                .layout
                .as_ref()
                .is_some_and(|layout| state.layout_cursor != layout.len())
            {
                return Err(Error::Other(
                    "activation traversal ended before its measured allocation sequence".into(),
                ));
            }
        }
        // Retire only after a successful traversal. A partial traversal that
        // errors out has not established a complete set of used bindings, so
        // retiring then would drop executions the next request still needs.
        if prepare && result.is_ok() && session.inner.retire_stale_bindings {
            for cache in session.inner.caches.borrow_mut().values_mut() {
                cache.retire_unused(session.inner.generation.get());
            }
        }
        if result.is_ok()
            && !prepare
            && session.inner.sequence_cursor.get() != session.inner.prepared_sequence.borrow().len()
        {
            return Err(Error::Other(
                "execution session traversal ended before the prepared operator sequence".into(),
            ));
        }
        result
    })
}

pub(crate) fn prepare_with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_session_phase(session, true, operation)
}

pub(crate) fn with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_session_phase(session, false, operation)
}

/// Native resources may be created only outside capture. Strict sessions
/// additionally require them to be created during the preparation traversal;
/// relaxed sessions allow dynamic shapes to prepare mid-traversal.
pub(crate) fn may_prepare_native_resources() -> bool {
    if is_measurement() || is_capturing() {
        return false;
    }
    if PREPARING.with(Cell::get) {
        return true;
    }
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        inner.is_null() || unsafe { &*inner }.relaxed
    })
}

/// True while a virtual activation arena is being traversed for sizing.
/// Operators skip native selection/device work. Metadata needed for tensor
/// geometry is resolved here; full provider validation runs on the real pass.
pub(crate) fn is_measurement() -> bool {
    MEASURING.with(Cell::get)
}

/// True for an address inside a virtual arena's synthetic range.
pub(crate) fn is_synthetic_address(address: usize) -> bool {
    address >= VIRTUAL_ADDRESS_BASE
}

/// Backstop called by every native entry point that submits device work.
/// Operators must return before launching while measuring; reaching a launch
/// then is an operator bug that would pass a synthetic address to a kernel.
///
/// # Panics
/// Panics while an activation measurement traversal is active.
pub(crate) fn forbid_device_work_during_measurement(entry_point: &str) {
    assert!(
        !is_measurement(),
        "{entry_point} reached during activation measurement; \
         the operator must return after allocating its output"
    );
}

pub(crate) fn has_active_session() -> bool {
    ACTIVE_SESSION.with(|active| !active.get().is_null())
}

/// True while a relaxed (eager, dynamic-shape) session traversal is active.
/// Operators use this to drop operand retention from cached executions: a
/// relaxed cache entry is keyed on exact binding addresses, so a later hit
/// implies the same buffers at the same addresses, and pinning them would
/// only starve the allocator pool (addresses could never recur).
pub(crate) fn is_relaxed_session_active() -> bool {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        !inner.is_null() && unsafe { &*inner }.relaxed
    })
}

pub(crate) fn is_preparing_session() -> bool {
    PREPARING.with(Cell::get)
}

/// Relaxed-session eviction hook: hand the owning operator module mutable
/// access to its typed execution cache so it can drop stale entries whose
/// key matches on every non-address field but differs on binding addresses.
/// Pooled operand addresses do not recur across traversals, so such entries
/// can never hit again while each of them pins a native workspace; evicting
/// them on the next same-shape miss bounds the session's native memory at one
/// execution per shape instead of one per traversal. Dropping an execution
/// synchronizes and destroys the native plan, which is safe at any traversal
/// point (see `store`).
pub(crate) fn with_execution_cache<K, V, R>(
    f: impl FnOnce(&mut HashMap<K, (Rc<V>, Cell<u64>)>) -> R,
) -> Option<R>
where
    K: Eq + Hash + 'static,
    V: Any,
{
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            return None;
        }
        let inner = unsafe { &*inner };
        let mut caches = inner.caches.borrow_mut();
        let cache = caches.get_mut(&TypeId::of::<(K, V)>())?;
        let map = cache
            .as_any_mut()
            .downcast_mut::<TypedExecutionCache<K, V>>()
            .expect("execution cache type identity collision");
        Some(f(&mut map.0))
    })
}

pub(crate) fn begin_capture_retention(device: usize, stream: usize) {
    CAPTURED_RESOURCES.with(|resources| resources.borrow_mut().clear());
    CAPTURE_TARGET.with(|target| target.set(Some(CaptureTarget { device, stream })));
    CAPTURE_ACTIVE.with(|active| active.set(true));
}

pub(crate) fn end_capture_retention() -> Vec<Rc<dyn Any>> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURE_TARGET.with(|target| target.set(None));
    CAPTURED_RESOURCES.with(|resources| std::mem::take(&mut *resources.borrow_mut()))
}

pub(crate) fn is_capturing() -> bool {
    CAPTURE_ACTIVE.with(Cell::get)
}

pub(crate) fn validate_capture_target(device: usize, stream: usize) -> Result<()> {
    CAPTURE_TARGET.with(|target| match target.get() {
        Some(active) if active.device != device || active.stream != stream => Err(Error::Other(
            format!(
                "prepared execution is bound to CUDA device {device} stream 0x{stream:x}, but the active capture targets CUDA device {} stream 0x{:x}; multi-stream capture is not supported",
                active.device, active.stream
            ),
        )),
        _ => Ok(()),
    })
}

pub(crate) fn lookup_execution<K, V>(key: &K) -> Option<Rc<V>>
where
    K: Eq + Hash + 'static,
    V: Any,
{
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            None
        } else {
            unsafe { &*inner }.lookup(key)
        }
    })
}

pub(crate) fn store_execution<K, V>(key: K, value: Rc<V>)
where
    K: Eq + Hash + 'static,
    V: Any,
{
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if !inner.is_null() {
            unsafe { &*inner }.store(key, value);
        }
    });
}

/// Record one operator occurrence and enforce that capture follows the exact
/// execution order established by `prepare_with_session`.
pub(crate) fn use_execution<T: Any>(resource: &Rc<T>) -> Result<()> {
    let identity = Rc::as_ptr(resource).cast::<()>() as usize;
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            return Ok(());
        }
        let inner = unsafe { &*inner };
        if PREPARING.with(Cell::get) {
            inner.prepared_sequence.borrow_mut().push(identity);
            return Ok(());
        }
        if inner.relaxed {
            // Dynamic-shape eager mode: new shapes prepare mid-traversal, so
            // the prepared sequence cannot describe the traversal. Skip the
            // bookkeeping entirely (capture is rejected on relaxed sessions
            // before it starts).
            return Ok(());
        }
        let cursor = inner.sequence_cursor.get();
        let sequence = inner.prepared_sequence.borrow();
        if sequence.get(cursor).copied() != Some(identity) {
            return Err(Error::Other(format!(
                "execution session operator sequence mismatch at index {cursor}; prepare and capture must use identical operators and bindings"
            )));
        }
        inner.sequence_cursor.set(cursor + 1);
        Ok(())
    })?;
    retain_resource(resource);
    Ok(())
}

/// Resources are retained during capture, and during preparation only for
/// sessions that opted in with [`ExecutionSession::new_pinning_prepared_buffers`].
fn retains_now() -> bool {
    is_capturing() || PINNING_PREPARE.with(Cell::get)
}

pub(crate) fn retain_resource<T: Any>(resource: &Rc<T>) {
    if !retains_now() {
        return;
    }
    let resource: Rc<dyn Any> = resource.clone();
    CAPTURED_RESOURCES.with(|resources| {
        let mut resources = resources.borrow_mut();
        if !resources.iter().any(|stored| Rc::ptr_eq(stored, &resource)) {
            resources.push(resource);
        }
    });
}

/// Retain a buffer handle for the same boundary as [`retain_resource`].
///
/// Direct-launch operators create a fresh handle on every call, so the handle's
/// own allocation cannot serve as its identity; the device address can. Without
/// that, one capture of a repeated operator would retain the same arena block
/// once per occurrence.
pub(crate) fn retain_buffer(buffer: &CudaBuffer) {
    if !retains_now() {
        return;
    }
    let address = buffer.address().ptr() as usize;
    CAPTURED_RESOURCES.with(|resources| {
        let mut resources = resources.borrow_mut();
        let stored = resources.iter().any(|resource| {
            resource
                .downcast_ref::<CudaBuffer>()
                .is_some_and(|held| held.address().ptr() as usize == address)
        });
        if !stored {
            resources.push(Rc::new(buffer.clone()));
        }
    });
}

/// Session-aware allocation for direct-launch operators. During an
/// execution session it sub-allocates deterministically from the session
/// arena; eager calls own a zeroed allocation directly.
pub(crate) fn output_buffer(ctx: &crate::CudaContext, bytes: usize) -> Result<CudaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() || unsafe { &*inner }.relaxed {
            // The runtime stream is deliberately non-blocking, so a memset on
            // the legacy default stream is not ordered before the operator
            // that consumes this output. Keep initialization on the same
            // stream to prevent a late memset from erasing kernel results.
            CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream()).map_err(Error::Cuda)
        } else {
            unsafe { &*inner }
                .workspace
                .allocate(bytes, ctx.device_id())
        }
    })
}

/// Allocate output storage without clearing it. Use only when the following
/// kernel overwrites the complete logical output.
pub(crate) fn output_buffer_uninitialized(
    ctx: &crate::CudaContext,
    bytes: usize,
) -> Result<CudaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() || unsafe { &*inner }.relaxed {
            CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)
        } else {
            unsafe { &*inner }
                .workspace
                .allocate(bytes, ctx.device_id())
        }
    })
}

/// Like [`output_buffer`], but cleared even when the session arena hands back
/// a reused view.
pub(crate) fn output_buffer_zeroed(ctx: &crate::CudaContext, bytes: usize) -> Result<CudaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() || unsafe { &*inner }.relaxed {
            CudaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream()).map_err(Error::Cuda)
        } else {
            let workspace = &unsafe { &*inner }.workspace;
            let buffer = workspace.allocate(bytes, ctx.device_id())?;
            // A virtual (synthetic-address) arena records offsets only; the clear is
            // deferred to the real arena rebuilt after the measurement pass.
            if !workspace.is_virtual() {
                buffer
                    .memset_async(0, bytes, ctx.stream())
                    .map_err(Error::Cuda)?;
            }
            Ok(buffer)
        }
    })
}

/// As [`output_buffer_zeroed`], but only the trailing rows of each group:
/// `group_bytes - used_bytes` trailing bytes in each of `groups` groups.
pub(crate) fn output_buffer_tail_zeroed(
    ctx: &crate::CudaContext,
    groups: usize,
    group_bytes: usize,
    used_bytes: usize,
) -> Result<CudaBuffer> {
    let bytes = groups
        .checked_mul(group_bytes)
        .ok_or_else(|| Error::Other("scratch extent overflow".into()))?;
    let tail = group_bytes
        .checked_sub(used_bytes)
        .ok_or_else(|| Error::Other("scratch used bytes exceed group extent".into()))?;
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() || unsafe { &*inner }.relaxed {
            // A fresh driver allocation still has to establish the tail, but
            // it is not a reused arena, so the payload rows need no clearing.
            let buffer = CudaBuffer::alloc(bytes, ctx.device_id()).map_err(Error::Cuda)?;
            if tail > 0 && groups > 0 {
                buffer
                    .memset_2d_async(0, used_bytes, group_bytes, tail, groups, ctx.stream())
                    .map_err(Error::Cuda)?;
            }
            return Ok(buffer);
        }
        let inner = unsafe { &*inner };
        let buffer = inner.workspace.allocate(bytes, ctx.device_id())?;
        // A virtual (synthetic-address) arena records offsets only; the tail clear is
        // deferred to the real arena rebuilt after the measurement pass.
        if tail > 0 && groups > 0 && !inner.workspace.is_virtual() {
            buffer
                .memset_2d_async(0, used_bytes, group_bytes, tail, groups, ctx.stream())
                .map_err(Error::Cuda)?;
        }
        Ok(buffer)
    })
}

/// Scratch is separate from activation liveness and persistent KV/state. Each
/// stream uses its own block, rounded up to [`PROVIDER_SCRATCH_GRANULARITY`] so
/// per-block overhead stays bounded instead of doubling at power-of-two
/// boundaries. A block is replaced only when it is too small; executions retain
/// their actual block, so growth never invalidates old graphs. Opt-in execution
/// retirement can release obsolete bindings; graphs retain their own references.
///
/// Callers reach this after native prepare already allocated working private
/// scratch, so sharing is an optimization rather than a requirement. If the
/// shared block itself cannot be allocated for lack of device memory, this
/// returns `None` and the execution keeps its private scratch instead of
/// failing prepare; any other allocation error still propagates.
pub(crate) fn provider_scratch(
    ctx: &crate::CudaContext,
    bytes: usize,
) -> Result<Option<CudaBuffer>> {
    if bytes == 0 {
        return Ok(None);
    }
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            return Ok(None);
        }
        let inner = unsafe { &*inner };
        let key = (ctx.device_id(), ctx.stream().handle() as usize);
        let mut scratch = inner.scratch.buffers.borrow_mut();
        if !scratch
            .get(&key)
            .is_some_and(|buffer| buffer.len() >= bytes)
        {
            let capacity = inner.scratch.capacity_for(bytes)?;
            #[cfg(test)]
            let capacity = SCRATCH_ALLOC_OVERRIDE.with(Cell::get).unwrap_or(capacity);
            let Some(buffer) =
                CudaBuffer::try_alloc(capacity, ctx.device_id()).map_err(Error::Cuda)?
            else {
                return Ok(None);
            };
            scratch.insert(key, buffer);
        }
        Ok(scratch.get(&key).cloned())
    })
}

#[cfg(test)]
thread_local! {
    static SCRATCH_ALLOC_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Test hook: replace the byte count of new provider scratch blocks, e.g. with
/// an impossible size to inject a real device out-of-memory failure.
#[cfg(test)]
pub(crate) fn override_provider_scratch_alloc(bytes: Option<usize>) {
    SCRATCH_ALLOC_OVERRIDE.with(|value| value.set(bytes));
}

/// Round `value` up to a multiple of `align` (a power of two), returning an
/// error on overflow.
fn round_up_to(value: usize, align: usize) -> Result<usize> {
    value
        .checked_add(align - 1)
        .map(|end| end & !(align - 1))
        .ok_or_else(|| Error::Other("provider scratch capacity overflow".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_switch_scratch_growth_bounds_pinned_capacity() {
        let pool = ProviderWorkspace {
            geometric_growth: true,
            ..ProviderWorkspace::default()
        };
        let unit = PROVIDER_SCRATCH_GRANULARITY;
        let (mut capacity, mut retained) = (0, 0);
        for request in (1..=128 * unit).step_by(unit / 4) {
            if capacity < request {
                capacity = pool.capacity_for(request).unwrap();
                retained += capacity;
                assert!(retained < 2 * capacity);
            }
            assert!(capacity >= request);
        }
        assert_eq!(
            ProviderWorkspace::default()
                .capacity_for(2 * unit + 1)
                .unwrap(),
            3 * unit
        );
    }

    #[test]
    fn provider_scratch_shares_serial_profiles_isolates_streams_and_keeps_old_blocks() {
        let ctx = crate::CudaContext::new(0).unwrap();
        let other = crate::CudaContext::new(0).unwrap();
        let pool = ProviderWorkspace::default();
        let first = ExecutionSession::with_provider_workspace(
            GraphWorkspace::new(256, 0).unwrap(),
            pool.clone(),
        );
        let second =
            ExecutionSession::with_provider_workspace(GraphWorkspace::new(256, 0).unwrap(), pool);
        let small = first
            .prepare(|| Ok(provider_scratch(&ctx, 257)?.unwrap()))
            .unwrap();
        let same = second
            .prepare(|| Ok(provider_scratch(&ctx, 500)?.unwrap()))
            .unwrap();
        assert_eq!(small.ptr(), same.ptr());
        let separate = second
            .prepare(|| Ok(provider_scratch(&other, 500)?.unwrap()))
            .unwrap();
        assert_ne!(small.ptr(), separate.ptr());
        small
            .copy_from_host_on(&vec![42; small.len()], ctx.stream())
            .unwrap();
        // Exceed the current block's granularity to force it to grow.
        let large = second
            .prepare(|| Ok(provider_scratch(&ctx, PROVIDER_SCRATCH_GRANULARITY + 1)?.unwrap()))
            .unwrap();
        assert_ne!(small.ptr(), large.ptr());
        drop(first);
        drop(second);
        let mut bytes = vec![0; small.len()];
        small.copy_to_host(&mut bytes).unwrap();
        assert!(bytes.iter().all(|&x| x == 42));
    }

    #[test]
    fn measurement_does_not_create_native_resources_and_restores_phase() {
        let stream = crate::CudaStream::new_on(0).unwrap();
        let session = ExecutionSession::with_virtual_capacity(1 << 20).unwrap();
        assert!(!is_measurement());
        let result: Result<()> = session.prepare(|| {
            assert!(is_measurement());
            assert!(!may_prepare_native_resources());
            assert!(CudaBuffer::alloc(32, 0).is_err());
            assert!(CudaBuffer::try_alloc(32, 0).is_err());
            let buffer = session.workspace().allocate(32, 0)?;
            buffer.zero().unwrap();
            buffer.copy_from_host_on(&[1; 32], &stream).unwrap();
            assert!(buffer.copy_to_host(&mut [0; 32]).is_err());
            Err(Error::Other("intentional measurement failure".into()))
        });
        assert!(result.is_err());
        assert!(!is_measurement());
        assert!(session.run(|| Ok(())).is_err());
    }

    #[test]
    fn measurement_restores_phase_after_panic() {
        let session = ExecutionSession::with_virtual_capacity(4096).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = session.prepare(|| {
                assert!(is_measurement());
                panic!("intentional measurement panic");
            });
        }));
        assert!(result.is_err());
        assert!(!is_measurement());
        assert!(!has_active_session());
        session.prepare(|| Ok(())).unwrap();
    }

    #[test]
    fn virtual_arena_rejects_address_space_overflow() {
        assert!(GraphWorkspace::new_virtual(usize::MAX).is_err());
    }

    #[test]
    fn planned_traversal_rejects_missing_and_extra_allocations() {
        let session = ExecutionSession::with_virtual_capacity(4096).unwrap();
        session.workspace().lock_state().unwrap().layout = Some(Arc::new(vec![(256, 0)]));
        assert!(session.prepare(|| Ok(())).is_err());
        assert!(session
            .prepare(|| {
                let _first = session.workspace().allocate(256, 0)?;
                let _extra = session.workspace().allocate(256, 0)?;
                Ok(())
            })
            .is_err());
        session
            .prepare(|| {
                let _first = session.workspace().allocate(256, 0)?;
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn planned_offsets_reject_reuse_while_a_lease_is_live() {
        let arena = GraphWorkspace::new_virtual(4096).unwrap();
        arena.lock_state().unwrap().layout = Some(Arc::new(vec![(1024, 0), (1024, 0)]));
        let first = arena.allocate(1024, 0).unwrap();
        assert!(arena.allocate(1024, 0).is_err());
        drop(first);
        assert!(arena.allocate(1024, 0).is_ok());
    }

    #[test]
    fn planned_offsets_reject_size_and_order_drift() {
        let arena = GraphWorkspace::new_virtual(4096).unwrap();
        arena.lock_state().unwrap().layout = Some(Arc::new(vec![(1024, 0), (512, 1024)]));
        assert!(arena.allocate(512, 0).is_err());
        let first = arena.allocate(1024, 0).unwrap();
        drop(first);
        assert!(arena.allocate(1024, 0).is_err());
        let second = arena.allocate(512, 0).unwrap();
        assert_eq!(second.ptr() as usize, VIRTUAL_ADDRESS_BASE + 1024);
    }

    #[test]
    fn right_sizing_preserves_offsets_when_best_fit_would_change() {
        let mut session = ExecutionSession::with_virtual_capacity(32 * 1024)
            .unwrap()
            .retire_stale_bindings();
        assert!(session.workspace().is_virtual());
        let allocate = |sess: &ExecutionSession| -> Result<[usize; 4]> {
            let arena = sess.workspace();
            let a = arena.allocate(3072, 0)?;
            let base = a.ptr() as usize;
            let b = arena.allocate(1792, 0)?;
            let b_offset = b.ptr() as usize - base;
            drop(b);
            let c = arena.allocate(1280, 0)?;
            let c_offset = c.ptr() as usize - base;
            drop(a);
            // Shrinking the arena leaves a 512-byte hole after C. Best fit
            // would choose that hole over offset 0 if the layout were lost.
            let d = arena.allocate(256, 0)?;
            Ok([0, b_offset, c_offset, d.ptr() as usize - base])
        };
        let mut traversals = Vec::new();
        let prepared = session
            .prepare_right_sized(0, |sess| {
                let offsets = sess.prepare(|| allocate(sess))?;
                traversals.push(offsets);
                Ok(offsets)
            })
            .unwrap();
        let expected = [0, 3072, 3072, 0];
        assert_eq!(traversals, [expected, expected]);
        assert_eq!(prepared, expected);
        assert!(!session.workspace().is_virtual());
        assert!(session.inner.retire_stale_bindings);
        assert_eq!(session.capacity(), 4864);
        assert_eq!(session.used(), 4864);
        assert_eq!(session.run(|| allocate(&session)).unwrap(), expected);
    }

    #[test]
    fn zero_byte_layout_rebuilds_minimum_real_arena() {
        let mut session = ExecutionSession::with_virtual_capacity(4096).unwrap();
        session
            .prepare_right_sized(0, |sess| {
                sess.prepare(|| {
                    let _empty = sess.workspace().allocate(0, 0)?;
                    Ok(())
                })
            })
            .unwrap();
        assert!(!session.workspace().is_virtual());
        assert_eq!(session.capacity(), WORKSPACE_ALIGNMENT);
        assert_eq!(session.used(), 0);
    }

    #[test]
    fn synthetic_views_lie_outside_real_address_space() {
        let arena = GraphWorkspace::new_virtual(4096).unwrap();
        let view = arena.allocate(256, 0).unwrap();
        assert!(is_synthetic_address(view.ptr() as usize));
        let real = CudaBuffer::alloc(256, 0).unwrap();
        assert!(!is_synthetic_address(real.ptr() as usize));
    }

    #[test]
    fn right_sizing_requires_a_virtual_arena() {
        let mut session = ExecutionSession::with_capacity(4096, 0).unwrap();
        let calls = Cell::new(0);
        let result = session.prepare_right_sized(0, |sess| {
            calls.set(calls.get() + 1);
            sess.prepare(|| Ok(()))
        });
        assert!(result.is_err());
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn right_sizing_keeps_prepare_pinning() {
        let mut session = ExecutionSession::new_pinning_prepared_buffers(
            GraphWorkspace::new_virtual(4096).unwrap(),
        );
        session
            .prepare_right_sized(0, |sess| {
                sess.prepare(|| {
                    let _buffer = sess.workspace().allocate(256, 0)?;
                    Ok(())
                })
            })
            .unwrap();
        assert!(!session.workspace().is_virtual());
        assert!(session.inner.pin_prepared_buffers);
        assert!(!session.inner.retire_stale_bindings);
    }

    #[test]
    fn measurement_rejects_host_uploads_into_real_memory() {
        let stream = crate::CudaStream::new_on(0).unwrap();
        let real = CudaBuffer::alloc(256, 0).unwrap();
        let session = ExecutionSession::with_virtual_capacity(4096).unwrap();
        session
            .prepare(|| {
                let synthetic = session.workspace().allocate(256, 0)?;
                synthetic.copy_from_host_on(&[1; 16], &stream).unwrap();
                assert!(real.copy_from_host_on(&[1; 16], &stream).is_err());
                // Device-side fills are skipped; the real traversal repeats them.
                real.zero().unwrap();
                Ok(())
            })
            .unwrap();
        real.copy_from_host_on(&[1; 16], &stream).unwrap();
    }

    #[test]
    fn device_work_entry_points_panic_during_measurement() {
        let session = ExecutionSession::with_virtual_capacity(4096).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Result<()> = session.prepare(|| {
                let buffer = session.workspace().allocate(256, 0)?;
                // Zero elements: even without the backstop nothing is written.
                unsafe {
                    crate::ffi::abi::elementwise::apxinf_elementwise_fill_zero(
                        buffer.ptr(),
                        0,
                        0,
                        std::ptr::null_mut(),
                    );
                }
                Ok(())
            });
        }));
        let message = result.unwrap_err();
        let message = message
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(
            message.contains("apxinf_elementwise_fill_zero"),
            "{message}"
        );
        assert!(!is_measurement());
    }
}
