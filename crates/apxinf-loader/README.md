# Streaming expert weights

The optional `expert-cache` feature adds a per-layer slot map and checked
parallel reads to `apxinf-loader`. The model still chooses experts, owns the
weight and scale buffers, and schedules device work. Enabling the feature alone
does not change model selection or inference.

For the DeepSeek V4.1 Flash oQ4e layout, create one
`ExpertSlots::new(384, 40, 24)?` per layer. A six-row verification step can
contain 36 routed IDs. If 12 of 36 distinct experts are resident, one fill
loads the remaining 24. With 25 misses, two fills load 24 and 1. Repeated
IDs share a slot and keep their positions in the returned vector.

## Integration

1. Bind one cache to one immutable checkpoint, layer and set of slot buffers.
   Pass already routed IDs to `ensure`. Use `Phase::Decode` for speculative
   verification, including wide steps. Use `Phase::Prefill` for prompt loading.
2. In the callback, wait for previous device consumers before overwriting
   any slot. Give one component exclusive ownership of writes. Drain any
   outstanding prefetch before transferring that ownership.
3. For each `Fill`, look up the expert's weight and scale extents in the
   validated index. For this layout each expert has three projections with
   two slices each. Build one `ExpertSlice` per extent with the exact target
   length, read-only `MappedFile` shard, offset and expected CRC32. Call `read_checked`
   and propagate its result. It validates the byte ranges before writing,
   then checks and copies slices in the current Rayon pool. CRC32 detects accidental corruption.
4. Submit the returned slot indices in route order. Keep them only until
   the next call on this layer. On error discard all attempted writes.
   Hits stay resident, evicted entries stay invalid, and a retry reloads
   every missing slice. Recreate the cache on buffer replacement or resize.

The eviction score combines recent and sustained use with half-lives of
8 and 64 calls. Each distinct expert receives one observation per call.
A prefill touching more distinct experts than the batch limit contributes
one eighth of an observation. Decode always contributes a full observation.
Ties evict the least recently used unprotected expert. Failed fills count
as access attempts but never publish partial weights.

## Verification

Run the portable tests with

```sh
cargo test --locked -p apxinf-loader --features expert-cache
```

The [integration tests](tests/experts.rs) cover bounded fills, route order,
failure recovery and checked reads from multiple mapped shards. A model runtime
must separately validate its checkpoint layout, device synchronization and
generation outputs.
