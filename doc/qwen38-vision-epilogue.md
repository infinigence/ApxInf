# Qwen27B BF16 vision epilogue — 2026-12-14

Integration into PR280: these measurements remain bound to the baseline and
binaries recorded below. The current PR contains later ownership/input-contract
repairs and the `cuda_qwen35moe` family name; adding this optimization does not
re-qualify the historical timings or establish combined/latest-head HTTP gains.

The BF16 `GemmBiasGelu` vendor postprocessor now handles eight consecutive
columns per thread with 16-byte loads/stores and one block per row. It keeps
bias addition and GELU-tanh in FP32 until the final BF16 store. Eligibility is
unquantized BF16 inputs/weights/output, a BF16 intermediate projection, ordinary
row layout, unit alpha/output scale, width divisible by eight, and 16-byte
aligned projection/bias/output. Other bindings keep their existing path.
The GEMM implementation, image processing and activation formulas are unchanged.

`APXINF_GEMM_BIAS_GELU_SCALAR=1` selects the original postprocessor for A/B.
`qwen38/vision` is the NVTX range covering the native visual traversal.

## Model measurements

Thor-1, SM110 / 20 SM, CUDA 13.0, cuBLASLt 130000. Checkpoint:
`Qwen3.8-27B-NVFP4`; vision BF16, language NVFP4/FP8, KV BF16, no MTP.
GPU/CPU/EMC fixed at 1575/2601/4266 MHz and restored afterwards. All requests
use CUDA preprocessing, greedy generation, thinking disabled and eight output
tokens. Each arm uses two warmups and ten measured requests; arm order is
scalar, packed8, packed8, scalar. Medians below pool the twenty measured
requests per mode. They include HTTP, warmed RGB decoding, image preparation,
visual encoding, language prefill and generation, excluding model loading and
separate autotuning.

| Input | TTFT scalar → packed8 | Reduction | Complete response scalar → packed8 | Reduction |
|---|---:|---:|---:|---:|
| 1280×720 red + 720×1280 blue | 721.48 → 693.01 ms | 3.95% | 1178.79 → 1151.36 ms | 2.33% |
| Natural image pair | 304.54 → 293.75 ms | 3.54% | 758.66 → 748.77 ms | 1.30% |

Both directions improve: complete-response reductions are 2.71%/2.14% for
large images and 1.38%/1.34% for natural images. The natural pair reuses
`val_Multi-view_Reasoning_1` from BLINK revision
`a3666eb249237ba3d5eca8db21176cc47967e040`, with a simple description prompt.
This is one latency input, not a BLINK accuracy score.

Single 256×256 images have 12.6% baseline response drift and are excluded.
Two 256×256 images improve the response median by only 0.29%, below the 0.44%
baseline drift, so no clear complete-response benefit is claimed there.
These results do not qualify other Qwen families or the separate 35B MoE code.

## Preservation and attribution

Representative operator checks cover rows 4/256/640/2500 at width 4304 and
additional widths 1152/4608: bitwise preservation, finite outputs, output
canaries, read-only input/bias, and CUDA Graph capture/replay pass. Real-weight
visual intermediate tensors and shape files match bitwise for small and large
image pairs. All measured HTTP response text and token usage match.

The2026-12-16 follow-up also tests the shared BF16 `GemmBiasGelu` entry on
Thor-1 at widths512/1152/4096/4304/4608, plus4097 columns and an unaligned bias
view for the scalar fallbacks. The maintained `vision_epilogue` test checks
against an independent dyadic-input/F64-dot GELU reference (at most one BF16
ULP), output canaries, unchanged inputs/weights/bias and Graph replay. It
covers representative bindings used outside Qwen27B; it does not establish
whole-model accuracy or performance for those callers.

Paired Nsight Systems traces of the large pair, after two warmups, show 54
visual postprocessors per request: their combined GPU duration falls from
40.684 to 13.268 ms. The visual NVTX interval falls from 217.910 to 191.556 ms.
This explains the approximately 27 ms model reduction; profiler intervals are
not substituted for the formal HTTP measurements. SASS confirms 128-bit
loads/stores; register use is 40/thread in both kernels. Operator Graph-event
screening is 3.03–6.64× faster at representative sizes, not a model speedup.

One further same-binary replay enables both `APXINF_GEMM_REPORT` and
`APXINF_ATTENTION_REPORT`. Each mode emits 1690 preparation records: 38 disk
recipes and 1652 memory recipes, with identical provider/config selections and
no fallback. All 71 recipe files remain unchanged. Natural-pair response
latency improves by 1.14% in this replay. Its first large-image baseline drifts
upwards, so the apparent larger gain from that replay is excluded.
`APXINF_REQUIRE_RECIPES` is not a supported main-runtime switch and is not used
as evidence of recipe hits.

Base revision: `5f8f684f55b62afb460944ca4ff07548071a7415`.
Measured binary SHA256:
`cec6cedfdcd311fcc4822daaa5582dfc4876972622658ac22f12e7ac07dfda7d`.
Aggregate recipe SHA256 (sorted relative filename bytes followed by file bytes):
`4273e731802f2bde7c66df5eb09d3a905c74911d03909571a9b93929c408d9d7`.
Native-regression preservation does not establish independent-framework parity;
see the existing [reference limitations](qwen38-multimodal-validation.md).

## Reproduction

Acquire the board lease before building/running. Fix clocks for the comparison
and restore the prior policy afterwards. Build with `cargo build --release
--features cuda,server`. Start this server once with `--autotune` to prepare the
union of input shapes, then restart without that flag for each measured arm:

```bash
APXINF_GEMM_REPORT=1 APXINF_ATTENTION_REPORT=1 \
APXINF_GEMM_BIAS_GELU_SCALAR=1 ./target/release/apxinf serve \
    --model <checkpoint> --model-name qwen38 --served-model-name qwen27b \
    --model-variant auto --device cuda:0 --port 18964 \
    --encoder-cache-budget-bytes 0 \
    --max-input-tokens 8192 --max-output-tokens 16 \
    --tuning-dir <absolute-prepared-recipe-directory>
```

Disable encoder caching during recipe preparation and both measured arms so
repeated images still execute the vision tower after warmup.
Remove `APXINF_GEMM_BIAS_GELU_SCALAR` for packed8. Keep the binary, images,
prompt, precision and recipe files fixed. Check preparation reports contain
only `source=recipe`/`source=memory-recipe`, and hash recipes before and after.
Replay in A→B→B→A order and reject cases with baseline drift comparable to the
effect. For the synthetic pair, save plain RGB red/blue PNGs at the sizes in
the table. This client measures receipt of first nonempty SSE content and the
complete response, rather than the initial role-only SSE event:

```python
# python3 client.py red-1280x720.png blue-720x1280.png
import base64, json, mimetypes, statistics, sys, time, urllib.request
parts = []
for path in sys.argv[1:]:
    with open(path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode()
    mime = mimetypes.guess_type(path)[0]
    parts.append({'type': 'image_url', 'image_url': {
        'url': f'data:{mime};base64,{encoded}'}})
parts.append({'type': 'text', 'text': 'Describe the images briefly.'})
payload = {'model': 'qwen27b', 'messages': [{'role': 'user', 'content': parts}],
           'temperature': 0, 'enable_thinking': False, 'max_tokens': 8,
           'stream': True, 'stream_options': {'include_usage': True}}
rows = []
expected = None
for i in range(12):
    req = urllib.request.Request('http://127.0.0.1:18964/v1/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = None
    text, usage = '', None
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            item = json.loads(data)
            usage = item.get('usage') or usage
            for choice in item.get('choices', []):
                chunk = choice.get('delta', {}).get('content') or ''
                if chunk and first is None:
                    first = time.perf_counter()
                text += chunk
    end = time.perf_counter()
    assert first is not None
    identity = (text, usage)
    assert expected is None or identity == expected
    expected = identity
    if i >= 2:
        rows.append({'ttft_ms': (first-start)*1000, 'total_ms': (end-start)*1000})
print(json.dumps({'samples': rows, 'text': text, 'usage': usage,
    'median': {key: statistics.median(row[key] for row in rows) for key in rows[0]}}, indent=2))
```
