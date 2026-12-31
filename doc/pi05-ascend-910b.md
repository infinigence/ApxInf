# PI0.5 on Ascend 910B

The fastest validated builds for the three-view Ascend 910B4-1 workload use
CANN 9.0.0. Build each feature separately.

| Model variant | Cargo feature | Workflow source | Host-to-host p50 |
| --- | --- | --- | --- |
| `int8_dynamic` | `ascend-910b-selective-int8` | Round 238, `0b1b7c3a` | 30.762 and 30.975 ms |
| `bf16` | `ascend-910b-bf16` | Round 65, published as `87a930c` | 43.019 and 43.169 ms |

The table reports the original workflow source measurements. Each workflow run used batch 1, three 224×224 views, 183 tokens, 10 Euler
steps, 10 warmups and 100 timed graph-mode requests.
INT8 uses the Selective-99 W8A8 recipe with dynamic activation quantization
and a BF16 action expert. Use the checkpoint and fixed action reference for
the selected variant.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
feature=ascend-910b-selective-int8
variant=int8_dynamic
# For BF16, use feature=ascend-910b-bf16 and variant=bf16.
: "${PI05_INPUTS:?Set PI05_INPUTS to the fixture directory for the variant}"
cargo build --locked --release -p apxinf-model --features "$feature" --example pi05_ascend_bench
"${CARGO_TARGET_DIR:-target}/release/examples/pi05_ascend_bench" "$PI05_INPUTS/checkpoint" \
  --device 0 --model-variant "$variant" --token-count 183 --warmup 10 --iterations 100 \
  --image-input patches --images-u8 "$PI05_INPUTS/images_u8.bin" \
  --token-ids-u32le "$PI05_INPUTS/tokens183.bin" \
  --noise-bf16-u16le "$PI05_INPUTS/noise_bf16_u16le.bin" \
  --reference-actions-f32 "$PI05_INPUTS/reference-actions.f32" \
  --max-rel-l2 0.05 --max-abs-error 0.05
```

The checkpoint config determines camera count and denoise steps. The benchmark
times the public host-input to host-output request, including input updates and
action transfer. RGB-to-patch preparation runs before timing in patch-input
mode. Check that the JSON reports `execution == "graph"` and
`validation.correct == true`. The INT8 workflow also requires cosine
similarity of at least 0.999 against its fixed reference.

## Denoising schedule

The Ascend PI0.5 loader reads `denoise_solver`, `num_inference_steps`
(alias `num_flow_steps`) and `flow_start_time` from the checkpoint directory's
`config.json`. Omitted fields default to Euler, 10 steps and a start time
of 1.0. The solver setting is configuration metadata alongside
`model.safetensors`. Passing `config_json` to Python replaces the disk JSON.
Explicit load keywords take precedence over either JSON source.

```python
runner = apxinf_py.ModelRunner.load(
    "pi05",
    "checkpoint/model.safetensors",
    device="npu:0",
    model_variant="int8_dynamic",
    denoise_solver="ab2",
    num_flow_steps=6,
    flow_start_time=1.0,
)
```

Euler accepts one or more steps. AB2 accepts two or more and starts with an
Euler update. Both use uniform steps from `flow_start_time` in `(0, 1]` to zero.
The schedule is set when loading the model. The loaded runner exposes
`denoise_solver`, `num_flow_steps` and `flow_start_time` for inspection.

The same keywords work with `AutoPolicy.from_pretrained` for Ascend PI0.5.
For in-process LIBERO evaluation use `--denoise-solver ab2 --num-flow-steps 6`.
For one-step warm start, use `--denoise-solver euler --warm-start` to
enable the evaluator's action cache. By default, it uses one step and
starts at 0.5 with an equal blend of cached actions and new noise.

## LIBERO fixed prefix bucket

Set `libero_fixed_prefix: true` and `libero_single_graph: true` in the
checkpoint JSON to reuse one prepared shape across prompt lengths. Provide
three 224×224 camera slots, with the two live cameras first, and 1–183 text
tokens. The third physical camera slot is masked. The action horizon is 50.
Use `ascend-910b-bf16` for BF16 or `ascend-910b-selective-int8` for
`int8_dynamic`. Both flags default to false.

The physical prefix stays at 951 rows. Each request updates the prefix mask,
valid prefix length and action RoPE tables before replay. Action keys occupy
slots 951–1000. BF16 uses a single replay region and selective INT8 uses a
staged replay plan. Activation dumps and calibration require the
variable-length path.

For the 910B1 configuration, load CANN 9.2.0 and set
`APXINF_ASCEND_SOC=Ascend910B1` when building. This selects the B1 device check
for the packed BF16 kernels and the B1 build and dispatch for selective INT8.
The fixed graph closed-loop evaluation on this configuration used 400 LIBERO
episodes per variant and replan 10.

| Variant | Solver | Successful episodes |
| --- | --- | ---: |
| BF16 | Euler 10 | 389/400 |
| Selective INT8 | Euler 10 | 389/400 |
| Selective INT8 | AB2 6 | 392/400 |

An INT8 Euler 10 request from LIBERO-10 task 8, initial state 6, reproduced
a gripper sign change against the previous variable-length replay plan. The
fixed graph results above are specific to 910B1.
