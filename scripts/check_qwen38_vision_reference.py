#!/usr/bin/env python3
"""Triangulate native visual features against several explicit reference paths.

Requires torch, transformers, safetensors and numpy. Reuse the checkpoint and
evidence emitted by packed_images_equal_independent_prepared_visual_encoding.
The 2%/0.999 defaults are diagnostic criteria, not official model quality limits.
No native output is used as a model input, and no weights/precision are changed.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--references', nargs='+', default=['fp32_cpu', 'bf16_eager', 'bf16_sdpa'],
                        choices=['fp32_cpu', 'bf16_eager', 'bf16_sdpa'])
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--max-relative-l2', type=float, default=0.02)
    parser.add_argument('--min-cosine', type=float, default=0.999)
    parser.add_argument('--enforce', action='store_true', help='Fail if any requested native/reference pair misses the diagnostic criteria')
    args = parser.parse_args()
    if args.threads < 1 or args.max_relative_l2 < 0 or not -1 <= args.min_cosine <= 1:
        parser.error('invalid threads or diagnostic criteria')

    import numpy as np
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if any(name.startswith('bf16') for name in args.references) and not torch.cuda.is_available():
        parser.error('BF16 reference paths require CUDA; use --references fp32_cpu on a CPU host')

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    cases, identity = [], []
    for path in sorted(args.evidence.glob('*-metadata.json')):
        name = path.name.removesuffix('-metadata.json')
        meta = json.loads(path.read_text())
        pixels_file = args.evidence / (name + '-input.bf16')
        native_file = args.evidence / (name + '-native.f32')
        grid = meta['grids']
        if not grid or any(t != 1 or h <= 0 or w <= 0 for t, h, w in grid):
            raise ValueError(f'{name}: reference requires independent still-image grids')
        patches = sum(t * h * w for t, h, w in grid)
        if meta['shape'] != [patches, 1536]:
            raise ValueError(f'{name}: patch shape does not match grids')
        raw = np.fromfile(pixels_file, dtype='<u2').reshape(meta['shape'])
        native = np.fromfile(native_file, dtype='<f4').reshape(meta['output_shape']).astype(np.float64)
        if not np.isfinite(native).all():
            raise ValueError(f'{name}: nonfinite native output')
        cases.append((name, meta, torch.from_numpy(raw).view(torch.bfloat16), native))
        identity.append({'case': name, 'grid': grid, 'metadata_sha256': digest(path),
                         'input_sha256': digest(pixels_file), 'native_sha256': digest(native_file)})
    if not cases:
        parser.error('evidence contains no *-metadata.json cases')

    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True).vision_config
    config._attn_implementation = 'eager'
    model = Qwen3_5VisionModel(config).float().eval()
    index_path = args.checkpoint / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())['weight_map']
    state = {}
    shards = sorted({file for key, file in index.items() if key.startswith('model.visual.')})
    for shard in shards:
        with safe_open(args.checkpoint / shard, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key.startswith('model.visual.'):
                    state[key.removeprefix('model.visual.')] = handle.get_tensor(key)
    model.load_state_dict(state, strict=True)
    del state
    report = {'checkpoint': str(args.checkpoint.resolve()), 'index_sha256': digest(index_path),
              'config_sha256': digest(args.checkpoint / 'config.json'),
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'vision_config': config.to_dict(), 'cases': identity,
              'diagnostic_criteria': {'max_relative_l2': args.max_relative_l2,
                                      'min_cosine': args.min_cosine,
                                      'scope': 'diagnostic only; not an official Qwen quality threshold'},
              'native_comparisons': [], 'reference_comparisons': []}

    def metrics(actual, reference):
        norm = np.linalg.norm(reference)
        product = np.linalg.norm(actual) * norm
        finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
        relative = float(np.linalg.norm(actual - reference) / norm) if norm else None
        cosine = float(np.sum(actual * reference) / product) if product else None
        return {'finite': finite, 'relative_l2': relative, 'cosine': cosine,
                'within_diagnostic_criteria': finite and relative is not None and cosine is not None
                and relative <= args.max_relative_l2 and cosine >= args.min_cosine}

    references = {}
    for label in dict.fromkeys(args.references):
        device, dtype, attention = {
            'fp32_cpu': ('cpu', torch.float32, 'eager'),
            'bf16_eager': ('cuda', torch.bfloat16, 'eager'),
            'bf16_sdpa': ('cuda', torch.bfloat16, 'sdpa'),
        }[label]
        model = model.to(device=device, dtype=dtype)
        model.config._attn_implementation = attention
        outputs = {}
        for name, meta, pixels, native in cases:
            input_tensor = pixels.to(device=device, dtype=dtype)
            offset, pieces = 0, []
            with torch.inference_mode():
                for grid in meta['grids']:
                    count = grid[0] * grid[1] * grid[2]
                    output = model(input_tensor[offset:offset + count],
                                   grid_thw=torch.tensor([grid], device=device)).pooler_output
                    pieces.append(output.float().cpu())
                    offset += count
            reference = torch.cat(pieces).numpy().astype(np.float64)
            if native.shape != reference.shape:
                raise ValueError(f'{name}: native/reference shape mismatch')
            outputs[name] = reference
            report['native_comparisons'].append({'case': name, 'reference': label, **metrics(native, reference)})
        references[label] = outputs
        print(f'Completed {label}: {len(cases)} cases', flush=True)

    labels = list(references)
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            for name in references[left]:
                report['reference_comparisons'].append({'case': name, 'left': left, 'right': right,
                    **metrics(references[left][name], references[right][name])})
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report['native_comparisons'], indent=2))
    if args.enforce and not all(row['within_diagnostic_criteria'] for row in report['native_comparisons']):
        raise SystemExit('Native/reference diagnostic criteria were not met; see the complete report')


if __name__ == '__main__':
    main()
