#!/usr/bin/env python3
"""Guard the shared MiniMax-H3 scaffolding; both families consume it and it must not name either family."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1] / 'crates/apxinf-model/src/cuda_minimax_h3_shared'


def production(path):
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', path.read_text(), flags=re.S)
    while match := re.search(r'#\[cfg\(test\)\]\s*mod\s+\w+\s*\{', text):
        end, depth = match.end(), 1
        while depth and end < len(text):
            depth += (text[end] == '{') - (text[end] == '}')
            end += 1
        text = text[:match.start()] + text[end:]
    return text


def check(root):
    errors = []
    required = {'mod.rs', 'backend.rs', 'geometry.rs', 'package.rs', 'profile.rs', 'noise.rs',
                'model/mod.rs', 'model/rope.rs', 'model/transfer.rs',
                'model/blocks/mod.rs', 'model/blocks/util.rs', 'model/blocks/text.rs', 'model/blocks/refiner.rs',
                'weights/mod.rs', 'weights/host.rs', 'weights/bf16.rs', 'weights/text.rs'}
    actual = {str(p.relative_to(root)) for p in root.rglob('*.rs')}
    if actual != required:
        errors.append(f'shared layout: missing={sorted(required-actual)}, unexpected={sorted(actual-required)}')
        return errors
    for p in root.rglob('*.rs'):
        text = production(p)
        name = str(p.relative_to(root))
        if re.search(r'\bunsafe\b|::ffi\b', text):
            errors.append(f'{name}: use safe backend APIs')
        if p.name != 'backend.rs' and re.search(r'\bapxinf_cuda(?:_new)?::', text):
            errors.append(f'{name}: import CUDA through backend.rs')
        # The dependency runs one way: both families import this module, so it must not name either of them.
        if re.search(r'\bcrate::cuda_minimax_h3(?:_image)?\b', text):
            errors.append(f'{name}: shared scaffolding must not depend on a family')
        if name.startswith('weights/') and re.search(r'\bfn\s+(forward|decode|denoise_step)\b', text):
            errors.append(f'{name}: weights own no activation computation')
        if name.startswith('model/blocks/') and re.search(r'\bTokenizer\b|\bstd::fs\b|\bFile::open\b', text):
            errors.append(f'{name}: blocks take prepared tensors, not files or tokenizers')
        if name in {'package.rs', 'profile.rs', 'geometry.rs', 'noise.rs'} and re.search(
            r'\b(backend|CudaBuffer|CudaContext)\b', text
        ):
            errors.append(f'{name}: host-only scaffolding is device independent')
    backend = production(root / 'backend.rs')
    if re.search(r'\b(fn|impl|struct|enum)\b', backend):
        errors.append('backend.rs: only safe API reexports belong here')
    host = production(root / 'weights/host.rs')
    if re.search(r'\b(backend|CudaBuffer|CudaContext|Device|upload)\b', host):
        errors.append('weights/host.rs: host storage must not own device representation')
    return errors


if __name__ == '__main__':
    errors = check(ROOT)
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        sys.exit(1)
    print('MiniMax-H3 shared module ownership checks passed')
