#!/usr/bin/env python3
"""Replay fixed image/text requests against an OpenAI-compatible endpoint.

Start/prewarm the server separately. Normal runs must disable online tuning.
Use the same checkpoint, image bytes, generation settings and recipe set for A/B.
This reports HTTP latency, not GPU kernel time or decode TPOT.
"""
import argparse
import base64
import hashlib
import json
import mimetypes
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--model', default='qwen27b')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--images', nargs='+', type=Path)
    inputs.add_argument('--dataset-manifest', type=Path,
                        help='BLINK manifest with cases, files and local JPEG paths; evaluates each case once')
    parser.add_argument('--prompt', default='Describe these images in their input order.')
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--recipes', type=Path, help='Local server recipe directory; audited before/after')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.max_tokens < 1:
        parser.error('warmups must be nonnegative; repeats/max-tokens must be positive')
    def image_part(path):
        mime = mimetypes.guess_type(path)[0]
        if mime not in ('image/png', 'image/jpeg'):
            parser.error('images must be PNG or JPEG files')
        data = path.read_bytes()
        return ({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}},
                {'file': str(path), 'sha256': hashlib.sha256(data).hexdigest()})

    def payload(content, prompt):
        return json.dumps({'model': args.model, 'messages': [{'role': 'user', 'content':
                           content + [{'type': 'text', 'text': prompt}]}],
                           'temperature': 0, 'enable_thinking': False,
                           'max_tokens': args.max_tokens}).encode()

    cases, identity = [], []
    if args.dataset_manifest:
        manifest = json.loads(args.dataset_manifest.read_text())
        root = args.dataset_manifest.parent.resolve()
        expected = {entry['file']: entry['sha256'] for entry in manifest['files']}
        for row in manifest['cases']:
            content = []
            for name in row['images']:
                path = (root / name).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f'image outside dataset directory: {name}')
                part, item = image_part(path)
                if item['sha256'] != expected[name]:
                    raise ValueError(f'image hash mismatch: {name}')
                content.append(part)
            cases.append({'id': row['idx'], 'answer': row['answer'],
                          'payload': payload(content, row['prompt'] + '\nAnswer with only the option letter, A or B.')})
        identity = {k: manifest[k] for k in ('dataset', 'revision', 'config', 'split', 'files')}
    else:
        parts = [image_part(path) for path in args.images]
        identity = [item for _, item in parts]
        cases = [{'payload': payload([part for part, _ in parts], args.prompt)}]
    if not cases:
        parser.error('dataset contains no cases')
    def recipes():
        if args.recipes is None:
            return None
        files = sorted(args.recipes.rglob('*.recipe'))
        if not files:
            raise RuntimeError('recipe directory has no prepared records')
        digest = hashlib.sha256()
        for path in files:
            digest.update(str(path.relative_to(args.recipes)).encode())
            digest.update(path.read_bytes())
        return {'records': len(files), 'sha256': digest.hexdigest()}
    report = {'model': args.model, 'input_identity': identity, 'warmups': args.warmups,
              'repeats': args.repeats, 'recipes_before': recipes(), 'requests': []}
    runs = [(True, cases[0])] * args.warmups + [(False, case) for case in
            (cases if args.dataset_manifest else cases * args.repeats)]
    for warmup, case in runs:
        start = time.perf_counter()
        request = urllib.request.Request(args.url, case['payload'], {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f'HTTP {error.code}: {error.read().decode()}') from error
        entry = {'warmup': warmup, 'seconds': time.perf_counter() - start,
                 'usage': result['usage'], 'choices': result['choices']}
        if args.dataset_manifest:
            text = result['choices'][0]['message']['content'].strip().upper().strip('(). ')
            entry.update(id=case['id'], answer=case['answer'],
                         prediction=text if text in ('A', 'B') else '')
            entry['correct'] = entry['prediction'] == case['answer'].strip('()')
        report['requests'].append(entry)
        args.output.write_text(json.dumps(report, indent=2))
    scored = [r for r in report['requests'] if not r['warmup']]
    report['http_median_seconds'] = statistics.median(r['seconds'] for r in scored)
    report['recipes_after'] = recipes()
    if args.dataset_manifest:
        report['score'] = {'correct': sum(r['correct'] for r in scored), 'n': len(scored),
                           'invalid_answers': sum(not r['prediction'] for r in scored)}
    else:
        report['repeatable_output'] = all((r['choices'], r['usage']) == (scored[0]['choices'], scored[0]['usage']) for r in scored)
    report['recipes_unchanged'] = report['recipes_before'] == report['recipes_after']
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'requests'}, indent=2))
    if not report['recipes_unchanged'] or not report.get('repeatable_output', True):
        raise RuntimeError('recipes or generated output changed during measurement')


if __name__ == '__main__':
    main()
