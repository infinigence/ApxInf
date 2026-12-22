#!/usr/bin/env python3
"""Measure a fixed ABC HTTP request with encoder caching off or partial hits.

Partial mode seeds AB outside each timed request. Use a retained byte budget
that fits exactly two equal-sized image features so C is absent every time.
Uncached mode repeats ABC on the fully prepared path, a conservative baseline.
Start the same binary separately with frozen recipes and no online autotuning.
"""
import argparse
import base64
from collections import Counter
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import statistics
import time
import urllib.request

TRACE_PREFIX = 'qwen38_encoder_cache '


def recipe_identity(directory):
    files = sorted(directory.rglob('*.recipe'))
    if not files:
        raise RuntimeError('no prepared recipes')
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return {'records': len(files), 'sha256': digest.hexdigest()}


def recipe_sources(log):
    # Preparation can precede the first HTTP request. Graph replays need not
    # emit another selection, so inspect the entire dedicated server log.
    counts = {'gemm': Counter(), 'attention': Counter()}
    with log.open() as source:
        for line in source:
            match = re.search(r'\[apxinf-(gemm|attention)\]', line)
            if match:
                selection = re.search(r'\bsource=(\S+)', line)
                counts[match[1]][selection[1] if selection else 'unknown'] += 1
    return counts


def check_recipe_sources(counts):
    for operator, sources in counts.items():
        if not sources:
            raise RuntimeError(f'no {operator} selections; enable APXINF_{operator.upper()}_REPORT=1')
        unexpected = set(sources) - {'recipe', 'memory-recipe'}
        if unexpected:
            raise RuntimeError(f'{operator} used non-frozen sources: {sorted(unexpected)}')


class Workload:
    def __init__(self, images, model='qwen27b', max_tokens=32):
        if len(images) != 3:
            raise ValueError('exactly three distinct fixed image files are required')
        self.parts, self.identity = [], []
        for path in images:
            data = Path(path).read_bytes()
            mime = mimetypes.guess_type(path)[0]
            if mime not in ('image/jpeg', 'image/png'):
                raise ValueError('only JPEG/PNG fixtures are supported')
            self.parts.append({'type': 'image_url', 'image_url': {
                'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}})
            self.identity.append({'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()})
        if len({row['sha256'] for row in self.identity}) != 3:
            raise ValueError('fixture images must be different')
        self.model, self.max_tokens = model, max_tokens

    def payload(self, kind):
        prompt = {'type': 'text', 'text': 'Describe each image briefly in input order.'}
        if kind == 'multiturn':
            messages = [
                {'role': 'user', 'content': self.parts[:2] + [prompt]},
                {'role': 'assistant', 'content': 'I have seen the first two images.'},
                {'role': 'user', 'content': self.parts[2:] + [{
                    'type': 'text', 'text': 'Here is one more image. Describe all three in order.'}]},
            ]
        else:
            messages = [{'role': 'user', 'content': self.parts[:2 if kind == 'seed' else 3] + [prompt]}]
        result = {'model': self.model, 'messages': messages, 'max_tokens': self.max_tokens,
                  'temperature': 0, 'enable_thinking': False}
        if kind == 'stream':
            result.update(stream=True, stream_options={'include_usage': True})
        return result


def call(url, payload, log=None):
    offset = log.stat().st_size if log else 0
    body = json.dumps(payload, separators=(',', ':')).encode()
    request = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
    started = time.perf_counter()
    first_token_seconds = None
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=900) as response:
        if payload.get('stream'):
            content, finish, usage, done = [], None, None, False
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                raw = line[6:].strip()
                if raw == b'[DONE]':
                    done = True
                    break
                event = json.loads(raw)
                if event.get('error'):
                    raise RuntimeError(event['error'])
                usage = event.get('usage') or usage
                for choice in event.get('choices', []):
                    text = choice.get('delta', {}).get('content') or ''
                    if text and first_token_seconds is None:
                        first_token_seconds = time.perf_counter() - started
                    content.append(text)
                    finish = choice.get('finish_reason') or finish
            if not done or finish is None or usage is None:
                raise RuntimeError('incomplete SSE output, finish reason or usage')
            signature = {'content': ''.join(content), 'finish_reason': finish, 'usage': usage}
        else:
            result = json.loads(response.read())
            choice = result['choices'][0]
            signature = {'content': choice['message'].get('content') or '',
                         'finish_reason': choice['finish_reason'], 'usage': result['usage']}
    seconds = time.perf_counter() - started
    traces = []
    if log:
        # The model emits its event before producing the HTTP result.
        with log.open() as source:
            source.seek(offset)
            traces = [json.loads(line.split(TRACE_PREFIX, 1)[1]) for line in source
                      if TRACE_PREFIX in line]
        if len(traces) != 1 or not traces[0]['ok']:
            raise RuntimeError(f'expected one successful encoder event, got {traces}')
    return {'seconds': seconds, 'first_token_seconds': first_token_seconds,
            'signature': signature, 'encoder': traces[0] if traces else None,
            'payload_sha256': hashlib.sha256(body).hexdigest()}


def run(args):
    workload = Workload(args.images, args.model, args.max_tokens)
    before = recipe_identity(args.recipes)
    report = {'mode': args.mode, 'images': workload.identity, 'warmups': args.warmups,
              'repeats': args.repeats, 'recipes_before': before, 'requests': [], 'seeds': [],
              'cache_setup': 'AB seeded outside each target; byte budget fits two image features'
              if args.mode == 'partial' else 'repeated ABC on fully prepared uncached path'}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + '\n')

    def target(kind, warmup, phase):
        if args.mode == 'partial':
            seed = call(args.url, workload.payload('seed'), args.server_log)
            report['seeds'].append(seed)
        row = call(args.url, workload.payload(kind), args.server_log)
        event = row['encoder']
        if event['images'] != 3:
            raise RuntimeError(f'expected three images: {event}')
        if args.mode == 'partial':
            if (event['hits'], event['misses'], event['encoded_images']) != (2, 1, 1):
                raise RuntimeError(f'not a partial hit of exactly two old images: {event}')
        elif (event['encoded_images'], event['hits'], event['misses'],
              event['evictions'], event['entries'], event['retained_bytes']) != (3, 0, 0, 0, 0, 0):
            raise RuntimeError(f'uncached baseline must disable encoder caching and hashing: {event}')
        row.update(kind=kind, warmup=warmup, phase=phase)
        report['requests'].append(row)
        save()
        return row

    # Quality gates are separate from the timed ordinary-request distribution.
    ordinary = target('ordinary', True, 'validation')
    stream = target('stream', True, 'validation')
    target('multiturn', True, 'validation')
    if ordinary['signature'] != stream['signature']:
        raise RuntimeError('ordinary and SSE text/usage/finish reason differ')
    for i in range(args.warmups + args.repeats):
        target('ordinary', i < args.warmups, 'latency')
    measured = [r for r in report['requests'] if not r['warmup']]
    if any(r['signature'] != ordinary['signature'] for r in measured):
        raise RuntimeError('greedy result or token counts changed across repeats')
    report['recipes_after'] = recipe_identity(args.recipes)
    report['recipes_unchanged'] = before == report['recipes_after']
    report['recipe_sources'] = recipe_sources(args.server_log)
    save()
    if not report['recipes_unchanged']:
        raise RuntimeError('recipe set changed during normal inference')
    check_recipe_sources(report['recipe_sources'])
    report['http_median_seconds'] = statistics.median(r['seconds'] for r in measured)
    report['encoder_median_ms'] = statistics.median(r['encoder']['elapsed_ms'] for r in measured)
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18380/v1/chat/completions')
    parser.add_argument('--model', default='qwen27b')
    parser.add_argument('--images', type=Path, nargs=3, required=True)
    parser.add_argument('--mode', choices=['uncached', 'partial'], required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    parser.add_argument('--server-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=32)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.max_tokens < 1:
        parser.error('invalid warmup/repeat/token counts')
    if args.output.exists():
        parser.error('output already exists; choose a new run path')
    report = run(args)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ('requests', 'seeds')}, indent=2))


if __name__ == '__main__':
    main()
