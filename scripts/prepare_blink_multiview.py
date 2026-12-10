#!/usr/bin/env python3
"""Download BLINK's complete Multi-view_Reasoning validation subtask (~10 MB).

Uses the public dataset-server rows API and refuses a changed dataset revision.
The manifest records original prompts, labels and every original JPEG's SHA256.
No image resizing or model processing is performed here.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REVISION = 'a3666eb249237ba3d5eca8db21176cc47967e040'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases, jobs = [], []
    for offset, length in [(0, 100), (100, 33)]:
        url = ('https://datasets-server.huggingface.co/rows?dataset=BLINK-Benchmark%2FBLINK'
               f'&config=Multi-view_Reasoning&split=val&offset={offset}&length={length}')
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.load(response)
        if data['num_rows_total'] != 133:
            raise RuntimeError('dataset size changed; select and validate a new revision explicitly')
        for item in data['rows']:
            row, images = item['row'], []
            for i in range(1, 5):
                image = row.get(f'image_{i}')
                if image:
                    if f'/{REVISION}/' not in image['src']:
                        raise RuntimeError('dataset revision changed')
                    name = row['idx'] + f'-{i}.jpg'
                    if Path(name).name != name:
                        raise ValueError('invalid dataset image filename')
                    images.append(name)
                    jobs.append((name, image['src']))
            cases.append({k: row[k] for k in ('idx', 'question', 'choices', 'answer', 'prompt')} |
                         {'images': images})

    def fetch(job):
        name, url = job
        path = args.output / name
        # Always fetch the pinned original rather than trusting a stale local file.
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    raw = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1)
        if not raw.startswith(b'\xff\xd8'):
            raise ValueError(f'{name} is not JPEG')
        path.write_bytes(raw)
        return {'file': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(fetch, jobs))
    if len(cases) != 133 or len(files) != 266 or len({c['idx'] for c in cases}) != 133:
        raise RuntimeError('incomplete multi-view validation subtask')
    manifest = {'dataset': 'BLINK-Benchmark/BLINK', 'revision': REVISION,
                'config': 'Multi-view_Reasoning', 'split': 'val', 'cases': cases, 'files': files}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'{len(cases)} cases, {len(files)} JPEGs, {sum(f["bytes"] for f in files)} bytes')


if __name__ == '__main__':
    main()
