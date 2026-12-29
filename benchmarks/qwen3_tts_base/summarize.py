import argparse
import json
import math
import statistics as stats
from pathlib import Path


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]


def latency(values):
    values = sorted(values)
    return {'n': len(values), 'p50_ms': stats.median(values),
            'p95_ms': values[math.ceil(0.95 * len(values)) - 1]}


def quality(root):
    scores = json_rows(root / 'cer.log')
    speakers = {row['pcm']: row['speaker_cosine'] for row in json_rows(root / 'speaker.log')}
    arms = ('official-greedy', 'native-prepared')
    cases = [line.split('\t', 1)[0] for line in (root / 'quality-cases.tsv').read_text().splitlines()]
    expected = {(case, arm) for case in cases for arm in arms}
    assert len(scores) == len(expected)
    assert {(row['case'], row['arm']) for row in scores} == expected
    assert len(speakers) == len(scores)
    assert all(math.isfinite(value) for value in speakers.values())
    for row in scores:
        case, arm = row['case'], row['arm']
        row['speaker_cosine'] = speakers[f'{case}-{arm}.npy']
        meta, first, second = json_rows(root / f'{case}-{arm}.log')
        assert meta['arm'] == arm and first['complete'] and second['complete']
        row['output_frames'] = first['output_frames']
        row['pcm_repeat_exact'] = first['pcm_sha256'] == second['pcm_sha256']
        print(json.dumps(row, ensure_ascii=False))
    native, official = ([row for row in scores if row['arm'] == arm] for arm in reversed(arms))
    totals = [{'edits': sum(r['errors'] for r in rows), 'characters': sum(r['characters'] for r in rows),
               'mean_speaker_cosine': stats.mean(r['speaker_cosine'] for r in rows)}
              for rows in (native, official)]
    assert totals[0]['characters'] == totals[1]['characters']
    passed = (totals[0]['edits'] <= totals[1]['edits']
              and all(row['pcm_repeat_exact'] for row in native))
    speaker_cosine_delta = totals[0]['mean_speaker_cosine'] - totals[1]['mean_speaker_cosine']
    print(json.dumps(dict(quality_passed=passed, native=totals[0], official=totals[1],
                          speaker_cosine_delta=speaker_cosine_delta)))
    return passed


def performance(root):
    freq = [tuple(map(int, row.split())) for row in (root / 'freq.tsv').read_text().splitlines() if len(row.split()) == 3]
    tenant_log = (root / 'tenants.log').read_text()
    tenant_hits = sum(line.lstrip()[:1].isdigit() for line in tenant_log.splitlines())
    all_trials = {'official-greedy': [], 'native-prepared': []}
    paired = {'first': [], 'warm': []}
    input_sha = set()
    prepare = []
    event_file = root / 'tenant-events.tsv'
    tenant_hits += len(event_file.read_text().splitlines())
    for pair in range(1, 6):
        latencies = {}
        report = {'pair': pair}
        for arm in all_trials:
            meta, *trials = json_rows(root / f'pair-{pair}-{arm}.log')
            assert meta['arm'] == arm
            input_sha.add(meta['input_sha256'])
            assert len(trials) == 3 and all(row['output_frames'] == 12 for row in trials)
            all_trials[arm].extend(trials)
            latencies[arm] = [row['ms'] for row in trials]
            report[arm] = []
            for row in trials:
                bands = [(gpu / 1e6, emc / 1e6) for at, gpu, emc in freq
                         if row['started_ns'] <= at <= row['ended_ns']]
                assert bands, f'no frequency samples for {arm}, pair {pair}'
                histogram = {f'{gpu:g}/{emc:g}': bands.count((gpu, emc)) for gpu, emc in sorted(set(bands))}
                report[arm].append(dict(ms=row['ms'], samples_by_gpu_emc_mhz=histogram))
            report[f'{arm}_prepare_ms'] = meta['prepare_ms']
        prepare.append(report['native-prepared_prepare_ms'])
        native, official = (latencies[k] for k in ('native-prepared', 'official-greedy'))
        paired['first'].append(native[0] - official[0])
        paired['warm'].append(stats.median(native[1:]) - stats.median(official[1:]))
        print(json.dumps(report))
    anchors = []
    for side in ('start', 'end'):
        meta, *trials = json_rows(root / f'anchor-{side}.log')
        assert meta['arm'] == 'official-greedy'
        assert len(trials) == 3 and all(row['output_frames'] == 12 for row in trials)
        input_sha.add(meta['input_sha256'])
        anchors.append([row['ms'] for row in trials])
    assert len(input_sha) == 1
    assert all(value > 0 and math.isfinite(value) for value in prepare)
    print(json.dumps(dict(arm='native-prepared', phase='prepare', **latency(prepare))))
    passed = True
    for metric in paired:
        extract = (lambda values: values[0]) if metric == 'first' else (lambda values: stats.median(values[1:]))
        anchor_drift = abs(extract(anchors[0]) - extract(anchors[1]))
        delta = stats.median(paired[metric])
        same_direction = sum(value * delta > 0 for value in paired[metric])
        minimum_delta = max(20, 3 * anchor_drift)
        metric_passed = not tenant_hits and same_direction >= 4 and abs(delta) >= minimum_delta
        passed = passed and metric_passed
        print(json.dumps(dict(metric=metric, delta_ms=delta, all_deltas_ms=paired[metric],
                              anchor_drift_ms=anchor_drift, abs_delta_min_ms=minimum_delta,
                              same_direction_pairs=same_direction, tenant_hits=tenant_hits,
                              passes_drift_and_direction=metric_passed)))
    for arm, trials in all_trials.items():
        for first in (True, False):
            values = [row['ms'] for row in trials if row['first'] == first]
            print(json.dumps(dict(arm=arm, first=first, **latency(values))))
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('quality', 'performance'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    passed = (quality if args.mode == 'quality' else performance)(args.root)
    raise SystemExit(0 if passed else 1)
