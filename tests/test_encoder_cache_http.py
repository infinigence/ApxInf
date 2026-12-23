"""Exercise the maintained HTTP benchmark's baseline admission without a GPU/server."""
import copy
import json
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'benchmarks/serving/encoder_cache_http.py'
SPEC = importlib.util.spec_from_file_location('encoder_cache_http', SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


class EncoderCacheBaselineTests(unittest.TestCase):
    valid_log = ('[apxinf-gemm] sem=0 source=recipe\n'
                 '[apxinf-attention] sem=1 source=memory-recipe\n')

    def run_benchmark(self, event, log=valid_log):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = []
            for i in range(3):
                image = root / f'{i}.jpg'
                image.write_bytes(f'distinct fixture {i}'.encode())
                images.append(image)
            response = dict(seconds=1.0, signature={'content': 'same', 'usage': {},
                            'finish_reason': 'length'}, encoder=event)
            args = SimpleNamespace(images=images, model='qwen27b', max_tokens=32,
                recipes=root, warmups=0, repeats=1, mode='uncached',
                server_log=root/'server.log', output=root/'result.json', url='http://unused')
            args.server_log.write_text(log)
            with patch.object(BENCH, 'recipe_identity', return_value={'records': 1, 'sha256': 'same'}), \
                 patch.object(BENCH, 'call', side_effect=lambda *a: copy.deepcopy(response)):
                try:
                    return BENCH.run(args)
                finally:
                    if args.output.exists():
                        self.saved = json.loads(args.output.read_text())

    def test_disabled_cache_is_a_valid_baseline(self):
        report = self.run_benchmark(dict(images=3, encoded_images=3, hits=0, misses=0,
            evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0))
        self.assertEqual(report['http_median_seconds'], 1.0)

    def test_non_frozen_selection_prevents_latency_summary(self):
        event = dict(images=3, encoded_images=3, hits=0, misses=0,
                     evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0)
        for op in ('gemm', 'attention'):
            for source in ('fallback', 'fallback-after-tune', 'autotune'):
                log = f'[apxinf-{op}] sem=0 source={source}\n' + self.valid_log
                with self.subTest(op=op, source=source), self.assertRaisesRegex(RuntimeError, source):
                    self.run_benchmark(event, log)
                self.assertEqual(self.saved['recipe_sources'][op][source], 1)
                self.assertNotIn('http_median_seconds', self.saved)
                self.assertNotIn('encoder_median_ms', self.saved)

    def test_missing_selection_evidence_is_not_success(self):
        for line in self.valid_log.splitlines():
            with self.assertRaisesRegex(RuntimeError, 'no .* selections'):
                self.run_benchmark(dict(images=3, encoded_images=3, hits=0, misses=0,
                    evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0), line)

    def test_zero_admissions_do_not_prove_caching_is_disabled(self):
        with self.assertRaisesRegex(RuntimeError, 'uncached baseline'):
            self.run_benchmark(dict(images=3, encoded_images=3, hits=0, misses=3,
                evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0))


if __name__ == '__main__':
    unittest.main()
