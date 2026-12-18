"""Exercise the maintained HTTP benchmark's baseline admission without a GPU/server."""
import copy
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
    def run_benchmark(self, event):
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
            with patch.object(BENCH, 'recipe_identity', return_value={'records': 1, 'sha256': 'same'}), \
                 patch.object(BENCH, 'call', side_effect=lambda *a: copy.deepcopy(response)):
                return BENCH.run(args)

    def test_disabled_cache_is_a_valid_baseline(self):
        report = self.run_benchmark(dict(images=3, encoded_images=3, hits=0, misses=0,
            evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0))
        self.assertEqual(report['http_median_seconds'], 1.0)

    def test_zero_admissions_do_not_prove_caching_is_disabled(self):
        with self.assertRaisesRegex(RuntimeError, 'uncached baseline'):
            self.run_benchmark(dict(images=3, encoded_images=3, hits=0, misses=3,
                evictions=0, entries=0, retained_bytes=0, elapsed_ms=1.0))


if __name__ == '__main__':
    unittest.main()
