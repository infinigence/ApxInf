"""The catalog must refuse to answer for a chip it has nothing on.

That refusal is the whole point: a borrowed technique reads as authoritative and
then fails on hardware it never ran on.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kernel_wiki.py"


def run(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True
    )
    return proc.stdout


class Lookup(unittest.TestCase):
    def test_known_page_returns_techniques(self):
        out = run("lookup", "--arch", "sm110", "--state", "streaming_deficit")
        self.assertIn("prefetch_downstream_weights", out)
        self.assertIn("precondition", out)
        self.assertNotIn("no_verified_page", out)

    def test_unknown_state_on_known_arch_refuses(self):
        out = run("lookup", "--arch", "sm110", "--state", "wave_deficit")
        self.assertIn("no_verified_page", out)
        self.assertIn("sm110", out)

    def test_unknown_arch_refuses_and_lists_covered(self):
        out = run("lookup", "--arch", "sm87", "--state", "streaming_deficit")
        self.assertIn("no_verified_page(arch=sm87", out)
        self.assertIn("covered archs: sm110", out)
        self.assertNotIn("prefetch_downstream_weights", out)

    def test_arch_aliases_resolve(self):
        for alias in ("thor", "gb10b", "sm_110"):
            with self.subTest(alias=alias):
                out = run("lookup", "--arch", alias, "--state", "streaming_deficit")
                self.assertIn("prefetch_downstream_weights", out)

    def test_failures_are_surfaced_not_buried(self):
        out = run("lookup", "--arch", "sm110", "--state", "streaming_deficit")
        self.assertIn("does NOT work", out)

    def test_every_entry_carries_provenance(self):
        out = run("lookup", "--arch", "sm110", "--state", "streaming_deficit")
        self.assertIn("verified_on", out)
        self.assertIn("board=", out)


if __name__ == "__main__":
    unittest.main()
