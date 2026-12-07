"""The design claim, as executable checks.

The central one is `test_same_numbers_same_verdict_across_arch`: three chips
that name their metrics differently, fed the same underlying numbers, must
produce byte-identical verdicts. If that ever fails, a hardware difference has
leaked into a rule and the skill is no longer portable.
"""

from __future__ import annotations

import csv
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ncu_report.csvparse import ParseError, parse  # noqa: E402
from ncu_report.collect import _sudo_ok  # noqa: E402
from ncu_report.judge import assess  # noqa: E402
from ncu_report.profile import Profile, ProfileError  # noqa: E402

STALLS = ("long_scoreboard", "short_scoreboard", "mio_throttle", "not_selected")


def wide_csv(values: dict[str, float]) -> str:
    """One data row, preceded by the units row ncu actually emits."""
    out = io.StringIO()
    writer = csv.writer(out)
    header = ["ID", "Kernel Name", *values]
    writer.writerow(header)
    writer.writerow([""] * len(header))                 # units row — must be skipped
    writer.writerow(["0", "k", *[f"{v:g}" for v in values.values()]])
    return out.getvalue()


def long_csv(values: dict[str, float]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"])
    for name, value in values.items():
        writer.writerow(["0", "k", name, "", f"{value:g}"])
    return out.getvalue()


def profile_for(names: dict[str, str | None], arch: str = "test") -> Profile:
    return Profile.from_mapping({"arch": arch, "metrics": names}, Path(f"{arch}.yaml"))


def scaling_profile(prefix: str, *, separate_stalls: bool = False) -> Profile:
    """A profile whose metric names all carry ``prefix`` — a different dialect."""
    def m(slot: str) -> str:
        return f"{prefix}{slot.replace('.', '_')}"

    names: dict[str, str | None] = {
        "time.duration_ns": m("time.duration_ns"),
        "sm.util_pct": m("sm.util_pct"),
        "dram.util_pct": m("dram.util_pct"),
        "occ.achieved_pct": m("occ.achieved_pct"),
        "launch.grid_size": m("launch.grid_size"),
        "launch.sm_count": m("launch.sm_count"),
        "l1.sectors_global_ld": m("l1.sectors_global_ld"),
        "l1.requests_global_ld": m("l1.requests_global_ld"),
    }
    for reason in STALLS:
        names[f"stall.{reason}"] = (
            f"{prefix}stall_{reason}" if separate_stalls else m(f"stall.{reason}")
        )
    return profile_for(names)


def values_for(profile: Profile, numbers: dict[str, float]) -> dict[str, float]:
    """Turn semantic slots + numbers into this profile's metric names."""
    out = {}
    for slot, value in numbers.items():
        names = profile.candidates(slot)
        if names:
            out[names[0]] = value
    return out


BASE_NUMBERS = {
    "time.duration_ns": 282.8,
    "sm.util_pct": 12.4,
    "dram.util_pct": 10.0,
    "occ.achieved_pct": 45.0,
    "launch.grid_size": 1024.0,
    "launch.sm_count": 16.0,
    "l1.sectors_global_ld": 400.0,
    "l1.requests_global_ld": 100.0,
    "stall.long_scoreboard": 8.0,
    "stall.short_scoreboard": 1.0,
    "stall.mio_throttle": 1.0,
    "stall.not_selected": 0.0,
}


def verdict_ids(profile: Profile, numbers: dict[str, float], *, wide: bool = True):
    text = wide_csv(values_for(profile, numbers)) if wide else long_csv(values_for(profile, numbers))
    return [c.id for c in assess(parse(text, profile), profile).causes]


class SameNumbersSameVerdict(unittest.TestCase):
    def test_three_dialects_agree(self):
        """Three chips, three metric-name dialects, one verdict."""
        results = []
        for prefix in ("a__", "b_", "c"):
            profile = scaling_profile(prefix)
            results.append(verdict_ids(profile, BASE_NUMBERS))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])
        self.assertEqual(results[0][0], "scoreboard_stall")

    def test_wide_and_long_agree(self):
        profile = scaling_profile("x_")
        self.assertEqual(
            verdict_ids(profile, BASE_NUMBERS, wide=True),
            verdict_ids(profile, BASE_NUMBERS, wide=False),
        )


class Rules(unittest.TestCase):
    def setUp(self):
        self.profile = scaling_profile("p_")

    def test_dram_bound_outranks_everything(self):
        numbers = dict(BASE_NUMBERS, **{"dram.util_pct": 96.0})
        self.assertEqual(verdict_ids(self.profile, numbers)[0], "dram_bound_no_window")

    def test_uncoalesced_fires_above_four_sectors_per_request(self):
        numbers = dict(BASE_NUMBERS, **{
            "l1.sectors_global_ld": 1200.0,   # 12 sectors per request
            "stall.long_scoreboard": 1.0,
        })
        self.assertIn("uncoalesced", verdict_ids(self.profile, numbers))

    def test_coalesced_kernel_does_not_fire_it(self):
        numbers = dict(BASE_NUMBERS, **{"l1.sectors_global_ld": 400.0})
        self.assertNotIn("uncoalesced", verdict_ids(self.profile, numbers))

    def test_low_occupancy_fires(self):
        numbers = dict(BASE_NUMBERS, **{"occ.achieved_pct": 8.0})
        self.assertIn("insufficient_occupancy", verdict_ids(self.profile, numbers))

    def test_wave_tail_fires_when_grid_leaves_a_partial_wave(self):
        # 17 CTAs over 16 SMs: 15 of 17 CTA slots idle — almost half the work.
        numbers = dict(BASE_NUMBERS, **{"launch.grid_size": 17.0})
        self.assertIn("wave_tail", verdict_ids(self.profile, numbers))

    def test_wave_tail_quiet_when_grid_divides(self):
        numbers = dict(BASE_NUMBERS, **{"launch.grid_size": 1024.0})
        self.assertNotIn("wave_tail", verdict_ids(self.profile, numbers))

    def test_many_waves_hide_a_partial_last_wave(self):
        """16384 CTAs on 20 SMs leaves 16 slots idle in the last wave — 0.1% of
        the grid. Calling that a tail loss would send the agent to restructure
        a kernel that has no tail problem."""
        numbers = dict(BASE_NUMBERS, **{"launch.grid_size": 16384.0, "launch.sm_count": 20.0})
        self.assertNotIn("wave_tail", verdict_ids(self.profile, numbers))

    def test_flat_stall_profile_yields_unknown(self):
        numbers = {k: v for k, v in BASE_NUMBERS.items() if not k.startswith("stall.")}
        self.assertEqual(verdict_ids(self.profile, numbers), ["unknown"])


class UnassessableIsNotAnAnswer(unittest.TestCase):
    def test_missing_dram_slot_is_reported_not_guessed(self):
        """A chip without DRAM counters must say so, and must not change
        which cause it *does* report."""
        names = {s: f"q_{s.replace('.', '_')}" for s in (
            "sm.util_pct", "occ.achieved_pct", "launch.grid_size", "launch.sm_count",
            "l1.sectors_global_ld", "l1.requests_global_ld",
        ) + tuple(f"stall.{r}" for r in STALLS)}
        profile = profile_for(names)
        measurements = parse(wide_csv(values_for(profile, BASE_NUMBERS)), profile)
        verdict = assess(measurements, profile)

        self.assertEqual(verdict.primary.id, "scoreboard_stall")
        unassessable = {u.id: u.reason for u in verdict.unassessable}
        self.assertIn("dram_bound_no_window", unassessable)
        self.assertIn("dram.util_pct", unassessable["dram_bound_no_window"])

    def test_zeroed_stalls_say_the_set_is_wrong(self):
        numbers = {k: (0.0 if k.startswith("stall.") else v) for k, v in BASE_NUMBERS.items()}
        profile = scaling_profile("z_")
        verdict = assess(parse(wide_csv(values_for(profile, numbers)), profile), profile)
        stall_notes = [u for u in verdict.unassessable if u.id in {"scoreboard_stall", "issue_throttle"}]
        self.assertTrue(stall_notes)
        self.assertIn("--set full", stall_notes[0].reason)


class ProfileValidation(unittest.TestCase):
    def test_unknown_slot_is_rejected(self):
        with self.assertRaises(ProfileError):
            profile_for({"not.a.slot": "some_metric"})

    def test_derived_slot_must_not_be_mapped(self):
        with self.assertRaises(ProfileError):
            profile_for({"l1.sectors_per_request": "some_metric"})

    def test_empty_metric_name_is_rejected(self):
        with self.assertRaises(ProfileError):
            profile_for({"sm.util_pct": ""})


class Parsing(unittest.TestCase):
    def test_duration_units_in_wide_and_long_reports(self):
        profile = Profile.for_arch("sm110")
        texts = (
            'ID,Kernel Name,gpu__time_duration.sum,lts__t_sectors_lookup_miss.sum\n'
            ',,ms,sector\n0,k,1.108128,4325000\n',
            'ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n'
            '0,k,gpu__time_duration.sum,ms,1.108128\n'
            '0,k,lts__t_sectors_lookup_miss.sum,sector,4325000\n',
        )
        for text in texts:
            with self.subTest(text=text):
                measurements = parse(text, profile)
                self.assertAlmostEqual(measurements.get("time.duration_ns"), 1108.128)
                self.assertAlmostEqual(measurements.get("dram.read_bps") / 1e9, 124.8953, places=3)

    def test_empty_input_raises(self):
        with self.assertRaises(ParseError):
            parse("", scaling_profile("e_"))

    def test_header_only_raises(self):
        with self.assertRaises(ParseError):
            parse("ID,Kernel Name\n", scaling_profile("e_"))


class Collection(unittest.TestCase):
    def test_collection_timeout_stops_the_profiler_and_its_target(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "profile.yaml"
            profile.write_text("arch: fixture\nmetrics: {}\n")
            fake_ncu = root / "ncu"
            fake_ncu.write_text(f"#!{sys.executable}\n"
                                "import subprocess, sys\n"
                                "if '--' in sys.argv:\n"
                                "    print('profiler started', flush=True)\n"
                                "    sys.exit(subprocess.call(sys.argv[sys.argv.index('--') + 1:]))\n")
            fake_ncu.chmod(0o700)
            command = [
                sys.executable, "-m", "ncu_report", "collect", "--profile", str(profile),
                "--binary", str(fake_ncu), "--timeout-s", "1", "--app", sys.executable, "-c",
                "import time; print('target started', flush=True); time.sleep(30)",
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=10,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "scripts")},
            )
            self.assertIn("profiler started", result.stdout)
            self.assertIn("target started", result.stdout)
            self.assertIn("timed out", result.stderr)
            self.assertEqual(result.returncode, 124)

    def test_profiler_only_sudo_grant(self):
        with patch.dict("os.environ", {"NCU_SUDO_PASSWORD": ""}), patch(
            "ncu_report.collect._run", return_value=(0, "", "")
        ) as run:
            self.assertTrue(_sudo_ok("/usr/local/cuda/bin/ncu"))
        run.assert_called_once_with(
            ["sudo", "-n", "/usr/local/cuda/bin/ncu", "--version"], timeout=20
        )
