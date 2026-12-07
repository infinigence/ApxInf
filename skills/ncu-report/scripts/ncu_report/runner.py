"""Run one collection with a watchdog that survives loss of its caller."""

from __future__ import annotations

import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

from .collect import sudo_password


def run_capture(command: list[str], timeout_s: int, *, elevated: bool) -> int:
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, "rb"):
            argv = [sys.executable, "-m", "ncu_report.runner", str(read_fd),
                    str(timeout_s), "cgroup" if elevated else "process-group", *command]
            if elevated:
                argv = ["systemd-run", "--user", "--scope", "--quiet", "--property=Delegate=yes", *argv]
            process = subprocess.Popen(argv, pass_fds=(read_fd,), start_new_session=True)
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Closing the pipe cancels the capture before returning to the caller.
            os.close(write_fd)
            write_fd = None
            process.wait()
            return 130
    finally:
        if write_fd is not None:
            os.close(write_fd)


def capture_cgroup() -> Path:
    relative = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::")), "")
    if not relative.endswith(".scope"):
        raise RuntimeError("profiling requires a delegated cgroup v2 scope")
    group = Path("/sys/fs/cgroup") / relative.lstrip("/") / "capture"
    group.mkdir()
    try:
        (group / "cgroup.kill").write_text("1")
    except OSError:
        group.rmdir()
        raise
    return group


def stop_capture(process: subprocess.Popen, group: Path | None) -> None:
    if group is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        # The user owns this cgroup. The kernel kills its members even when sudo
        # changed their UID or Nsight moved its workers into new process groups.
        (group / "cgroup.kill").write_text("1")
    process.wait(timeout=5)
    if group is not None:
        deadline = time.monotonic() + 5
        while "populated 1" in (group / "cgroup.events").read_text().splitlines():
            if time.monotonic() >= deadline:
                raise RuntimeError("Nsight Compute cgroup still contains live processes after cleanup")
            time.sleep(0.05)


def supervise(parent_fd: int, timeout_s: int, elevated: bool, command: list[str]) -> int:
    group = capture_cgroup() if elevated else None

    def join_cgroup():
        (group / "cgroup.procs").write_text(str(os.getpid()))

    try:
        if select.select([parent_fd], [], [], 0)[0]:
            return 130
        password = sudo_password() if elevated and command[:2] == ["sudo", "-S"] else None
        process = subprocess.Popen(
            command, start_new_session=True, preexec_fn=join_cgroup if group is not None else None,
            stdin=subprocess.PIPE if password else None,
        )
        deadline = time.monotonic() + timeout_s
        try:
            if password:
                with process.stdin as spool:
                    spool.write((password + "\n").encode())
            while (code := process.poll()) is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    print(f"error: Nsight Compute collection timed out after {timeout_s} s", file=sys.stderr)
                    return 124
                if select.select([parent_fd], [], [], min(left, 0.1))[0]:
                    return 130
            return code if code >= 0 else 128 - code
        finally:
            stop_capture(process, group)
    finally:
        if group is not None:
            group.rmdir()


if __name__ == "__main__":
    try:
        sys.exit(supervise(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "cgroup", sys.argv[4:]))
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: Nsight Compute collection or cleanup failed: {error}", file=sys.stderr)
        sys.exit(2)
