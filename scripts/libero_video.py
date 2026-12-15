"""Per-episode LIBERO video recording (agentview | wrist side by side).

Frames are piped to the system ``ffmpeg`` as raw rgb24, so recording adds no
Python-side encoder dependency and no frame buffering beyond one pipe write.
A recorder built with ``path=None`` is inert, keeping callers branch-free.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
from typing import List, Optional

import numpy as np

#: Recorders still open in this process; ``close_all`` is the crash-path sweep
#: so a failed episode never leaves an ``ffmpeg`` child behind.
_OPEN: List["EpisodeVideoRecorder"] = []


def _upright(image: np.ndarray) -> np.ndarray:
    """Match LIBERO's own display orientation (the model input is flipped)."""
    return np.ascontiguousarray(image[::-1, ::-1])


class EpisodeVideoRecorder:
    """One mp4/episode: base camera beside the wrist camera, rgb24 → x264."""

    def __init__(self, path: Optional[pathlib.Path], fps: float = 20.0) -> None:
        self.path = pathlib.Path(path) if path is not None else None
        self._proc: Optional[subprocess.Popen] = None
        if self.path is None:
            return
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("--video-dir needs ffmpeg on PATH")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The frame size is fixed on the first frame; LIBERO renders 256×256
        # pairs, so 512×256 is the composed shape.
        self._proc = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "512x256", "-r", f"{fps:g}", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.path),
            ],
            stdin=subprocess.PIPE,
        )
        _OPEN.append(self)

    @property
    def active(self) -> bool:
        return self._proc is not None

    def add_observation(self, observation) -> None:
        """Append the base and wrist cameras of one simulator observation."""
        if self._proc is None:
            return
        base = _upright(np.asarray(observation["agentview_image"]))
        wrist = _upright(np.asarray(observation["robot0_eye_in_hand_image"]))
        if base.shape != (256, 256, 3) or wrist.shape != (256, 256, 3):
            return
        frame = np.concatenate([base, wrist], axis=1)
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, ValueError):
            self._proc = None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        proc.wait(timeout=60)
        if self in _OPEN:
            _OPEN.remove(self)


def close_all() -> None:
    for recorder in list(_OPEN):
        recorder.close()
