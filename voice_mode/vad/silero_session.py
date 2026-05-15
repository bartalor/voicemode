"""Out-of-process Silero VAD session.

Spawns a subprocess worker that holds torch + the Silero model, keeping the
parent MCP server's idle RSS at ~140 MB instead of ~615 MB. The worker dies
when the session exits, so torch's mapped libraries and allocator pools are
fully reclaimed by the OS.

Usage:
    try:
        with SileroVadSession() as vad:
            for chunk in chunks:        # chunk: float32 ndarray, shape (512,), 16 kHz
                prob = vad.score(chunk)
    except VadUnavailable:
        # fall back to fixed-duration recording
        ...
"""

import logging
import subprocess
import sys
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_HANDSHAKE_TIMEOUT_S = 30.0  # first-time model load can be slow
_SHUTDOWN_TIMEOUT_S = 2.0
_CHUNK_SAMPLES = 512


class VadUnavailable(RuntimeError):
    """Raised when the Silero worker can't be started or handshake fails."""


class SileroVadSession:
    """Context manager that runs Silero VAD in a subprocess.

    `score(chunk)` takes a float32 numpy array of exactly 512 samples at 16 kHz
    and returns the speech probability in [0, 1].
    """

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> "SileroVadSession":
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "voice_mode.vad.silero_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # let worker stderr flow to parent's stderr
                bufsize=0,
            )
        except OSError as e:
            raise VadUnavailable(f"failed to spawn Silero worker: {e}") from e

        ready = self._proc.stdout.readline()
        if ready.strip() != b"READY":
            self._terminate()
            raise VadUnavailable(
                f"Silero worker did not hand-shake (got {ready!r}); "
                "torch/torchaudio likely missing or failed to load"
            )
        logger.debug("Silero worker ready (pid=%s)", self._proc.pid)
        return self

    def score(self, chunk: np.ndarray) -> float:
        if self._proc is None or self._proc.poll() is not None:
            raise VadUnavailable("Silero worker is not running")
        if chunk.dtype != np.float32 or chunk.shape != (_CHUNK_SAMPLES,):
            raise ValueError(
                f"score() expects float32 ndarray of shape ({_CHUNK_SAMPLES},), "
                f"got dtype={chunk.dtype} shape={chunk.shape}"
            )

        self._proc.stdin.write(chunk.tobytes())
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise VadUnavailable("Silero worker closed pipe unexpectedly")
        return float(line)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._terminate()

    def _terminate(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=_SHUTDOWN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning("Silero worker did not exit in %.1fs, killing", _SHUTDOWN_TIMEOUT_S)
            proc.kill()
            proc.wait()
