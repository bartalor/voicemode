"""Silero VAD subprocess worker.

Reads 512-sample float32 audio chunks (2048 bytes, little-endian) from stdin,
writes the speech probability per chunk as ASCII `<float>\\n` to stdout.

Lives only for the duration of one recording session, so torch unloads when the
process exits — keeping the parent MCP server's idle RSS small.

Wire protocol:
  - On start: load Silero, then write exactly `READY\\n` to stdout (handshake).
  - Per chunk: read exactly 2048 bytes from stdin, write `<prob>\\n` to stdout.
  - On EOF (short read from stdin): exit 0.

Diagnostics go to stderr; the parent must not read it (would deadlock).
"""

import os
import struct
import sys


CHUNK_BYTES = 512 * 4  # 512 float32 samples
SAMPLE_RATE = 16000


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    import torch

    model, _utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    model.reset_states()

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    stdin = sys.stdin.buffer
    stdout = sys.stdout

    while True:
        buf = stdin.read(CHUNK_BYTES)
        if len(buf) == 0:
            return 0
        if len(buf) != CHUNK_BYTES:
            print(f"silero_worker: short read ({len(buf)} bytes), exiting", file=sys.stderr)
            return 1

        samples = struct.unpack(f"<{512}f", buf)
        tensor = torch.tensor(samples, dtype=torch.float32)
        prob = model(tensor, SAMPLE_RATE).item()

        stdout.write(f"{prob}\n")
        stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
