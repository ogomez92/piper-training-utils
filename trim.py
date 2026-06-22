"""Trim milliseconds off the start of a WAV file, replacing it in place.

Usage:
    python trim.py <path-to-wav> <ms> [--end]

Examples:
    python trim.py dataset/wav/oriol_0001.wav 100        # remove first 100ms
    python trim.py dataset/wav/oriol_0001.wav 100 --end  # remove last 100ms

The original file is overwritten (no backup).
"""

import os
import sys
import tempfile
import wave
from pathlib import Path


def trim_wav(path: Path, ms: int, from_end: bool = False) -> None:
    with wave.open(str(path), "rb") as wav:
        params = wav.getparams()
        framerate = wav.getframerate()
        n_frames = wav.getnframes()
        frames_to_cut = round(ms / 1000 * framerate)

        if frames_to_cut <= 0:
            print(f"Nothing to trim ({ms}ms = {frames_to_cut} frames). File unchanged.")
            return
        if frames_to_cut >= n_frames:
            raise SystemExit(
                f"Refusing to trim {ms}ms ({frames_to_cut} frames): file only has "
                f"{n_frames} frames ({n_frames / framerate * 1000:.0f}ms)."
            )

        if from_end:
            wav.setpos(0)
            kept = wav.readframes(n_frames - frames_to_cut)
        else:
            wav.setpos(frames_to_cut)
            kept = wav.readframes(n_frames - frames_to_cut)

    # Write to a temp file in the same dir, then atomically replace the original.
    fd, tmp = tempfile.mkstemp(suffix=".wav", dir=str(path.parent))
    os.close(fd)
    try:
        with wave.open(tmp, "wb") as out:
            out.setparams(params)
            out.writeframes(kept)
        os.replace(tmp, str(path))
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    where = "end" if from_end else "start"
    print(
        f"Trimmed {ms}ms ({frames_to_cut} frames) off the {where} of {path.name} "
        f"({n_frames} -> {n_frames - frames_to_cut} frames)."
    )


def main(argv: list) -> None:
    args = [a for a in argv if a != "--end"]
    from_end = "--end" in argv

    if len(args) != 2:
        raise SystemExit(__doc__)

    path = Path(args[0])
    if not path.is_file():
        raise SystemExit(f"No such file: {path}")

    try:
        ms = int(args[1])
    except ValueError:
        raise SystemExit(f"Milliseconds must be an integer, got: {args[1]!r}")
    if ms < 0:
        raise SystemExit("Milliseconds must be >= 0.")

    trim_wav(path, ms, from_end)


if __name__ == "__main__":
    main(sys.argv[1:])
