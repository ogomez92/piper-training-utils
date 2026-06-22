#!/usr/bin/env python3
"""Auto-transcribe dataset/wav/*.wav into dataset/metadata.csv using faster-whisper.

Install (in any python env, ideally with GPU):
    pip install faster-whisper

Run:
    python scripts/transcribe_whisper.py

ALWAYS proofread the generated metadata.csv afterwards: TTS quality depends on the
transcript matching the audio exactly (numbers, punctuation, abbreviations).
"""
from pathlib import Path
from faster_whisper import WhisperModel

PROJECT = Path(__file__).resolve().parent.parent
WAV_DIR = PROJECT / "dataset" / "wav"
CSV_OUT = PROJECT / "dataset" / "metadata.csv"

# "large-v3" = best quality (needs more VRAM); "medium" is a good balance.
MODEL_SIZE = "large-v3"
DEVICE = "cuda"        # use "cpu" if no GPU
COMPUTE = "float16"    # use "int8" on CPU

model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE)

rows = []
for wav in sorted(WAV_DIR.glob("*.wav")):
    segments, _ = model.transcribe(str(wav), language="es", vad_filter=True)
    text = " ".join(s.text.strip() for s in segments).strip()
    text = " ".join(text.split())  # collapse whitespace
    if text:
        rows.append(f"{wav.name}|{text}")
        print(f"{wav.name}: {text}")
    else:
        print(f"WARNING: empty transcript for {wav.name} (skipped)")

CSV_OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"\nWrote {len(rows)} rows -> {CSV_OUT}\nPROOFREAD IT before training.")
