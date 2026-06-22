#!/usr/bin/env bash
# Download a HIGH base checkpoint to fine-tune es_ES-oriol-high from.
# No Spanish 'high' checkpoint exists, so we use a cross-lingual high base.
# piper uses a SHARED espeak phoneme set (num_symbols=256) across languages, so the
# architecture matches; your data retrains the voice. Default: en_US-lessac-high.
# Set BASE=thorsten to use de_DE-thorsten-high instead.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$PROJECT/base_checkpoint"
mkdir -p "$DEST"

BASE="${BASE:-lessac}"   # lessac | thorsten | ljspeech

case "$BASE" in
  lessac)   URL="https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/lessac/high/epoch%3D2218-step%3D838782.ckpt"; OUT="$DEST/en_US-lessac-high.ckpt" ;;
  thorsten) URL="https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/de/de_DE/thorsten/high/epoch%3D2665-step%3D1182078.ckpt"; OUT="$DEST/de_DE-thorsten-high.ckpt" ;;
  ljspeech) URL="https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/ljspeech/high/ljspeech-2000.ckpt"; OUT="$DEST/en_US-ljspeech-high.ckpt" ;;
  *) echo "Unknown BASE=$BASE (use lessac|thorsten|ljspeech)"; exit 1 ;;
esac

echo "Downloading HIGH base ($BASE) -> $OUT"
wget -c -O "$OUT" "$URL"
echo "Done: $OUT"
