#!/usr/bin/env bash
# Convert every audio file in dataset/raw/ to Piper-ready WAV in dataset/wav/:
#   mono, 22050 Hz, 16-bit PCM. Requires ffmpeg (sudo apt-get install -y ffmpeg).
# Filenames are preserved (extension -> .wav). Edit metadata.csv to match.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$PROJECT/dataset/raw"
WAV="$PROJECT/dataset/wav"
mkdir -p "$WAV"

shopt -s nullglob nocaseglob
count=0
for f in "$RAW"/*.{wav,flac,mp3,m4a,ogg,opus}; do
  base="$(basename "${f%.*}")"
  out="$WAV/$base.wav"
  ffmpeg -y -i "$f" -ac 1 -ar 22050 -sample_fmt s16 "$out" </dev/null
  count=$((count+1))
done
echo "Converted $count file(s) -> $WAV"
[ "$count" -eq 0 ] && echo "NOTE: put source audio in $RAW first."
