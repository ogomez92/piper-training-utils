#!/usr/bin/env bash
# Export trained checkpoint -> onnx/es_ES-oriol-high.onnx (+ .onnx.json).
# Pass the checkpoint to export as $1, or it auto-picks the newest last.ckpt.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"

CKPT="${1:-}"
if [ -z "$CKPT" ]; then
  CKPT="$(ls -t "$PROJECT"/output/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -n1 || true)"
fi
[ -z "$CKPT" ] && { echo "No checkpoint found. Pass one: ./export.sh /path/to/x.ckpt"; exit 1; }
echo "Exporting from: $CKPT"

mkdir -p "$PROJECT/onnx"
python3 -m piper.train.export_onnx \
  --checkpoint  "$CKPT" \
  --output-file "$PROJECT/onnx/es_ES-oriol-high.onnx"

# The .onnx.json IS the config written during training (--data.config_path).
cp "$PROJECT/output/es_ES-oriol-high.json" "$PROJECT/onnx/es_ES-oriol-high.onnx.json"

echo "Done:"
echo "  $PROJECT/onnx/es_ES-oriol-high.onnx"
echo "  $PROJECT/onnx/es_ES-oriol-high.onnx.json"
echo "Test:  echo 'Hola mundo' | piper -m $PROJECT/onnx/es_ES-oriol-high.onnx -f test.wav"
