#!/usr/bin/env bash
# Train es_ES-oriol-high — HIGH quality (HiFi-GAN V1 generator, 22050 Hz).
# PREREQS: piper1-gpl cloned + '.[train]' installed + venv ACTIVE (see TRAINING.md).
#
# Two modes (controlled by the CKPT var below):
#   - Cross-lingual fine-tune: CKPT set -> inherits a trained high vocoder (recommended)
#   - From scratch:            CKPT="" -> no base (needs more data + longer training)
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"

# Base HIGH checkpoint to fine-tune from. Empty string = train from scratch.
CKPT="$PROJECT/base_checkpoint/en_US-lessac-high.ckpt"

# --- HIGH architecture (HiFi-GAN V1). These override the trainer's medium defaults. ---
HIGH_ARGS=(
  --model.resblock "1"
  --model.resblock_kernel_sizes "[3,7,11]"
  --model.resblock_dilation_sizes "[[1,3,5],[1,3,5],[1,3,5]]"
  --model.upsample_rates "[8,8,2,2]"
  --model.upsample_initial_channel 512
  --model.upsample_kernel_sizes "[16,16,4,4]"
)

CKPT_ARGS=()
if [ -n "$CKPT" ]; then
  if [ ! -f "$CKPT" ]; then echo "Base ckpt not found: $CKPT (run download_base_ckpt.sh)"; exit 1; fi
  CKPT_ARGS=(--ckpt_path "$CKPT")
  echo "Fine-tuning HIGH from: $CKPT"
else
  echo "Training HIGH from scratch (no base checkpoint)."
fi

python3 -m piper.train fit \
  --data.voice_name   "es_ES-oriol-high" \
  --data.csv_path     "$PROJECT/dataset/metadata.csv" \
  --data.audio_dir    "$PROJECT/dataset/wav" \
  --data.cache_dir    "$PROJECT/cache" \
  --data.config_path  "$PROJECT/output/es_ES-oriol-high.json" \
  --data.espeak_voice "es" \
  --data.batch_size   12 \
  --model.sample_rate 22050 \
  "${HIGH_ARGS[@]}" \
  --trainer.default_root_dir "$PROJECT/output" \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.precision 16-mixed \
  --trainer.max_epochs 10000 \
  "${CKPT_ARGS[@]}"

# Notes:
# - HIGH is bigger (512 ch) -> more VRAM. Lower --data.batch_size (8/6/4) on CUDA OOM.
# - If precision 16-mixed is unstable, switch to: --trainer.precision 32
# - If --ckpt_path errors loading the state dict, swap it for vocoder-only warmstart:
#       remove CKPT_ARGS and add:  --model.vocoder_warmstart_ckpt "$CKPT"
#   (copies only the vocoder; resets training state.)
# - Resume your OWN run: point CKPT at output/lightning_logs/version_*/checkpoints/last.ckpt
# - Monitor:  tensorboard --logdir "$PROJECT/output"
