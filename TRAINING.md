# Training `es_ES-oriol-high` with Piper (piper1-gpl) — WSL2 + fine-tune

Goal: a true **high** (HiFi-GAN V1, 22050 Hz) Spanish (Spain) Piper voice
`es_ES-oriol-high`, **fine-tuned cross-lingually** from a high base checkpoint
(`en_US-lessac-high` — no Spanish high exists), on **WSL2 + NVIDIA CUDA**.
Set `CKPT=""` in `scripts/train.sh` to train high from scratch instead.

```
piper/                         (this folder = /mnt/c/Users/Nitropc/Downloads/piper in WSL)
├── dataset/
│   ├── raw/        ← drop your original recordings here (any format)
│   ├── wav/        ← converted clips: mono 22050 Hz 16-bit (scripts/convert_audio.sh)
│   └── metadata.csv ← "filename.wav|transcript"  (pipe-delimited, no header)
├── base_checkpoint/ ← the medium base .ckpt to fine-tune from
├── cache/          ← spectrogram cache (auto)
├── output/         ← checkpoints, logs, es_ES-oriol-high.json (auto)
├── onnx/           ← final es_ES-oriol-high.onnx + .onnx.json
└── scripts/        ← download_base_ckpt.sh, convert_audio.sh, transcribe_whisper.py, train.sh, export.sh
```

> ⚠️ The `pip install piper-tts` you have CANNOT train (it lacks the `piper.train.vits`
> code + training deps) and your interpreter is **Python 3.14**, which piper1-gpl does
> not support (3.9–3.13) and which `librosa`→`numba` usually has no wheels for. So we
> install from source inside WSL with **Python 3.12**.

---

## Step 1 — Install Piper for training (WSL2, one time)

Open Ubuntu (WSL2). Make sure NVIDIA drivers + WSL CUDA are working
(`nvidia-smi` should list your GPU inside WSL).

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git ffmpeg python3.12 python3.12-venv

git clone https://github.com/OHF-voice/piper1-gpl.git
cd piper1-gpl
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip

# install piper + training extras from source (builds the native espeak bridge)
python3 -m pip install -e '.[train]'

# build the monotonic-align cython extension (required by VITS)
./build_monotonic_align.sh
python3 setup.py build_ext --inplace

# verify GPU torch
python3 -c "import torch; print('cuda:', torch.cuda.is_available())"
```
If `cuda: False`, install a CUDA torch build, e.g.
`pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124`.

> Keep this venv active for every step below. All `scripts/*.sh` live in **this** folder
> and figure out their own paths, so you can run them from anywhere with the venv on.

---

## Step 2 — Get a HIGH base checkpoint (cross-lingual)

There is **no Spanish `high` checkpoint** in the repo (Spanish only has `medium`/`x_low`).
The only high checkpoints anywhere are `en_US-lessac-high`, `en_US-ljspeech-high`,
`en_GB-cori-high`, `de_DE-thorsten-high`.

piper uses a **shared espeak phoneme set (`num_symbols=256`) across all languages**, so a
high checkpoint from another language has the *same architecture* as the Spanish high
model you want. Fine-tuning from it inherits a fully-trained high vocoder + flow; your
Oriol data retrains the timbre/accent. This beats training from scratch.

```sh
bash /mnt/c/Users/Nitropc/Downloads/piper/scripts/download_base_ckpt.sh
# -> base_checkpoint/en_US-lessac-high.ckpt   (default; set BASE=thorsten for German)
```
To train **from scratch** instead, skip this and set `CKPT=""` in `scripts/train.sh`.

### About `-high` (the real definition)
"high" = the **HiFi-GAN V1 generator** (the trainer's defaults are the *medium* preset).
You select it with `--model.*` flags (already wired into `scripts/train.sh`):
```
--model.resblock "1"
--model.resblock_kernel_sizes "[3,7,11]"
--model.resblock_dilation_sizes "[[1,3,5],[1,3,5],[1,3,5]]"
--model.upsample_rates "[8,8,2,2]"
--model.upsample_initial_channel 512
--model.upsample_kernel_sizes "[16,16,4,4]"
```
`hidden_channels=192`, `hop_length=256`, `sample_rate=22050` stay as-is. This is a real
high model — bigger net, more VRAM — not just a name.

> Caveat: these high checkpoints were made with the *original* piper trainer. piper1-gpl's
> docs point to this repo for `--ckpt_path`, so they're meant to load. If the state-dict
> load errors, use vocoder-only warmstart instead (swap `--ckpt_path X` for
> `--model.vocoder_warmstart_ckpt X`) or train from scratch — both keep the high net.

---

## Step 3 — Build your dataset (you're starting from scratch)

**3a. Source audio.** Record (or collect rights-cleared) speech of a single speaker
("Oriol"), one consistent voice, quiet room, consistent mic/level. Aim for:
- For fine-tuning: **~30–60+ min** of clean speech is already useful; 1–3 h is better.
- Many short, single-sentence clips (~2–12 s each) beat a few long files.
Put the originals in `dataset/raw/`.

**3b. Split long recordings** (skip if already clipped). Long files should be cut into
single-utterance clips. Easy options: Audacity (Analyze → Label Sounds → Export),
or `ffmpeg` silence-split, or auto-segmentation tools. Name them e.g. `oriol_0001.*`.

**3c. Convert to Piper format** (mono / 22050 Hz / 16-bit):
```sh
bash /mnt/c/Users/Nitropc/Downloads/piper/scripts/convert_audio.sh
# reads dataset/raw/* -> writes dataset/wav/*.wav
```

**3d. Transcribe → `dataset/metadata.csv`.** Format is `filename.wav|exact text`,
one line per clip, **no header**, pipe-delimited. Either type them by hand, or
auto-transcribe then PROOFREAD:
```sh
pip install faster-whisper
python3 /mnt/c/Users/Nitropc/Downloads/piper/scripts/transcribe_whisper.py
```
Quality depends heavily on transcripts matching the audio (spell out numbers/abbrevs,
keep real punctuation). A starter `metadata.csv` with 3 example rows is already there —
replace it.

---

## Step 4 — Fine-tune

```sh
bash /mnt/c/Users/Nitropc/Downloads/piper/scripts/train.sh
```
which runs:
```sh
python3 -m piper.train fit \
  --data.voice_name   "es_ES-oriol-high" \
  --data.csv_path     ".../dataset/metadata.csv" \
  --data.audio_dir    ".../dataset/wav" \
  --data.cache_dir    ".../cache" \
  --data.config_path  ".../output/es_ES-oriol-high.json" \
  --data.espeak_voice "es" \
  --data.batch_size   12 \
  --model.sample_rate 22050 \
  --model.resblock "1" \
  --model.resblock_kernel_sizes "[3,7,11]" \
  --model.resblock_dilation_sizes "[[1,3,5],[1,3,5],[1,3,5]]" \
  --model.upsample_rates "[8,8,2,2]" \
  --model.upsample_initial_channel 512 \
  --model.upsample_kernel_sizes "[16,16,4,4]" \
  --trainer.default_root_dir ".../output" \
  --trainer.accelerator gpu --trainer.devices 1 --trainer.precision 16-mixed \
  --trainer.max_epochs 10000 \
  --ckpt_path ".../base_checkpoint/en_US-lessac-high.ckpt"
```
- The 6 `--model.*` lines = the **high** preset. Omit `--ckpt_path` to train from scratch.
- **OOM?** lower `--data.batch_size` to 8/6/4 (high uses more VRAM than medium).
- **Monitor:** `tensorboard --logdir output` → http://localhost:6006. Listen to the
  audio samples it logs; stop when they sound good and loss plateaus. Fine-tuning a
  small dataset can sound usable within a few thousand steps.
- **Resume your own run:** point `--ckpt_path` at the newest
  `output/lightning_logs/version_*/checkpoints/last.ckpt`.
- Checkpoints land in `output/lightning_logs/version_*/checkpoints/`.

---

## Step 5 — Export ONNX + `.onnx.json`

The exporter writes only the `.onnx`. The `.onnx.json` **is the `config.json` Piper
wrote during training** (`--data.config_path`), so we copy it.

```sh
bash /mnt/c/Users/Nitropc/Downloads/piper/scripts/export.sh
# or pass a specific checkpoint:
# bash scripts/export.sh ".../output/lightning_logs/version_0/checkpoints/last.ckpt"
```
which runs:
```sh
python3 -m piper.train.export_onnx \
  --checkpoint  ".../checkpoints/last.ckpt" \
  --output-file ".../onnx/es_ES-oriol-high.onnx"
cp ".../output/es_ES-oriol-high.json" ".../onnx/es_ES-oriol-high.onnx.json"
```
Result in `onnx/`: **`es_ES-oriol-high.onnx`** + **`es_ES-oriol-high.onnx.json`**.

---

## Step 6 — Test (your pip `piper-tts` can run it, even on Windows)

```sh
echo "Hola, soc l'Oriol i aquesta es la meva veu generada amb Piper." \
  | piper -m onnx/es_ES-oriol-high.onnx -f test.wav
```

---

### Quick reference
| Thing | Value |
|---|---|
| Voice name | `es_ES-oriol-high` |
| espeak voice | `es` (Spain). LatAm would be `es-419` |
| Sample rate | `22050` |
| Quality | `high` = resblock "1", upsample [8,8,2,2], init_channel 512 (HiFi-GAN V1) |
| Base ckpt | `en_US-lessac-high` (no es high exists; phoneme set is shared) |
| Train | `python3 -m piper.train fit … <high --model flags> --ckpt_path <base>.ckpt` |
| Export | `python3 -m piper.train.export_onnx --checkpoint … --output-file …` |
| `.onnx.json` | copy of training `--data.config_path` json |
