#!/usr/bin/env python3
"""Piper dataset recorder (wxPython).

Records microphone audio as 22050 Hz / mono / 16-bit PCM WAV straight into
``dataset/wav/`` and appends ``<filename>.wav|<transcript>`` to
``dataset/metadata.csv`` — exactly the format Piper training wants, so there is no
separate convert/transcribe step.

Workflow per clip:
    1. Type the sentence you'll read into the Transcript box.
    2. Click Record, read it aloud, click Stop.
    3. (Optional) Play to check the take.
    4. Save -> it asks for a filename, writes the WAV, and updates metadata.csv.

Install (your Windows Python 3.14 is fine; wheels exist for all three):
    pip install wxPython sounddevice numpy

Run:
    python record_dataset.py
"""

import json
import re
import sys
import wave
from pathlib import Path

import wx
from wx.lib.dialogs import ScrolledMessageDialog

try:
    import numpy as np
    import sounddevice as sd
except Exception as exc:  # pragma: no cover - dependency guard
    _app = wx.App(False)
    wx.MessageBox(
        "Missing audio dependencies. Install them with:\n\n"
        "    pip install sounddevice numpy\n\n"
        f"Import error: {exc}",
        "Dependency error",
        wx.OK | wx.ICON_ERROR,
    )
    raise

# --- Piper-ready audio format ---
SAMPLE_RATE = 22050
CHANNELS = 1
DTYPE = "int16"
FILENAME_PREFIX = "oriol"

# Drop the tail of each take so the Stop click/keystroke doesn't leak in.
TRIM_TAIL_SECONDS = 0.10

PROJECT = Path(__file__).resolve().parent
WAV_DIR = PROJECT / "dataset" / "wav"
CSV_PATH = PROJECT / "dataset" / "metadata.csv"
SETTINGS_PATH = PROJECT / "recorder_settings.json"


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(settings: dict) -> None:
    try:
        SETTINGS_PATH.write_text(
            json.dumps(settings, indent=2), encoding="utf-8"
        )
    except Exception as exc:  # pragma: no cover - best-effort persistence
        print(f"Could not save settings: {exc}", file=sys.stderr)


def sanitize_text(text: str) -> str:
    """Collapse to a single CSV-safe line (no pipes, no newlines)."""
    for ch in ("|", "\r", "\n", "\t"):
        text = text.replace(ch, " ")
    return " ".join(text.split()).strip()


def next_filename() -> str:
    """Suggest the next free ``<prefix>_NNNN`` based on existing WAVs."""
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    highest = 0
    pat = re.compile(rf"^{re.escape(FILENAME_PREFIX)}_(\d+)\.wav$", re.IGNORECASE)
    for f in WAV_DIR.glob("*.wav"):
        m = pat.match(f.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return f"{FILENAME_PREFIX}_{highest + 1:04d}"


def input_devices():
    """Return ``[(device_index, label), ...]`` for every capture device.

    The host API name is folded into the label because Windows lists the same
    physical mic several times (MME, WASAPI, DirectSound).
    """
    devices = []
    try:
        hostapis = sd.query_apis()
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                api = hostapis[dev["hostapi"]]["name"]
                devices.append((idx, f"{dev['name']}  [{api}]"))
    except Exception as exc:  # pragma: no cover - device query guard
        print(f"Could not query audio devices: {exc}", file=sys.stderr)
    return devices


def default_input_index():
    """Index of the system default input device, or ``None``."""
    try:
        dev = sd.default.device
        idx = dev[0] if isinstance(dev, (list, tuple)) else dev
        if idx is not None and idx >= 0:
            return idx
    except Exception:  # pragma: no cover - default lookup guard
        pass
    return None


class RecorderFrame(wx.Frame):
    def __init__(self):
        super().__init__(
            None,
            title="Piper Dataset Recorder — es_ES-oriol-high",
            size=(560, 530),
        )
        self._frames = []          # list of int16 numpy chunks while recording
        self._recording = False
        self._audio = None         # finished take (np.ndarray) ready to save
        self._stream = None
        self._settings = load_settings()

        panel = wx.Panel(self)
        v = wx.BoxSizer(wx.VERTICAL)

        instr = wx.StaticText(
            panel,
            label=(
                "1) Type the sentence.   2) Record → read it → Stop.   "
                "3) Play to check.   4) Save."
            ),
        )
        instr.Wrap(520)
        v.Add(instr, 0, wx.ALL, 10)

        # --- microphone selection ---
        mic_row = wx.BoxSizer(wx.HORIZONTAL)
        mic_row.Add(
            wx.StaticText(panel, label="Microphone:"),
            0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8,
        )
        self.mic_choice = wx.Choice(panel)
        mic_row.Add(self.mic_choice, 1, wx.ALIGN_CENTER_VERTICAL)
        self.btn_refresh_mics = wx.Button(panel, label="Rescan")
        self.btn_refresh_mics.SetToolTip("Rescan audio devices")
        mic_row.Add(self.btn_refresh_mics, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 6)
        v.Add(mic_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)
        self._device_ids = []
        self._populate_mics()

        v.Add(wx.StaticText(panel, label="Transcript  (Alt+T):"),
              0, wx.LEFT | wx.RIGHT, 10)
        self.txt = wx.TextCtrl(panel, style=wx.TE_MULTILINE, size=(-1, 100))
        v.Add(self.txt, 0, wx.EXPAND | wx.ALL, 10)

        self.status = wx.StaticText(panel, label="Idle.")
        font = self.status.GetFont()
        font.PointSize += 2
        self.status.SetFont(font.Bold())
        v.Add(self.status, 0, wx.ALL, 10)

        h = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_rec = wx.Button(panel, label="Record  (Alt+R)")
        self.btn_preview = wx.Button(panel, label="Preview  (Alt+V)")
        self.btn_save = wx.Button(panel, label="Save  (Alt+S)")
        self.btn_preview.Disable()
        self.btn_save.Disable()
        for b in (self.btn_rec, self.btn_preview, self.btn_save):
            h.Add(b, 1, wx.ALL, 6)
        v.Add(h, 0, wx.EXPAND | wx.ALL, 6)

        self.btn_check = wx.Button(panel, label="Dataset stats && CSV check")
        v.Add(self.btn_check, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        panel.SetSizer(v)

        self.btn_rec.Bind(wx.EVT_BUTTON, self.on_record)
        self.btn_preview.Bind(wx.EVT_BUTTON, self.on_preview)
        self.btn_save.Bind(wx.EVT_BUTTON, self.on_save)
        self.btn_check.Bind(wx.EVT_BUTTON, self.on_check_dataset)
        self.btn_refresh_mics.Bind(wx.EVT_BUTTON, lambda _e: self._populate_mics())
        self.mic_choice.Bind(wx.EVT_CHOICE, self.on_mic_change)
        self.txt.Bind(wx.EVT_TEXT, self.on_text_change)
        self.Bind(wx.EVT_CLOSE, self.on_close)

        # ---- keyboard shortcuts: Alt+T transcript, Alt+R record/stop,
        #      Alt+V preview, Alt+S save ----
        id_focus = wx.NewIdRef()
        id_rec = wx.NewIdRef()
        id_preview = wx.NewIdRef()
        id_save = wx.NewIdRef()
        self.Bind(wx.EVT_MENU, lambda _e: self.txt.SetFocus(), id=id_focus)
        self.Bind(wx.EVT_MENU, self.on_record, id=id_rec)
        self.Bind(wx.EVT_MENU, self.on_preview_shortcut, id=id_preview)
        self.Bind(wx.EVT_MENU, self.on_save_shortcut, id=id_save)
        self.SetAcceleratorTable(wx.AcceleratorTable([
            wx.AcceleratorEntry(wx.ACCEL_ALT, ord("T"), id_focus),
            wx.AcceleratorEntry(wx.ACCEL_ALT, ord("R"), id_rec),
            wx.AcceleratorEntry(wx.ACCEL_ALT, ord("V"), id_preview),
            wx.AcceleratorEntry(wx.ACCEL_ALT, ord("S"), id_save),
        ]))

        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_timer, self.timer)

        self.CreateStatusBar()
        self._update_count()
        self.Centre()

    # ---- microphone selection ----
    def _populate_mics(self):
        """(Re)fill the device dropdown.

        Selection priority: keep the current pick, else the one saved from a
        previous session (matched by label), else the system default.
        """
        prev = self._selected_device()
        self._device_ids = input_devices()
        labels = [label for _idx, label in self._device_ids]
        self.mic_choice.Set(labels)
        if not self._device_ids:
            self.mic_choice.Disable()
            return
        self.mic_choice.Enable()

        pos = None
        if prev is not None:
            pos = next(
                (i for i, (idx, _) in enumerate(self._device_ids) if idx == prev),
                None,
            )
        if pos is None:
            saved = self._settings.get("mic_label")
            if saved in labels:
                pos = labels.index(saved)
        if pos is None:
            target = default_input_index()
            pos = next(
                (i for i, (idx, _) in enumerate(self._device_ids) if idx == target),
                0,
            )
        self.mic_choice.SetSelection(pos)

    def _selected_device(self):
        """Device index chosen in the dropdown, or ``None`` for system default."""
        sel = self.mic_choice.GetSelection()
        if sel == wx.NOT_FOUND or sel >= len(self._device_ids):
            return None
        return self._device_ids[sel][0]

    def on_mic_change(self, _evt):
        """Persist the chosen mic (by label) so it sticks across sessions."""
        sel = self.mic_choice.GetSelection()
        if sel != wx.NOT_FOUND and sel < len(self._device_ids):
            self._settings["mic_label"] = self._device_ids[sel][1]
            save_settings(self._settings)

    # ---- recording ----
    def _callback(self, indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        self._frames.append(indata.copy())

    def on_record(self, _evt):
        if not self._recording:
            self._frames = []
            self._audio = None
            try:
                self._stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=CHANNELS,
                    dtype=DTYPE,
                    device=self._selected_device(),
                    callback=self._callback,
                )
                self._stream.start()
            except Exception as exc:
                wx.MessageBox(
                    f"Could not open the microphone:\n{exc}",
                    "Audio error",
                    wx.OK | wx.ICON_ERROR,
                )
                return
            self._recording = True
            self.btn_rec.SetLabel("Stop  (Alt+R)")
            self.btn_preview.Disable()
            self.btn_save.Disable()
            self.mic_choice.Disable()
            self.btn_refresh_mics.Disable()
            self.status.SetLabel("● Recording… 0.0s")
            self.timer.Start(100)
        else:
            self.timer.Stop()
            self._recording = False
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
            if self._frames:
                audio = np.concatenate(self._frames, axis=0)
                trim = int(TRIM_TAIL_SECONDS * SAMPLE_RATE)
                # Only trim if something meaningful survives, else keep it all.
                if len(audio) > trim:
                    audio = audio[:-trim]
                self._audio = audio
                secs = len(self._audio) / SAMPLE_RATE
                self.status.SetLabel(
                    f"Recorded {secs:.1f}s (trimmed last "
                    f"{TRIM_TAIL_SECONDS:.2f}s) — Preview to check, then Save."
                )
                self.btn_preview.Enable()
            else:
                self.status.SetLabel("Nothing recorded.")
            self.btn_rec.SetLabel("Record  (Alt+R)")
            self.mic_choice.Enable(bool(self._device_ids))
            self.btn_refresh_mics.Enable()
            self._refresh_save_state()

    def on_timer(self, _evt):
        total = sum(len(f) for f in self._frames)
        self.status.SetLabel(f"● Recording… {total / SAMPLE_RATE:.1f}s")

    def on_preview(self, _evt):
        if self._audio is None:
            return
        try:
            sd.stop()  # restart cleanly if a preview is already playing
            sd.play(self._audio, SAMPLE_RATE)
            self.status.SetLabel("▶ Previewing…")
        except Exception as exc:
            wx.MessageBox(f"Preview error:\n{exc}", "Audio error",
                          wx.OK | wx.ICON_ERROR)

    def on_text_change(self, _evt):
        self._refresh_save_state()

    def _refresh_save_state(self):
        """Save is only possible with BOTH a recording and transcript text."""
        has_audio = self._audio is not None
        has_text = bool(sanitize_text(self.txt.GetValue()))
        self.btn_save.Enable(has_audio and has_text)

    def on_preview_shortcut(self, evt):
        """Alt+V: only act when Preview is actually available."""
        if self.btn_preview.IsEnabled():
            self.on_preview(evt)

    def on_save_shortcut(self, evt):
        """Alt+S: only act when Save is actually available."""
        if self.btn_save.IsEnabled():
            self.on_save(evt)

    # ---- save ----
    def on_save(self, _evt):
        if self._audio is None:
            wx.MessageBox("Record a clip first.", "Nothing to save",
                          wx.OK | wx.ICON_WARNING)
            return
        text = sanitize_text(self.txt.GetValue())
        if not text:
            wx.MessageBox("Type the transcript first.", "No transcript",
                          wx.OK | wx.ICON_WARNING)
            return

        # Auto-name from the highest existing WAV — no prompt, one-click save.
        wav_name = f"{next_filename()}.wav"
        wav_path = WAV_DIR / wav_name

        WAV_DIR.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(self._audio.tobytes())

        self._append_csv(wav_name, text)

        self.status.SetLabel(f"Saved {wav_name}  (+ metadata.csv)")
        self._update_count()

        # reset for the next take
        self.txt.SetValue("")
        self._audio = None
        self.btn_preview.Disable()
        self.btn_save.Disable()
        self.txt.SetFocus()

    def _append_csv(self, wav_name, text):
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        if CSV_PATH.exists():
            for ln in CSV_PATH.read_text(encoding="utf-8").splitlines():
                # drop any prior row for this filename (clean overwrite)
                if ln.split("|", 1)[0].strip() != wav_name:
                    lines.append(ln)
        lines.append(f"{wav_name}|{text}")
        CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _update_count(self):
        count = 0
        if CSV_PATH.exists():
            count = sum(
                1 for ln in CSV_PATH.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
        self.SetStatusText(f"{count} clip(s) in metadata.csv   |   {WAV_DIR}")

    # ---- dataset stats & validation ----
    def on_check_dataset(self, _evt):
        report = []

        # --- audio on disk ---
        WAV_DIR.mkdir(parents=True, exist_ok=True)
        durations = {}        # name -> seconds (readable wavs only)
        unreadable = []
        nonstandard = []      # not 22050 / mono / 16-bit
        for w in sorted(WAV_DIR.glob("*.wav")):
            try:
                with wave.open(str(w), "rb") as wf:
                    fr, ch, sw, n = (wf.getframerate(), wf.getnchannels(),
                                     wf.getsampwidth(), wf.getnframes())
                durations[w.name] = n / float(fr) if fr else 0.0
                if (fr, ch, sw) != (SAMPLE_RATE, CHANNELS, 2):
                    nonstandard.append(f"{w.name}  ({fr} Hz, {ch}ch, {sw * 8}-bit)")
            except Exception as exc:
                unreadable.append(f"{w.name}: {exc}")

        total = sum(durations.values())
        n_clips = len(durations)
        mins, secs = divmod(total, 60)
        avg = total / n_clips if n_clips else 0.0

        report.append("=== AUDIO (dataset/wav) ===")
        report.append(f"Clips:            {n_clips}")
        report.append(f"Total duration:   {int(mins)} min {secs:.0f} s   ({total:.1f}s)")
        if n_clips:
            report.append(f"Per clip:         avg {avg:.1f}s | "
                          f"min {min(durations.values()):.1f}s | "
                          f"max {max(durations.values()):.1f}s")
        target_s = 60 * 60  # ~60 min good-fine-tune target
        report.append(f"Toward ~60 min:   {min(100, total / target_s * 100):.0f}%")

        # --- CSV validation ---
        errors, warnings = [], []
        csv_names = []
        if not CSV_PATH.exists():
            errors.append("metadata.csv does not exist.")
        else:
            seen = {}
            for i, ln in enumerate(CSV_PATH.read_text(encoding="utf-8").splitlines(), 1):
                if not ln.strip():
                    warnings.append(f"line {i}: blank line")
                    continue
                parts = ln.split("|")
                if len(parts) != 2:
                    errors.append(
                        f"line {i}: expected 'filename.wav|text' (1 pipe), "
                        f"found {len(parts) - 1}")
                    continue
                fname, text = parts[0].strip(), parts[1].strip()
                csv_names.append(fname)
                if not fname.lower().endswith(".wav"):
                    errors.append(f"line {i}: '{fname}' does not end in .wav")
                if not text:
                    errors.append(f"line {i}: empty transcript for '{fname}'")
                if fname in seen:
                    errors.append(f"line {i}: duplicate of '{fname}' (first at line {seen[fname]})")
                else:
                    seen[fname] = i
                if not (WAV_DIR / fname).exists():
                    errors.append(f"line {i}: wav missing -> dataset/wav/{fname}")

        orphans = [w for w in durations if w not in set(csv_names)]

        report.append("")
        report.append("=== CSV (dataset/metadata.csv) ===")
        report.append(f"Rows referencing a wav: {len(csv_names)}")

        report.append("")
        if errors:
            report.append(f"!!! {len(errors)} ERROR(S):")
            report += [f"  - {e}" for e in errors]
        else:
            report.append("No CSV errors. OK")

        if unreadable:
            report.append("")
            report.append(f"{len(unreadable)} unreadable wav(s):")
            report += [f"  - {u}" for u in unreadable]
        if nonstandard:
            report.append("")
            report.append(f"{len(nonstandard)} wav(s) NOT 22050/mono/16-bit "
                          f"(librosa will still resample, but best to re-record):")
            report += [f"  - {n}" for n in nonstandard]
        if orphans:
            report.append("")
            report.append(f"{len(orphans)} wav(s) on disk with no metadata.csv row "
                          f"(won't be used):")
            report += [f"  - {o}" for o in sorted(orphans)]
        if warnings:
            report.append("")
            report.append(f"{len(warnings)} warning(s):")
            report += [f"  - {w}" for w in warnings]

        self.SetStatusText(
            f"{n_clips} clips, {int(mins)}m {secs:.0f}s  |  "
            f"{len(errors)} error(s), {len(orphans)} orphan(s)")
        dlg = ScrolledMessageDialog(self, "\n".join(report),
                                    "Dataset stats & CSV check", size=(640, 500))
        dlg.ShowModal()
        dlg.Destroy()

    def on_close(self, _evt):
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
            sd.stop()
        finally:
            self.Destroy()


def main():
    app = wx.App(False)
    RecorderFrame().Show()
    app.MainLoop()


if __name__ == "__main__":
    main()
