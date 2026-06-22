<#
.SYNOPSIS
    Loudness-normalize every WAV in the Piper dataset to a consistent level and
    the Piper-required format (22050 Hz / mono / 16-bit PCM) using ffmpeg.

.DESCRIPTION
    Runs ffmpeg's EBU R128 `loudnorm` filter two-pass per file (pass 1 measures,
    pass 2 applies the measured values) for accurate, consistent loudness across
    the whole dataset. Files are rewritten in place; originals are copied once to
    "<WavDir>_backup" first unless -NoBackup is given.

.PARAMETER WavDir
    Folder of WAVs. Defaults to dataset\wav next to this script.

.PARAMETER TargetI
    Integrated loudness target in LUFS. Default -18 (a bit hotter than the
    -23 EBU R128 broadcast standard, common for TTS datasets).

.PARAMETER TargetTP
    Maximum true peak in dBTP. Default -2.

.PARAMETER TargetLRA
    Target loudness range. Default 7.

.PARAMETER SampleRate
    Output sample rate in Hz. Default 22050 (what Piper trains on).

.PARAMETER NoBackup
    Skip backing up the originals.

.EXAMPLE
    ./normalize_wavs.ps1
    ./normalize_wavs.ps1 -TargetI -20
    ./normalize_wavs.ps1 -WavDir D:\clips -NoBackup
#>
[CmdletBinding()]
param(
    [string]$WavDir = (Join-Path $PSScriptRoot 'dataset\wav'),
    [double]$TargetI = -18.0,
    [double]$TargetTP = -2.0,
    [double]$TargetLRA = 7.0,
    [int]$SampleRate = 22050,
    [switch]$NoBackup
)

$ErrorActionPreference = 'Stop'

$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    Write-Error "ffmpeg not found on PATH. Install it (e.g. 'winget install Gyan.FFmpeg') and reopen the terminal."
    exit 1
}

if (-not (Test-Path -LiteralPath $WavDir)) {
    Write-Error "WAV dir not found: $WavDir"
    exit 1
}

$wavs = Get-ChildItem -LiteralPath $WavDir -Filter *.wav -File | Sort-Object Name
if ($wavs.Count -eq 0) {
    Write-Host "No .wav files in $WavDir — nothing to do."
    exit 0
}

# --- back up originals once ---
if (-not $NoBackup) {
    $backupDir = "${WavDir}_backup"
    if (Test-Path -LiteralPath $backupDir) {
        Write-Host "Backup dir already exists, leaving it as-is: $backupDir"
    }
    else {
        New-Item -ItemType Directory -Path $backupDir | Out-Null
        Copy-Item -LiteralPath $wavs.FullName -Destination $backupDir
        Write-Host "Backed up $($wavs.Count) file(s) to $backupDir"
    }
}

$tmpDir = Join-Path $WavDir '.normalize_tmp'
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$i = 0
$failed = @()
foreach ($w in $wavs) {
    $i++
    Write-Host ("[{0}/{1}] {2}" -f $i, $wavs.Count, $w.Name)

    # --- pass 1: measure loudness, get JSON stats ---
    $measureFilter = "loudnorm=I=$TargetI`:TP=$TargetTP`:LRA=$TargetLRA`:print_format=json"
    $log = & $ffmpeg.Source -hide_banner -nostats -i $w.FullName -af $measureFilter -f null - 2>&1 | Out-String

    $jsonMatch = [regex]::Match($log, '(?s)\{.*\}')
    if (-not $jsonMatch.Success) {
        Write-Warning "  could not read loudnorm stats; skipping (original untouched)."
        $failed += $w.Name
        continue
    }
    $m = $jsonMatch.Value | ConvertFrom-Json

    # --- pass 2: apply with measured values, enforce Piper format ---
    $applyFilter = "loudnorm=I=$TargetI`:TP=$TargetTP`:LRA=$TargetLRA" +
        ":measured_I=$($m.input_i):measured_TP=$($m.input_tp)" +
        ":measured_LRA=$($m.input_lra):measured_thresh=$($m.input_thresh)" +
        ":offset=$($m.target_offset):linear=true"

    $tmpOut = Join-Path $tmpDir $w.Name
    & $ffmpeg.Source -hide_banner -nostats -y -i $w.FullName `
        -af $applyFilter -ar $SampleRate -ac 1 -c:a pcm_s16le $tmpOut 2>&1 | Out-Null

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmpOut)) {
        Write-Warning "  ffmpeg failed; original left untouched."
        $failed += $w.Name
        continue
    }
    Move-Item -LiteralPath $tmpOut -Destination $w.FullName -Force
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

$ok = $wavs.Count - $failed.Count
Write-Host ""
Write-Host ("Done. Normalized {0}/{1} file(s) to I={2} LUFS / TP={3} dBTP, {4} Hz mono 16-bit." -f `
        $ok, $wavs.Count, $TargetI, $TargetTP, $SampleRate)
if ($failed.Count) {
    Write-Warning ("{0} file(s) skipped/failed: {1}" -f $failed.Count, ($failed -join ', '))
}
