# Speech Enhancement

Cleans speech recorded under heavy noise (radio static/hiss, air-conditioner whir).

## Chain

`high-pass -> [low-pass] -> auto hum/tone notches -> noise suppression -> [AI model] -> [gate] -> normalize`

| Preset | What it does | Needs |
|---|---|---|
| `dsp-light` | Wiener filter, gentle (-12 dB floor) | numpy, scipy |
| `dsp` (default) | log-MMSE suppression, -20 dB floor | numpy, scipy |
| `dsp-strong` | log-MMSE -30 dB + gate | numpy, scipy |
| `spectral` | classic spectral subtraction (for comparison) | numpy, scipy |
| `radio` | adds 4 kHz low-pass, -25 dB + gate | numpy, scipy |
| `ai` | DeepFilterNet 3 only | torch, deepfilternet |
| `hybrid` | light Wiener then DeepFilterNet | torch, deepfilternet |

## Use

```
python enhance.py samples\clip.wav --compare          # every preset -> out\
python enhance.py samples\clip.wav --preset radio --noise 0 1.5
```

`--noise START END` points at a speech-free stretch (seconds) for the noise profile; without it the
noise is estimated automatically from the quietest frames in each frequency band.

## Testing

```
python tools\make_test_clip.py      # synthetic speech-like clip + AC + radio noise at -3 dB SNR
python tools\score.py samples\synthetic_clean.wav samples\synthetic_noisy.wav out\*.wav
```

## AI models (setup)

DeepFilterNet needs Python 3.11 (its Windows builds stop at 3.11) and a CUDA build of PyTorch for the RTX 5080:

```
python -m uv venv --python 3.11 .venv
python -m uv pip install --python .venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m uv pip install --python .venv\Scripts\python.exe deepfilternet numpy scipy soundfile
```

## Web UI

```
.\start.ps1                # builds the UI if needed, opens http://127.0.0.1:8765
```

Open or drop a recording, tick the presets to compare, and press Process. Each result gets a
spectrogram. Press Space to play and 1-9 to switch tracks without losing your place (level-matched,
so louder doesn't sound "better"). Shift-drag on the original's spectrogram to mark a speech-free
stretch as the noise profile. For UI development: `server.py` plus `npm run dev` in `web\` (proxies `/api`).
Uploaded files and results are kept in `work\`.

## Offline portable bundle (GPU)

```n.\build_bundle.ps1        # -> dist\SpeechEnhancer (about 4.4 GB), add -Zip for a zip
```

Copy dist\SpeechEnhancer to the offline PC (USB drive formatted exFAT or NTFS) and double-click
"Start Speech Enhancer.bat". It contains Python, PyTorch (CUDA 12.8), the web UI and the DeepFilterNet3 weights,
so nothing is downloaded. The target needs an NVIDIA driver 570 or newer for the GPU; it falls back to the CPU otherwise.

