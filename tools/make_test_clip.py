"""Build a synthetic test clip: voiced 'speech-like' signal + AC whir + radio hiss/crackle.

Writes samples/synthetic_clean.wav and samples/synthetic_noisy.wav so the DSP chain can be
scored objectively before real recordings are available. It is NOT real speech, so treat
scores as a sanity check only; judge real clips by ear.
"""
from pathlib import Path
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enhancer.audio_io import save  # noqa: E402

SR, DUR, SNR_DB = 16000, 12.0, -3.0
rng = np.random.default_rng(0)
t = np.arange(int(SR * DUR)) / SR

# --- speech-like: glottal pulse train through moving formant filters, syllabic envelope
f0 = 120 + 25 * np.sin(2 * np.pi * 0.7 * t) + 10 * np.sin(2 * np.pi * 3.1 * t)
phase = np.cumsum(f0) / SR
src = signal.sawtooth(2 * np.pi * phase, 0.1) + 0.05 * rng.standard_normal(len(t))
speech = np.zeros_like(t)
seg = int(0.2 * SR)
formants = [(700, 1200, 2600), (300, 2300, 3000), (500, 900, 2400), (400, 1900, 2550)]
for i in range(0, len(t), seg):
    chunk = src[i:i + seg]
    out = np.zeros_like(chunk)
    for f in formants[(i // seg) % len(formants)]:
        b, a = signal.iirpeak(f, 8, fs=SR)
        out += signal.lfilter(b, a, chunk)
    speech[i:i + seg] = out
syll = np.clip(np.sin(2 * np.pi * 2.2 * t), 0, None) ** 0.6
words = (np.sin(2 * np.pi * 0.25 * t) > -0.3).astype(float)  # pauses between phrases
words = signal.convolve(words, np.ones(400) / 400, mode="same")
speech *= syll * words
speech /= np.sqrt(np.mean(speech ** 2))

# --- AC whir: 60 Hz harmonics, fan blade tone, low-passed broadband airflow
ac = sum(0.3 / k * np.sin(2 * np.pi * 60 * k * t + k) for k in range(1, 6))
ac += 0.25 * np.sin(2 * np.pi * 437 * t)
air = signal.sosfilt(signal.butter(2, 600, fs=SR, output="sos"), rng.standard_normal(len(t)))
ac += air / np.std(air) * 0.6
# --- radio: band-limited hiss plus crackle bursts
hiss = signal.sosfilt(signal.butter(4, [300, 3800], "bandpass", fs=SR, output="sos"),
                      rng.standard_normal(len(t)))
hiss /= np.std(hiss)
crackle = (rng.random(len(t)) < 0.0008) * rng.standard_normal(len(t)) * 6
noise = ac / np.std(ac) + hiss + crackle
noise /= np.sqrt(np.mean(noise ** 2))
noise *= 10 ** (-SNR_DB / 20)

noisy = speech + noise
scale = 0.9 / np.max(np.abs(noisy))
out = Path(__file__).resolve().parents[1] / "samples"
out.mkdir(exist_ok=True)
save(str(out / "synthetic_clean.wav"), speech * scale, SR)
save(str(out / "synthetic_noisy.wav"), noisy * scale, SR)
print(f"wrote {out} (SNR {SNR_DB} dB)")
