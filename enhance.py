r"""Command-line speech cleaner.

Examples:
    python enhance.py samples\clip.wav                      # default 'dsp' preset
    python enhance.py samples\clip.wav --preset radio
    python enhance.py samples\clip.wav --noise 0.0 1.5      # use 0-1.5 s as noise profile
    python enhance.py samples\clip.wav --compare            # every available preset -> out\
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from enhancer import PRESETS, ai, config_for, run
from enhancer.audio_io import load, save


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--preset", default="dsp", choices=sorted(PRESETS))
    p.add_argument("--compare", action="store_true", help="run every available preset")
    p.add_argument("--noise", nargs=2, type=float, metavar=("START", "END"),
                   help="speech-free stretch (seconds) to learn the noise from")
    p.add_argument("--floor", type=float, help="suppression floor in dB, e.g. -25")
    p.add_argument("--lowpass", type=float, help="low-pass cutoff Hz (e.g. 4000 for radio)")
    p.add_argument("-o", "--outdir", type=Path, default=Path("out"))
    a = p.parse_args()

    have_ai = ai.available()
    presets = sorted(PRESETS) if a.compare else [a.preset]
    a.outdir.mkdir(parents=True, exist_ok=True)

    for path in a.inputs:
        x, sr = load(str(path))
        print(f"{path.name}: {len(x) / sr:.1f} s @ {sr} Hz")
        for name in presets:
            cfg = config_for(name, gain_floor_db=a.floor, lowpass_hz=a.lowpass,
                             noise_start=a.noise[0] if a.noise else None,
                             noise_end=a.noise[1] if a.noise else None)
            if cfg.model and not have_ai.get(cfg.model):
                print(f"  {name:<11} skipped ({cfg.model} not installed)")
                continue
            t = time.perf_counter()
            y = run(x, sr, cfg)
            out = a.outdir / f"{path.stem}.{name}.wav"
            save(str(out), y, sr)
            print(f"  {name:<11} {time.perf_counter() - t:5.2f} s -> {out}   [{'; '.join(cfg.log)}]")


if __name__ == "__main__":
    main()
