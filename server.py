"""Local web server for the speech enhancer UI.

    .venv\Scripts\python.exe server.py      -> http://127.0.0.1:8765
"""
from __future__ import annotations

import base64
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import signal

from enhancer import PRESETS, ai, config_for, run
from enhancer.audio_io import load, save

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
WEB = ROOT / "web" / "dist"
WORK.mkdir(exist_ok=True)

app = FastAPI(title="Speech Enhancer")


def _job(job: str) -> Path:
    d = WORK / Path(job).name
    if not (d / "input.wav").exists():
        raise HTTPException(404, "unknown job")
    return d


def _spectrogram(x: np.ndarray, sr: int, max_cols: int = 1200, rows: int = 256) -> dict:
    n = 1 << int(np.ceil(np.log2(0.032 * sr)))
    hop = max(n // 4, int(np.ceil(len(x) / max_cols)))
    f, _, S = signal.spectrogram(x, sr, window="hann", nperseg=n, noverlap=max(0, n - hop), mode="magnitude")
    S = 20 * np.log10(S + 1e-10)
    # Map frequency axis onto `rows` bins, log-spaced 50 Hz..Nyquist (speech detail low down).
    edges = np.geomspace(50, sr / 2, rows + 1)
    idx = np.clip(np.searchsorted(f, edges), 0, len(f) - 1)
    img = np.stack([S[idx[i]:max(idx[i + 1], idx[i] + 1)].max(axis=0) for i in range(rows)])
    top = np.percentile(img, 99.5)
    img = np.clip((img - (top - 80)) / 80, 0, 1)  # 80 dB display range
    data = (img[::-1] * 255).astype(np.uint8)  # high freq at top
    return {"w": int(data.shape[1]), "h": rows, "fmin": 50, "fmax": sr / 2,
            "data": base64.b64encode(data.tobytes()).decode()}


@app.get("/api/presets")
def presets():
    have = ai.available()
    return [{"name": k, "params": v, "available": not v.get("model") or have.get(v["model"], False)}
            for k, v in PRESETS.items()]


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    job = uuid.uuid4().hex[:12]
    d = WORK / job
    d.mkdir()
    raw = d / ("raw" + Path(file.filename or "x.wav").suffix.lower())
    with raw.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    try:
        x, sr = load(str(raw))
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"could not read audio: {e}")
    save(str(d / "input.wav"), x, sr)
    return {"job": job, "name": file.filename, "sr": sr, "duration": len(x) / sr,
            "spectrogram": _spectrogram(x, sr)}


class ProcessReq(BaseModel):
    job: str
    preset: str
    gain_floor_db: float | None = None
    lowpass_hz: float | None = None
    noise_start: float | None = None
    noise_end: float | None = None
    gate: bool | None = None
    model_atten_db: float | None = None


@app.post("/api/process")
def process(req: ProcessReq):
    d = _job(req.job)
    if req.preset not in PRESETS:
        raise HTTPException(400, "unknown preset")
    x, sr = load(str(d / "input.wav"))
    overrides = req.model_dump(exclude={"job", "preset"})
    cfg = config_for(req.preset, **overrides)
    if cfg.model and not ai.available().get(cfg.model):
        raise HTTPException(400, f"{cfg.model} not installed")
    t = time.perf_counter()
    y = run(x, sr, cfg)
    elapsed = time.perf_counter() - t
    out_id = f"{req.preset}-{uuid.uuid4().hex[:6]}"
    save(str(d / f"{out_id}.wav"), y, sr)
    return {"id": out_id, "preset": req.preset, "log": cfg.log, "seconds": elapsed,
            "url": f"/api/audio/{req.job}/{out_id}", "spectrogram": _spectrogram(y, sr)}


@app.get("/api/audio/{job}/{name}")
def audio(job: str, name: str):
    p = _job(job) / f"{Path(name).name}.wav"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav", filename=f"{name}.wav")


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")

if __name__ == "__main__":
    print("Speech Enhancer UI: http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765)
