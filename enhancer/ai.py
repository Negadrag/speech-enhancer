"""AI denoiser back-ends. Each is optional: missing packages raise a clear error.

Install (in the Python 3.12 venv, see README):
    deepfilternet  -> pip install deepfilternet   (needs torch/torchaudio)
"""
from __future__ import annotations

import numpy as np

from .audio_io import resample

_dfn_cache: dict = {}


def available() -> dict[str, bool]:
    import importlib.util as u

    return {"deepfilternet": u.find_spec("df") is not None and u.find_spec("torch") is not None}


def deepfilternet(x: np.ndarray, sr: int, atten_lim_db: float | None = None) -> np.ndarray:
    """DeepFilterNet 3 (48 kHz). `atten_lim_db` caps suppression (e.g. 20) to keep it natural."""
    try:
        import sys
        import types

        import torch
        # DeepFilterNet 0.5.6 imports torchaudio.backend.common, removed in torchaudio>=2.1.
        if "torchaudio.backend.common" not in sys.modules:
            try:
                import torchaudio.backend.common  # noqa: F401
            except ImportError:
                shim = types.ModuleType("torchaudio.backend.common")
                shim.AudioMetaData = object
                sys.modules["torchaudio.backend"] = types.ModuleType("torchaudio.backend")
                sys.modules["torchaudio.backend.common"] = shim
        from df.enhance import enhance, init_df
        import df.logger as _dflog

        # DeepFilterNet shells out to `git` to log a commit hash, which crashes on PCs
        # without git (e.g. the offline bundle). The hash is only cosmetic.
        _dflog.get_commit_hash = lambda: None
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("DeepFilterNet not installed: pip install torch torchaudio deepfilternet") from e
    if "model" not in _dfn_cache:
        import os

        # Portable/offline bundles ship the weights and point DF_MODEL_DIR at them;
        # otherwise DeepFilterNet downloads DeepFilterNet3 to its user cache on first use.
        model_dir = os.environ.get("DF_MODEL_DIR") or None
        model, state, _ = init_df(model_base_dir=model_dir, log_level="ERROR")
        _dfn_cache.update(model=model, state=state)
    model, state = _dfn_cache["model"], _dfn_cache["state"]
    target_sr = state.sr()
    y = resample(x, sr, target_sr)
    out = enhance(model, state, torch.from_numpy(y)[None], atten_lim_db=atten_lim_db)
    out = out.squeeze(0).cpu().numpy().astype(np.float32)
    return resample(out, target_sr, sr)[: len(x)]


BACKENDS = {"deepfilternet": deepfilternet}
