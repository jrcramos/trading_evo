"""
Pretrained global network: P(an asset rises over the next 21 bars), from its last 256 daily returns.

Trained once on every public daily price series that could be downloaded (Ken French industry portfolios from 1926, Yahoo
stocks/indices/ETFs/FX/crypto/commodities; training code in scripts/training/global_nn/) and applied, unchanged, to the app's
assets. It is the third voice next to the KNN and TimesFM and is INFORMATIONAL: it never vetoes or sizes a trade. Every reading is logged to the forward ledger instead,
which is where its skill will be judged on data it cannot have seen.

Checkpoints live in models/global_nn/ together with meta.json (written by scripts/training/global_nn/train_final.py):
    {"trained_through": "2026-09-10", "models": [{"file": "gru_s0.pt", "kind": "gru", "seed": 0}, ...], "evidence": {...}}
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger("OmniKNN-NN")

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "global_nn"
META_PATH = MODEL_DIR / "meta.json"
MAX_AGE_DAYS = 400          # a network trained longer ago than this is flagged stale on the card


class NNEngine:
    def __init__(self, model_dir: Optional[Path] = None):
        self.dir = Path(model_dir) if model_dir else MODEL_DIR
        self._models: Optional[List[Any]] = None
        self._meta: Dict[str, Any] = {}
        self._mtime: Optional[float] = None

    # ------------------------------------------------------------------
    def _meta_path(self) -> Path:
        return self.dir / "meta.json"

    def available(self) -> bool:
        return self._meta_path().exists()

    def _load(self) -> bool:
        path = self._meta_path()
        if not path.exists():
            return False
        mtime = path.stat().st_mtime
        if self._models is not None and self._mtime == mtime:
            return True
        try:
            import torch
            from core import nn_models

            meta = json.loads(path.read_text(encoding="utf-8"))
            models = []
            for m in meta.get("models", []):
                net = nn_models.build(m["kind"])
                net.load_state_dict(torch.load(self.dir / m["file"], map_location="cpu", weights_only=True))
                net.eval()
                models.append(net)
            if not models:
                return False
            self._models, self._meta, self._mtime = models, meta, mtime
            return True
        except Exception as e:
            logger.warning(f"Pretrained network unavailable: {e}")
            self._models = None
            return False

    # ------------------------------------------------------------------
    def predict(self, closes: Sequence[float], as_of: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """P(up over 21 bars) from the closes of CLOSED bars (oldest first). None when unavailable or too short."""
        from core.nn_models import T

        px = np.asarray(closes, dtype=float)
        px = px[np.isfinite(px)]
        if len(px) < T + 1 or (px <= 0).any() or not self._load():
            return None
        import torch
        from core import nn_models

        r = np.diff(np.log(px))[-T:].astype("float32")
        x = torch.from_numpy(r)[None, :]
        with torch.no_grad():
            xx, s = nn_models.prep(x)
            members = [float(torch.sigmoid(net(xx, s))[0]) for net in self._models]
        trained = str(self._meta.get("trained_through") or "")
        stale = False
        try:
            import pandas as pd

            stale = bool(trained) and (pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timestamp(trained)).days > MAX_AGE_DAYS
        except Exception as e:
            logger.warning(f"pretrained model age unknown (staleness not checked) ({type(e).__name__}: {e})")
        p = float(np.mean(members))
        return {
            "p_up": round(p, 4),
            "direction": "UP" if p >= 0.5 else "DOWN",
            "members": [round(m, 4) for m in members],
            "n_models": len(members),
            "context_bars": T,
            "horizon_bars": 21,
            "trained_through": trained or None,
            "as_of": as_of,
            "stale": stale,
            "evidence": self._meta.get("evidence") or {},
            "note": "Informational only: never vetoes or sizes a trade; judged on the forward ledger.",
        }


_ENGINE: Optional[NNEngine] = None


def get_engine() -> NNEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = NNEngine()
    return _ENGINE
