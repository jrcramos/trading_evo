# 2026-10-02: the user's challenge: "a model trained on data should beat a coin flip ON that data". Measure it, on the shipped network (trained on
# everything up to 2026-10-01, so every window below is IN its training set) and, as a reference, the same network on windows it never saw is
# the out-of-time number in meta.json. Run from the repo root: python scripts/research/global_nn/in_sample_check.py
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import train_eval as te
from train_eval import APP, Gather, Universe, predict
from core import nn_models
import json
U = Universe(); G = Gather(U)
meta = json.loads((Path(te.ROOT) / "models/global_nn/meta.json").read_text())
nets = []
for m in meta["models"]:
    n = nn_models.build(m["kind"]).to(te.dev)
    n.load_state_dict(torch.load(Path(te.ROOT) / "models/global_nn" / m["file"], map_location=te.dev, weights_only=True)); n.eval(); nets.append(n)
ids = {a: int(np.where(U.names == n)[0][0]) for a, n in APP.items()}
rows = []
for a, s in ids.items():
    idx = np.nonzero(U.valid & (U.sid == s))[0][::3]
    p = np.mean([predict(n, G, idx) for n in nets], axis=0)
    y = U.up[idx]
    rows.append((a, len(idx), y.mean(), roc_auc_score(y, p), np.mean((p > 0.5) == (y > 0)), p.mean()))
    print(f"{a:8} windows {len(idx):6d}  up-rate {y.mean()*100:5.1f}%  IN-SAMPLE AUC {rows[-1][3]:.3f}  accuracy(p>0.5) {rows[-1][4]*100:5.1f}%  mean p {p.mean():.3f}")
# the whole training universe, a random 300k sample
rng = np.random.default_rng(0)
idx = rng.choice(np.nonzero(U.valid)[0], 300_000, replace=False)
p = np.mean([predict(n, G, idx) for n in nets], axis=0); y = U.up[idx]
print(f"ALL TRAINING WINDOWS (300k random): in-sample AUC {roc_auc_score(y, p):.3f}, accuracy(p>0.5) {np.mean((p>0.5)==(y>0))*100:.1f}%, base up-rate {y.mean()*100:.1f}%")
