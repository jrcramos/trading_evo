# Research script (2026-10-02): rank the pretraining universe by how much each series TRADES, so recipes can be trained on liquid instruments only.
# Downloads daily Close and Volume (Yahoo, 2019-09 onward) for the stock / ETF / crypto / futures series, saves median dollar volume per window.
# Run from the repo root: python scripts/research/global_nn/liquidity.py
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf
ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "scripts" / "research" / "_work" / "global_nn"
z = np.load(WORK / "universe.npz", allow_pickle=True)
names, kinds = z["names"].astype(str), z["kinds"].astype(str)
want = [(n, n[2:]) for n, k in zip(names, kinds) if k in ("stock", "stock400", "etf", "crypto", "commodity") and n.startswith("Y_")]
extra = [("Y_" + t, t) for t in ("MSTR", "NVDA", "GOOGL", "BRK-B") if ("Y_" + t) not in {w[0] for w in want}]
want += extra
tick = [t for _, t in want]
frames = []
for i in range(0, len(tick), 80):
    chunk = tick[i:i + 80]
    d = yf.download(chunk, start="2019-09-01", auto_adjust=False, progress=False, threads=True, group_by="column")
    frames.append((d["Close"], d["Volume"]))
    print(time.strftime("%H:%M:%S"), i + len(chunk), "/", len(tick), flush=True)
close = pd.concat([f[0] for f in frames], axis=1); vol = pd.concat([f[1] for f in frames], axis=1)
dv = (close * vol)
dv.to_parquet(WORK / "dollar_volume_daily.parquet")
print(dv.shape, dv.index.min(), dv.index.max())
