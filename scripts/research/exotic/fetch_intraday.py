# Lane A idea 9 (exotic round 2): download Binance spot 5-minute klines for BTCUSDT / ETHUSDT (PUBLIC market data, no key, no account).
# Source: https://api.binance.com/api/v3/klines (1000 bars per call, ~0.25 s between calls, far below the rate limit; resumable).
# Output: scripts/research/_work/exotic/intraday/<SYMBOL>_5m.npz  (open_time ms, open, high, low, close, volume, n_trades, taker_buy_base)
import sys, time, json, urllib.request
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "_work" / "exotic" / "intraday"
OUT.mkdir(parents=True, exist_ok=True)
HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
START_MS = {"BTCUSDT": 1502928000000, "ETHUSDT": 1502928000000}      # 2017-08-17 (Binance listing); ETH history simply starts when listed
STEP = 5 * 60 * 1000


def call(sym, start, host):
    url = f"{host}/api/v3/klines?symbol={sym}&interval=5m&startTime={start}&limit=1000"
    for att in range(6):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            print("retry", att, e, flush=True)
            time.sleep(2 + 3 * att)
    raise RuntimeError("giving up " + url)


def main():
    end_ms = int(time.time() * 1000)
    for sym in (sys.argv[1:] or ["BTCUSDT", "ETHUSDT"]):
        part = OUT / f"{sym}_5m.part.npy"
        rows = list(np.load(part)) if part.exists() else []
        start = int(rows[-1][0]) + STEP if rows else START_MS[sym]
        host = HOSTS[0]
        n = 0
        t0 = time.time()
        while start < end_ms:
            try:
                k = call(sym, start, host)
            except RuntimeError:
                host = HOSTS[1]
                k = call(sym, start, host)
            if not k:
                break
            for r in k:
                rows.append([int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[8]), float(r[9])])
            start = int(k[-1][0]) + STEP
            n += 1
            if n % 100 == 0:
                np.save(part, np.array(rows))
                print(sym, time.strftime("%Y-%m-%d", time.gmtime(start / 1000)), len(rows), f"{time.time()-t0:.0f}s", flush=True)
            time.sleep(0.25)
            if len(k) < 1000 and start >= end_ms - 2 * STEP:
                break
        a = np.array(rows)
        a = a[np.argsort(a[:, 0])]
        a = a[np.r_[True, np.diff(a[:, 0]) > 0]]
        np.savez_compressed(OUT / f"{sym}_5m.npz", t=a[:, 0].astype(np.int64), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], v=a[:, 5], ntr=a[:, 6], tb=a[:, 7])
        np.save(part, a)
        print("saved", sym, len(a), time.strftime("%Y-%m-%d %H:%M", time.gmtime(a[0, 0] / 1000)), "->", time.strftime("%Y-%m-%d %H:%M", time.gmtime(a[-1, 0] / 1000)), flush=True)


if __name__ == "__main__":
    main()
