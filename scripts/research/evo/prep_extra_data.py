"""Datasets for run_evo_inputs_test.m (extra_inputs.py), next to the app's 230 inputs:
  _work/evo/data_x   BTC and ETH with mkt_* (market stress) and pos_* (crypto positioning);
  _work/evo/data_xs  SP500, NVDA, GOOGL with mkt_* only, one business day behind (stress_features_strict), and BTC in the same
                     columns because the leverage of every asset is set against BTC's daily risk (evo_prepare.m).
Needs the make_inputs features of train_assets.py / export_evo_features.m and extra_inputs.py's raw files.

    python -m scripts.research.evo.prep_extra_data            crypto
    python -m scripts.research.evo.prep_extra_data --stocks   stocks
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings                                  # noqa: E402
from scripts.research.evo import prep_evo_data as prep         # noqa: E402

if __name__ == "__main__":
    s = app_settings.load()
    stocks = "--stocks" in sys.argv
    out = prep.WORK / ("data_xs" if stocks else "data_x")
    out.mkdir(parents=True, exist_ok=True)
    for a in (("BTC", "SP500", "NVDA", "GOOGL") if stocks else ("BTC", "ETH")):
        d = prep.build(a, s, with_knn=False, extra="stress_strict" if stocks else True)
        sio.savemat(out / f"{a}_evo.mat", d, do_compression=True)
        names = list(d["feature_names"]); role = d["role"]; Z = d["Z"]
        print(f"{a}: {Z.shape[0]} rows x {Z.shape[1]} inputs ({d['n_constant']} empty on train rows), {d['dates'][0]} .. {d['dates'][-1]}")
        for pre in ("mkt_", "pos_"):
            cols = [i for i, n in enumerate(names) if n.startswith(pre)]
            if cols:
                cover = {k: round(100 * float(np.mean(np.any(Z[role == v][:, cols] != 0, axis=1))), 1) for k, v in prep.ROLE_CODE.items()}
                print(f"   {pre}* {len(cols)} inputs, % of days with any value: {cover}")
