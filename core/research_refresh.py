"""
Refresh every Python-side research artefact after MATLAB backtests / rebuilds have been re-run.

    python -m core.research_refresh              # all assets
    python -m core.research_refresh NVDA         # one asset (meta-model is always refit on all)

Steps (no MATLAB, no parpool; TimesFM uses the GPU and only forecasts dates it has not seen):
  1. <ASSET>_honest_validation.json   walk-forward accuracy, baselines, per-direction win probabilities
  2. <ASSET>_timesfm_oos.csv          TimesFM forecasts on the KNN export's dates (incremental)
  3. <ASSET>_policy.json + playbook   per-asset policy lab (which directions to trade), all assets
  4. meta_model.json + report         pooled meta-model walk-forward and live fit
  5. regime_model.json + report       market-context regime model (needs network for the context panel; falls
                                      back to the cached panel)
  6. <ASSET>_gate_params.json         per-asset tuned gates (core/gate_tuner.py), used by trade_signal.m on every card
"""

from __future__ import annotations

import logging
import sys
from typing import List

from core.timesfm_backtest import ASSETS


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("OmniKNN-Refresh")
    assets = [a.upper() for a in argv] or ASSETS

    from scripts.research.refresh_honest_wf_and_backtests import refresh_single_asset_wf_and_backtest

    for aid in assets:
        res = refresh_single_asset_wf_and_backtest(aid)
        if not res:
            log.warning(f"{aid}: no KNN export yet (run its MATLAB backtest first)")
            continue
        val = res.get("validation", {})
        s = val.get("sizing_inputs", {})
        wf = val.get("walk_forward", {})
        acc = (wf.get("accuracy") or {}).get("accuracy_pct")
        log.info(f"{aid}: walk-forward {acc}% vs direction-blind {wf.get('baseline_same_mix_pct')}% | "
                 f"p_win long {s.get('p_win_long')} short {s.get('p_win_short')} | edge proven: {s.get('edge_proven')} | "
                 f"BT Sharpe: {res.get('bt_sharpe')} | BT CAGR: {res.get('bt_cagr_pct')}%")

    from core import timesfm_backtest

    timesfm_backtest.main(assets)

    from core import asset_lab

    # All assets every time: cheap, and it rewrites the playbook's auto-generated section as a whole.
    asset_lab.run_all()

    from core import gate_tuner

    # Per-asset tuned gates for the refreshed assets (about 10 s each).
    gate_tuner.run_all(assets)

    from core import meta_model

    try:
        meta_model.main([])
    except SystemExit as e:  # too little data is a normal outcome, not a failed refresh
        log.warning(f"Meta-model not refit: {e}")

    from core import regime_model

    try:
        regime_model.main([])
    except SystemExit as e:
        log.warning(f"Regime model not refit: {e}")
    except Exception as e:  # a network or data hiccup here must not undo the validation work above
        log.warning(f"Regime model refresh failed, previous files kept: {e}")

    from core import forward_ledger

    try:
        n = forward_ledger.resolve()
        log.info(f"Forward ledger: {n} rows resolved; {forward_ledger.report().get('status')}")
    except Exception as e:
        log.warning(f"Forward ledger resolve failed: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
