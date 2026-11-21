"""
Full Reset (Scenario 2) of the named assets, one after another, without the web hub and without Discord.

    python -m scripts.training.full_reset_assets KR200 META XMR ...

Same code path as the web's Full Reset job (core/pipeline.py run_pipeline(scenario=2)). Nothing is posted: the run is called with
dispatch_discord=False and the journal's closure hook only logs. Assets outside Settings 'Currently trading' get their card and model
but no journal trade (the normal rule). One MATLAB at a time. Log: scripts/training/full_reset_<date>.log (one line per step).
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(assets) -> int:
    log_path = ROOT / "scripts" / "training" / f"full_reset_{datetime.now(timezone.utc):%Y%m%d}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8")])
    from core.journal import TradeJournal
    from core import pipeline as pl

    def say(msg: str) -> None:
        line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}"
        print(line, flush=True)
        logging.getLogger("full_reset").info(msg)

    p = pl.get_pipeline()
    # nothing reaches Discord from this script: closures detected here are logged (they are in the journal either way)
    TradeJournal.register_closure_hook(lambda t: say(f"CLOSURE (not posted): {t.get('asset_id')} {t.get('direction')} "
                                                     f"{t.get('exit_reason')}") or True)
    p.notifier.channels = []
    p.notifier.webhook_url = p.notifier.active_signals_webhook_url = p.notifier.closed_signals_webhook_url = None
    # A brand-new asset (no KNN model yet) is not traded until the user ticks it in Settings, even while nothing is picked there
    # (None = every asset): its first card must not open a journal trade nobody placed. In memory only; nothing is saved.
    from core import app_settings
    if p.settings.get("traded_assets") is None:
        new = {a for a in assets if not (pl.MATLAB_DATA_DIR / f"{a}_knn_model.mat").exists()}
        p.settings["traded_assets"] = [a for a in app_settings.asset_ids() if a not in new]
        if new:
            say(f"new assets, card only (not journaled): {', '.join(sorted(new))}")
    failed = []
    for a in assets:
        t0 = time.time()
        say(f"{a}: Full Reset started")
        try:
            sig = p.run_pipeline(a, force_refresh=True, force_rebuild_model=True, dispatch_discord=False, scenario=2)
            say(f"{a}: done in {(time.time() - t0) / 60:.1f} min - {sig.get('direction')} / {sig.get('status_badge')} "
                f"(traded: {sig.get('traded')})")
        except Exception as e:
            failed.append(a)
            say(f"{a}: FAILED after {(time.time() - t0) / 60:.1f} min - {e}")
    say(f"all done; failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main([a.strip().upper() for a in sys.argv[1:]]))
