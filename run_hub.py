"""
OmniKNN Trading Hub — Master CLI & Server Orchestrator
Provides single-command launching for:
  - Web UI Trading Terminal (FastAPI + Modern Web Dashboard)
  - CLI Scenario 1: Daily Multi-Asset Ingestion + 21-Day Forecasts + Signals
  - CLI Scenario 2: Causal Walk-Forward Backtesting
  - CLI Scenario 3: Full 63-Model Ensemble Rebuild from Scratch

Usage:
  python run_hub.py               # Launches Web Trading Hub UI (default)
  python run_hub.py --server      # Launches Web Trading Hub UI
  python run_hub.py --scenario 1  # Daily update & forecast for all assets
  python run_hub.py --scenario 2  # Walk-forward backtest across assets
  python run_hub.py --scenario 3  # Full rebuild & retraining
  python run_hub.py --asset BTC   # Target single asset (e.g. BTC, MSTR, SP500, GOLD, JPY_USD)
"""

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("OmniKNN-Launcher")

# Windows CPython asyncio fix: silence harmless WinError 10054 when browser tabs close or refresh
if sys.platform.startswith("win"):
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport
        _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

        def _safe_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except (ConnectionResetError, BrokenPipeError, OSError):
                if hasattr(self, "_sock") and self._sock is not None:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None
                if hasattr(self, "_server") and self._server is not None:
                    try:
                        self._server._detach()
                    except Exception:
                        pass
                    self._server = None
                self._called_connection_lost = True

        _ProactorBasePipeTransport._call_connection_lost = _safe_call_connection_lost
    except Exception:
        pass


def run_scenario_1(target_asset: str = "ALL", dispatch_discord: bool = False):
    """Daily Price & Volume Update + 21-Day Analog Forecasting"""
    from core.pipeline import OmniKNNPipeline
    from core.data_engine import load_assets_registry
    pipeline = OmniKNNPipeline()
    print("========================================================================")
    print(f"  EXECUTING SCENARIO 1: Daily Multi-Asset Update & 21-Day Forecasting ({target_asset})")
    print("========================================================================")

    if target_asset.upper() == "ALL":
        targets = [a["id"] for a in load_assets_registry() if a.get("enabled", True)]
    elif "," in target_asset:
        targets = [t.strip().upper() for t in target_asset.split(",") if t.strip()]
    else:
        targets = [target_asset.strip().upper()]

    for tid in targets:
        try:
            sig = pipeline.run_pipeline(tid, force_refresh=True, dispatch_discord=dispatch_discord)
            print(f"\n{sig.get('card_text', f'Generated signal for {tid}')}")
        except Exception as e:
            print(f"\nError running Scenario 1 for {tid}: {e}")


def run_scenario_2(target_asset: str = "BTC", test_fraction: float = 0.20):
    """Full Ensemble Refinement & Causal Out-of-Sample Backtesting"""
    from core.pipeline import OmniKNNPipeline
    from core.data_engine import load_assets_registry
    pipeline = OmniKNNPipeline()
    print("========================================================================")
    print(f"  EXECUTING SCENARIO 2: Causal Walk-Forward Backtesting ({target_asset})")
    print("========================================================================")

    if target_asset.upper() == "ALL":
        targets = [a["id"] for a in load_assets_registry() if a.get("enabled", True)]
    elif "," in target_asset:
        targets = [t.strip().upper() for t in target_asset.split(",") if t.strip()]
    else:
        targets = [target_asset.strip().upper()]

    for tid in targets:
        print(f"\n>>> Running Scenario 2 (Refinement & Walk-Forward Backtest) for {tid}...")
        try:
            bt = pipeline.run_backtest(tid, test_fraction=test_fraction)
            print(f"  Results for {bt.get('asset_name', tid)} ({bt.get('asset_id', tid)}):")
            print(f"    Active Directional Win Rate: {bt.get('win_rate_pct')}%")
            print(f"    Profit Factor:               {bt.get('profit_factor')}")
            print(f"    Net Simulated Return:        {bt.get('net_return_pct', 0):+,.2f}%")
            print(f"    Max Drawdown:                {bt.get('max_drawdown_pct', 0):.2f}%")
            print(f"    Active Trade Coverage:       {bt.get('coverage_pct')}% ({bt.get('active_trades')} trades, {bt.get('abstain_trades')} filtered abstentions)")
        except Exception as e:
            print(f"  Error running {tid}: {e}")


def run_scenario_3(target_asset: str = "ALL"):
    """Full Rebuild from Scratch & Parameter Re-Optimization"""
    from core.pipeline import OmniKNNPipeline
    from core.data_engine import load_assets_registry
    pipeline = OmniKNNPipeline()
    print("========================================================================")
    print(f"  EXECUTING SCENARIO 3: Full 63-Model Ensemble Rebuild from Scratch ({target_asset})")
    print("========================================================================")

    assets = load_assets_registry()
    if target_asset.upper() == "ALL":
        targets = [a["id"] for a in assets if a.get("enabled", True)]
    elif "," in target_asset:
        targets = [t.strip().upper() for t in target_asset.split(",") if t.strip()]
    else:
        targets = [target_asset.strip().upper()]

    for tid in targets:
        print(f"\n>>> Rebuilding 63-model ensemble and selective thresholds for {tid}...")
        try:
            res = pipeline.optimize_asset(tid)
            acc = res.get("historical_accuracy", {})
            print(f"  Completed! Out-of-Sample Accuracy: {acc.get('directional_accuracy_pct')}% | PF: {acc.get('profit_factor')} | Trades: {acc.get('active_trades')}")
        except Exception as e:
            print(f"  Error optimizing {tid}: {e}")


def launch_web_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True, reload: bool = False):
    """Launches the FastAPI Web Server and opens the browser."""
    import uvicorn
    url = f"http://{host}:{port}"
    print("========================================================================")
    print("  LAUNCHING OMNIKNN™ TRADING PREDICTION HUB WEB TERMINAL")
    print(f"  Server URL: {url}")
    print("  Press CTRL+C to terminate.")
    print("========================================================================")

    if open_browser:
        import threading
        def _open():
            import time
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()

    if reload:
        # Strictly restrict reload to code directories so background jobs and data writes don't trigger reloads
        uvicorn.run(
            "api.app:app",
            host=host,
            port=port,
            log_level="info",
            reload=True,
            reload_dirs=["api"],
            reload_excludes=["data/*", "config/*", "matlab_engine/*", "*.mat", "*.csv", "*.png", "*.json", "*.log"],
        )
    else:
        uvicorn.run("api.app:app", host=host, port=port, log_level="info", reload=False)


def main():
    parser = argparse.ArgumentParser(description="OmniKNN Trading Prediction Hub")
    parser.add_argument("--server", action="store_true", help="Launch FastAPI Web Hub UI (default)")
    parser.add_argument("--scenario", type=int, choices=[1, 2, 3], help="Execute CLI Scenario 1, 2, or 3")
    parser.add_argument("--optimize", type=str, metavar="ASSET", help="Run Scenario 3 Native Feature Tuning for specific asset")
    parser.add_argument("--asset", type=str, default="ALL", help="Asset ticker (BTC, ETH, NVDA, MSTR, SP500, GOLD, JPY_USD, or ALL)")
    parser.add_argument("--discord", action="store_true", help="Broadcast output Trade Cards to Discord webhook")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically launch web browser")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development (restricted to api/ directory)")

    args = parser.parse_args()

    if args.optimize:
        run_scenario_3(target_asset=args.optimize)
    elif args.scenario == 1:
        run_scenario_1(target_asset=args.asset, dispatch_discord=args.discord)
    elif args.scenario == 2:
        run_scenario_2(target_asset=args.asset if args.asset != "ALL" else "BTC")
    elif args.scenario == 3:
        run_scenario_3(target_asset=args.asset)
    else:
        # Default action: launch web trading hub server
        launch_web_server(port=args.port, open_browser=not args.no_browser, reload=args.reload)


if __name__ == "__main__":
    main()
