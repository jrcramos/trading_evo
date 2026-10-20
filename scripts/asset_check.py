"""
Where is an asset registered, and what is missing or left over?  (companion of ASSET_PLAYBOOK.md)

    python scripts/asset_check.py WTOIL             # an asset that should be fully added
    python scripts/asset_check.py MSTR --removed    # an asset that should be gone

Reads files only (no imports of the app, no network, no MATLAB). Every place the app lists assets by hand is checked
by name; anything else that still mentions the ID is listed at the end. Exit code 1 when a REQUIRED item is missing
(add mode) or anything still references the asset (--removed mode).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "matlab_engine" / "data"

# Files whose mentions are history or generated output, not registration (the checks below report what matters there).
SKIP_GREP = ("journal/", "backups/", "scripts/research/_work/", "data_cache/", "matlab_engine/data/", "models/", "config/jobs_state.json")
SKIP_EXT = (".csv", ".mat", ".png", ".db", ".zip", ".pt", ".npz", ".pyc")
# Deliberate mentions that must survive a removal (they describe the past, e.g. how to read old saved models).
KEEP = {"core/moe_train.py": "LEGACY_ASSETS", "README.md": "was removed from the app", "ASSET_OPTIMIZATION_PLAYBOOK.md": "was removed from the app",
        "ASSET_PLAYBOOK.md": None}


def _py_literal(path: str, name: str):
    """Value of a top-level literal assignment `name = ...` in a Python file (None if absent)."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name and node.value is not None:
                try:
                    return ast.literal_eval(node.value)
                except ValueError:
                    return None
    return None


def _registry() -> List[dict]:
    return json.loads((ROOT / "config" / "assets.json").read_text(encoding="utf-8"))["assets"]


def _html_select_values(select_id: str) -> List[str]:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<select id="%s"[^>]*>(.*?)</select>' % re.escape(select_id), html, re.S)
    return re.findall(r'<option value="([^"]+)"', m.group(1)) if m else []


def _js_array(name_hint: str) -> List[str]:
    js = (ROOT / "web" / "js" / "app.js").read_text(encoding="utf-8")
    m = re.search(name_hint + r"[^\[]*\[([^\]]*)\]", js)
    return re.findall(r"'([A-Z0-9_]+)'", m.group(1)) if m else []


def checks(aid: str) -> List[Tuple[str, str, Optional[bool], str]]:
    """(level, what, present?, how to fix). level: REQUIRED / RECOMMENDED / OPTIONAL / INFO."""
    reg = {a["id"]: a for a in _registry()}
    cat = (reg.get(aid) or {}).get("category", "")
    crypto = cat.lower() == "crypto"
    out: List[Tuple[str, str, Optional[bool], str]] = []
    add = out.append
    add(("REQUIRED", "config/assets.json registry entry", aid in reg, "web app: + Add Asset (POST /api/assets); removal: DELETE /api/assets/<ID>"))
    add(("REQUIRED", "price file matlab_engine/data/<ID>_1d.csv", (DATA / f"{aid}_1d.csv").exists(), "created by the first data refresh / run"))
    add(("REQUIRED", "KNN model matlab_engine/data/<ID>_knn_model.mat", (DATA / f"{aid}_knn_model.mat").exists(),
         "web app: run Scenario 2 (full reset) for the asset"))
    add(("REQUIRED", "core/timesfm_backtest.py ASSETS (TimesFM backtest, meta model, regime model, research refresh)",
         aid in (_py_literal("core/timesfm_backtest.py", "ASSETS") or []), "add / remove the ID in the list"))
    add(("REQUIRED", "core/gate_tuner.py ASSETS (Scenario 2 direction tuning, research refresh)",
         aid in (_py_literal("core/gate_tuner.py", "ASSETS") or []), "add / remove the ID in the list"))
    funding = _py_literal("core/trade_costs.py", "NON_CRYPTO_FUNDING_PCT") or {}
    add(("REQUIRED" if not crypto else "INFO", "core/trade_costs.py NON_CRYPTO_FUNDING_PCT (daily funding; crypto uses the settings rate)",
         (aid in funding) if not crypto else None, "add the asset's %/day long funding"))
    clusters = _py_literal("core/risk_limits.py", "CLUSTERS") or {}
    in_cluster = [k for k, v in clusters.items() if aid in v]
    add(("RECOMMENDED", "core/risk_limits.py CLUSTERS (correlated group" + (f": {in_cluster[0]})" if in_cluster else ")"), bool(in_cluster),
         "put it in the group it moves with (or a new group of its own)"))
    bench = [b.get("id") for b in (_py_literal("core/portfolio_analytics.py", "BENCHMARK_CONFIGS") or [])]
    add(("OPTIONAL", "core/portfolio_analytics.py BENCHMARK_CONFIGS (benchmark chip)", aid in bench, "add an entry with a colour and csv_name"))
    moe = _py_literal("core/moe_data.py", "ASSETS") or []
    add(("OPTIONAL", "core/moe_data.py ASSETS (mixture-of-experts range; changing it needs a MoE retrain)", aid in moe,
         "edit the list, then python -m core.moe_train (~85 min)"))
    meta = ROOT / "models" / "moe" / "meta.json"
    if meta.exists():
        trained = (json.loads(meta.read_text(encoding="utf-8")).get("meta") or {}).get("assets")
        same = trained is not None and list(trained) == list(moe)
        add(("REQUIRED", "models/moe trained on the current core/moe_data.py list" + ("" if trained is not None else " (old model: no list saved)"),
             same, "python -m core.moe_train (until then the app refuses the model and shows the KNN band)"))
    for sel in ("studio-asset-select", "sb-asset-select", "cfg-backup-asset", "perf-asset-filter"):
        add(("OPTIONAL", f'web/index.html static <select id="{sel}"> option', aid in _html_select_values(sel), "add / remove the <option> line"))
    add(("OPTIONAL", 'web/js/app.js tunedAssets ("Native Tuned" badge)', aid in _js_array("const tunedAssets"), "add / remove the ID"))
    add(("OPTIONAL", "web/js/app.js equityTickers (Equities preset; equities only)", aid in _js_array("const equityTickers"), "add / remove the ID"))
    add(("OPTIONAL", "web/js/app.js default benchmark chips", aid in _js_array(r"_activeBenchmarks = new Set\("), "add / remove the ID"))
    try:
        con = sqlite3.connect(f"file:{(ROOT / 'journal' / 'trade_journal.db').as_posix()}?mode=ro", uri=True)
        n = con.execute("select count(*) from signals where upper(asset_id)=?", (aid,)).fetchone()[0]
        con.close()
    except sqlite3.Error:
        n = None
    add(("INFO", f"journal rows (signals table): {n}", (n or 0) > 0 if n is not None else None, "removal: back up, then delete the rows"))
    ledger = ROOT / "journal" / "forward_ledger.csv"
    nl = sum(1 for line in ledger.read_text(encoding="utf-8").splitlines()[1:] if line.split(",")[1:2] == [aid]) if ledger.exists() else 0
    add(("INFO", f"forward-ledger rows: {nl}", nl > 0, "removal: back up, then delete the rows"))
    files = sorted(p.name for p in DATA.glob(f"{aid}_*")) + sorted("data_cache/" + p.name for p in (ROOT / "data_cache").glob(f"{aid}_*"))
    shown = ", ".join(files[:5]) + (", ..." if len(files) > 5 else "")
    add(("INFO", f"per-asset files: {len(files)}" + (f" ({shown})" if files else ""), bool(files), "removal: zip into backups/, then delete"))
    return out


def other_mentions(aid: str) -> List[str]:
    """Tracked text files (code, docs, scripts) that mention the ID as a word, apart from deliberate history notes."""
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()]
    pat = re.compile(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9])" % re.escape(aid))
    hits = []
    for f in files:
        if f.startswith(SKIP_GREP) or f.endswith(SKIP_EXT) or f == "scripts/asset_check.py":
            continue
        try:
            lines = (ROOT / f).read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        keep = KEEP.get(f, "")
        if keep is None:
            continue
        n = sum(len(pat.findall(line)) for line in lines if not (keep and keep in line))
        if n:
            hits.append(f"{f} ({n})")
    return hits


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset", help="asset ID as in config/assets.json, e.g. WTOIL")
    ap.add_argument("--removed", action="store_true", help="check that the asset is gone everywhere")
    a = ap.parse_args(argv)
    aid = a.asset.strip().upper()
    rows = checks(aid)
    mentions = other_mentions(aid)
    mark = {True: "yes", False: "no ", None: " - "}
    print(f"\n{aid}: {'removal' if a.removed else 'registration'} check\n")
    todo = 0
    for level, what, ok, fix in rows:
        print(f"  [{mark[ok]}] {level:<11} {what}")
        if a.removed:
            problem = bool(ok) and not what.startswith("models/moe")
            problem = problem or (what.startswith("models/moe") and ok is False)
        else:
            problem = ok is False and level in ("REQUIRED", "RECOMMENDED")
        if problem:
            todo += 1 if (a.removed or level == "REQUIRED") else 0
            print(f"        -> {fix}")
    print(f"\n  Other files that mention {aid}: {len(mentions) or 'none'}")
    for h in mentions[:60]:
        print("    " + h)
    if a.removed and mentions:
        todo += 1
    print(f"\n  {'OK' if not todo else f'TO DO: {todo} item(s)'}  (see ASSET_PLAYBOOK.md)\n")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
