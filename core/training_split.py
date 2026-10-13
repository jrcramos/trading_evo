"""
Training method for Scenario 2 (2026-10-13, user decision).

"holdout_years" (default): the KNN ensemble is tuned ONCE on every year of the history from 1999 EXCEPT a few scattered held-out years
(test and validation years, never adjacent). rebuild_ensemble.m, train_knn.m and calibrate_asset_thresholds.m then use the whole history
instead of the latest 2,500 bars, score / select / calibrate only on bars whose 21-bar label lies entirely in training years, and never use a
held-out bar as a neighbour (matlab_engine/yearsplit_masks.m). Predictions are unchanged: the live engine still searches the latest 2,500
bars, strictly in the past.
"latest_window": the previous behaviour (tune on the latest 2,500 bars, 3,500 for BTC).

MATLAB reads the choice from matlab_engine/data/yearsplit.txt, written here before every MATLAB run; no file = latest_window.
Held-out years default to the random draw of the research study (numpy seed 20261013, scratch/ideas1000_2026-10-12/PROTOCOL.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
FILE = "yearsplit.txt"
DEFAULT_TEST_YEARS = [2006, 2009, 2021]
DEFAULT_VALIDATION_YEARS = [2011, 2015, 2019]
METHODS = ("holdout_years", "latest_window")


def _years(values: Optional[Iterable[Any]], default: List[int]) -> List[int]:
    out = []
    for v in values if values is not None else default:
        try:
            y = int(v)
        except (TypeError, ValueError):
            continue
        if 1999 <= y <= 2100 and y not in out:
            out.append(y)
    return sorted(out)


def split_from_settings(settings: Dict[str, Any]) -> Optional[Dict[str, List[int]]]:
    """The held-out years the settings ask for, or None for the latest-window method."""
    if str(settings.get("training_method", "holdout_years")) != "holdout_years":
        return None
    test = _years(settings.get("training_test_years"), DEFAULT_TEST_YEARS)
    val = [y for y in _years(settings.get("training_validation_years"), DEFAULT_VALIDATION_YEARS) if y not in test]
    if not test and not val:
        return None
    return {"test": test, "val": val}


def write_split(settings: Dict[str, Any], data_dir: Optional[Path] = None) -> Optional[Path]:
    """Write (or remove) matlab_engine/data/yearsplit.txt for the next MATLAB run. Returns the path when the hold-out method is on."""
    path = Path(data_dir or DATA_DIR) / FILE
    split = split_from_settings(settings)
    if split is None:
        if path.exists():
            path.unlink()
        return None
    text = f"test={','.join(map(str, split['test']))}\nval={','.join(map(str, split['val']))}\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path


def heldout_years(data_dir: Optional[Path] = None) -> List[int]:
    """Test + validation years of the current split (empty when the latest-window method is in use)."""
    path = Path(data_dir or DATA_DIR) / FILE
    if not path.exists():
        return []
    years: List[int] = []
    for line in path.read_text(encoding="utf-8").split():
        if "=" in line:
            years += _years(line.split("=", 1)[1].split(","), [])
    return sorted(set(years))
