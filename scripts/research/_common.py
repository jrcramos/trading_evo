"""Shared paths for the research scripts (they were used for the 2026-09-30 accuracy study)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent / "_work"      # git-ignored scratch output
FEAT_DIR = WORK / "feat"                              # per-asset feature matrices exported by export_features.m
WORK.mkdir(parents=True, exist_ok=True)
