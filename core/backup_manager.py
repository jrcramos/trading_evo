"""
OmniKNN Trading Hub — Automated Backup & Snapshot Engine
Provides zero-dependency, transactional snapshot creation and restoration for:
  - SQLite trade journal, trade audit logs, and performance reconciliation data
  - Platform configurations, assets registry, and risk parameters
  - Native MATLAB model artifacts (*.mat), selective search matrices, and signal JSONs
"""

import hashlib
import json
import logging
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("OmniKNN-BackupManager")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKUPS_DIR = PROJECT_ROOT / "backups"
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)


class SecurityError(Exception):
    """Raised when an archive contains potentially dangerous path traversal entries."""
    pass


def _is_inside(path: Path, root: Path) -> bool:
    """True when the (resolved) path is root itself or lies under it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _compute_sha256(file_path: Path) -> str:
    """Computes SHA256 hex digest for file integrity verification."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class BackupManager:
    """Institutional snapshot manager for model weights, databases, and configs."""

    def __init__(self, project_root: Optional[Path] = None, backups_dir: Optional[Path] = None):
        self.project_root = project_root or PROJECT_ROOT
        self.backups_dir = backups_dir or BACKUPS_DIR
        self.backups_dir.mkdir(parents=True, exist_ok=True)

    def _collect_files(self, backup_type: str = "essential", asset_id: Optional[str] = None) -> List[Path]:
        """
        Gathers list of existing relative paths based on the requested backup profile:
          - 'essential': Journal SQLite database, text logs, forward ledger, configs, and latest signal JSONs (< 5MB)
          - 'models': Native MATLAB .mat weights and search matrices (per-asset or all)
          - 'full': Everything included in 'essential' + all trained model .mat weights
        """
        files: List[Path] = []
        target_asset = asset_id.upper() if asset_id else None

        # 1. Essential configs and databases
        if backup_type in ("essential", "full"):
            # Journal files
            journal_paths = [
                self.project_root / "journal" / "trade_journal.db",
                self.project_root / "journal" / "trade_journal.json",
                self.project_root / "journal" / "trade_journal.txt",
                self.project_root / "trade_journal.txt",
                # The forward ledger is the pre-registered live test: every row is a reading that can never be re-created.
                self.project_root / "journal" / "forward_ledger.csv",
            ]
            for p in journal_paths:
                if p.exists() and p.is_file():
                    files.append(p)

            # The mixture-of-experts models (about 2 hours of training) and the evidence file that goes with them
            for p in (self.project_root / "models" / "moe" / "meta.json", self.project_root / "models" / "moe" / "nets.pt",
                      self.project_root / "matlab_engine" / "data" / "moe_report.json"):
                if p.exists() and p.is_file() and not target_asset:
                    files.append(p)

            # Evolved strategies (models/evo/*.json): active trading strategies and comparison evidence
            evo_dir = self.project_root / "models" / "evo"
            if evo_dir.exists():
                for p in evo_dir.glob("*.json"):
                    if target_asset:
                        if p.stem.upper() in (target_asset, f"{target_asset}USDT", "COMPARE", "INPUT_GROUPS"):
                            files.append(p)
                    else:
                        files.append(p)

            # Config directory
            config_paths = [
                self.project_root / "config" / "app_settings.json",
                self.project_root / "config" / "assets.json",
                self.project_root / "config" / "default_params.json",
                self.project_root / "config" / "price_corrections.csv",
                self.project_root / "config" / "price_alerts.json",
                self.project_root / "config" / "scheduler_state.json",
            ]
            for p in config_paths:
                if p.exists() and p.is_file():
                    files.append(p)

            # Signal states, tuned gates, honest validation & trade cards in matlab_engine/data
            matlab_data = self.project_root / "matlab_engine" / "data"
            if matlab_data.exists():
                patterns = [
                    "*_last_signal.json",
                    "*_last_card_text.txt",
                    "*_gates.json",
                    "*_honest_validation.json",
                    "app_settings.txt",
                    "last_signal.json",
                    "last_card_text.txt",
                ]
                for pat in patterns:
                    for p in matlab_data.glob(pat):
                        if target_asset:
                            if p.name.startswith(f"{target_asset}_") or p.name.startswith(f"{target_asset}USDT_"):
                                files.append(p)
                        else:
                            files.append(p)

        # 2. MATLAB Model binary weights (*.mat) & Global Neural Network checkpoints
        if backup_type in ("models", "full"):
            matlab_dir = self.project_root / "matlab_engine"
            matlab_data = matlab_dir / "data"

            # Global neural network & evolved strategy weights when backing up models
            if not target_asset:
                gnn_dir = self.project_root / "models" / "global_nn"
                if gnn_dir.exists():
                    for p in gnn_dir.glob("*"):
                        if p.is_file():
                            files.append(p)
            evo_dir = self.project_root / "models" / "evo"
            if evo_dir.exists():
                for p in evo_dir.glob("*.json"):
                    if not target_asset or p.stem.upper() in (target_asset, f"{target_asset}USDT", "COMPARE", "INPUT_GROUPS"):
                        files.append(p)

            # Root models
            if not target_asset:
                for root_mat in [matlab_dir / "knn_model.mat", matlab_dir / "heterogeneous_search_results.mat"]:
                    if root_mat.exists() and root_mat.is_file():
                        files.append(root_mat)

            # Asset-specific data models
            if matlab_data.exists():
                if target_asset:
                    asset_mat_patterns = [
                        f"{target_asset}_knn_model.mat",
                        f"{target_asset}USDT_knn_model.mat",
                        f"{target_asset}_heterogeneous_search_results.mat",
                        f"{target_asset}_last_signal.mat",
                    ]
                    for pat in asset_mat_patterns:
                        for p in matlab_data.glob(pat):
                            files.append(p)
                else:
                    for p in matlab_data.glob("*_knn_model.mat"):
                        files.append(p)
                    for p in matlab_data.glob("*_heterogeneous_search_results.mat"):
                        files.append(p)
                    for p in matlab_data.glob("*_last_signal.mat"):
                        files.append(p)

        # Deduplicate paths
        unique_files: List[Path] = []
        seen = set()
        for f in files:
            resolved = f.resolve()
            if resolved not in seen and f.is_file():
                seen.add(resolved)
                unique_files.append(f)

        return unique_files

    def create_backup(
        self,
        backup_type: str = "essential",
        asset_id: Optional[str] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """
        Creates a timestamped, transactional zip snapshot containing manifest and sha256 checksums.
        """
        valid_types = ("essential", "models", "full")
        if backup_type not in valid_types:
            raise ValueError(f"Invalid backup_type '{backup_type}'. Must be one of {valid_types}.")

        now_utc = datetime.now(timezone.utc)
        ts_str = now_utc.strftime("%Y%m%d_%H%M%S_%f")[:19]
        target_suffix = f"_{asset_id.upper()}" if asset_id else ""
        filename = f"omniknn_{backup_type}{target_suffix}_{ts_str}.zip"
        zip_path = self.backups_dir / filename
        temp_zip_path = self.backups_dir / f"{filename}.tmp"

        files_to_pack = self._collect_files(backup_type=backup_type, asset_id=asset_id)
        if not files_to_pack:
            logger.warning("No files matched the backup criteria.")

        manifest: Dict[str, Any] = {
            "version": "2.0.0",
            "created_at_utc": now_utc.isoformat(),
            "backup_type": backup_type,
            "target_asset": asset_id.upper() if asset_id else "ALL",
            "note": note,
            "files_count": len(files_to_pack),
            "files": [],
        }

        try:
            with zipfile.ZipFile(temp_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for file_path in files_to_pack:
                    try:
                        rel_path = file_path.resolve().relative_to(self.project_root.resolve()).as_posix()
                    except ValueError:
                        rel_path = file_path.name

                    # Compute sha256 and store in manifest
                    sha256 = _compute_sha256(file_path)
                    size_bytes = file_path.stat().st_size
                    manifest["files"].append({
                        "path": rel_path,
                        "size_bytes": size_bytes,
                        "sha256": sha256,
                    })

                    # Write to zip with normalized POSIX relative path
                    zf.write(file_path, arcname=rel_path)

                # Write manifest.json at root of zip
                manifest_json = json.dumps(manifest, indent=2)
                zf.writestr("manifest.json", manifest_json)

            # Atomic rename from .tmp to final .zip
            if zip_path.exists():
                zip_path.unlink()
            temp_zip_path.rename(zip_path)

            total_size_bytes = zip_path.stat().st_size
            total_size_mb = round(total_size_bytes / (1024 * 1024), 2)

            logger.info(f"Created {backup_type} snapshot '{filename}' ({total_size_mb} MB, {len(files_to_pack)} files).")
            return {
                "success": True,
                "filename": filename,
                "path": str(zip_path),
                "size_bytes": total_size_bytes,
                "size_mb": total_size_mb,
                "backup_type": backup_type,
                "target_asset": asset_id.upper() if asset_id else "ALL",
                "created_at": now_utc.isoformat(),
                "files_count": len(files_to_pack),
                "note": note,
            }
        except Exception as e:
            if temp_zip_path.exists():
                try:
                    temp_zip_path.unlink()
                except Exception as e:
                    logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
            logger.error(f"Failed to create backup: {e}")
            raise RuntimeError(f"Backup creation failed: {e}") from e

    def list_backups(self) -> List[Dict[str, Any]]:
        """Scans backups directory and returns chronological list of snapshot archives."""
        results: List[Dict[str, Any]] = []
        if not self.backups_dir.exists():
            return results

        for zip_file in sorted(self.backups_dir.glob("*.zip"), key=lambda f: f.stat().st_mtime, reverse=True):
            stat = zip_file.stat()
            meta: Dict[str, Any] = {
                "filename": zip_file.name,
                "path": str(zip_file),
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "backup_type": "unknown",
                "target_asset": "ALL",
                "files_count": 0,
                "note": "",
                "valid": True,
            }

            # Attempt to read manifest without unpacking archive
            try:
                with zipfile.ZipFile(zip_file, "r") as zf:
                    if "manifest.json" in zf.namelist():
                        data = json.loads(zf.read("manifest.json").decode("utf-8"))
                        meta["backup_type"] = data.get("backup_type", "unknown")
                        meta["target_asset"] = data.get("target_asset", "ALL")
                        meta["files_count"] = data.get("files_count", len(data.get("files", [])))
                        meta["note"] = data.get("note", "")
                        meta["created_at"] = data.get("created_at_utc", meta["modified_at"])
                    else:
                        meta["files_count"] = len(zf.namelist())
            except Exception as e:
                meta["valid"] = False
                meta["error"] = str(e)

            results.append(meta)

        return results

    def restore_backup(
        self,
        backup_filename_or_path: str,
        safety_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Restores files from a backup archive with strict path traversal protection
        and automatic pre-restore safety snapshot.
        """
        zip_path = Path(backup_filename_or_path)
        if not zip_path.is_absolute():
            # Check within backups_dir
            zip_path = self.backups_dir / backup_filename_or_path

        if not zip_path.exists():
            raise FileNotFoundError(f"Backup archive not found at: {zip_path}")

        # 1. Create pre-restore safety snapshot if requested
        safety_info = None
        if safety_snapshot:
            try:
                safety_info = self.create_backup(
                    backup_type="essential",
                    note=f"Automatic pre-restore safety snapshot before restoring {zip_path.name}",
                )
            except Exception as e:
                logger.warning(f"Could not create pre-restore safety snapshot: {e}")

        # 2. Integrity and extraction check
        with zipfile.ZipFile(zip_path, "r") as zf:
            corrupt = zf.testzip()
            if corrupt is not None:
                raise RuntimeError(f"Backup archive is corrupted. First bad file: {corrupt}")

            namelist = zf.namelist()
            manifest_data = {}
            if "manifest.json" in namelist:
                manifest_data = json.loads(zf.read("manifest.json").decode("utf-8"))

            # 3. Strict Zip Slip Path Traversal Check
            resolved_root = self.project_root.resolve()
            for member in namelist:
                if member == "manifest.json":
                    continue
                # Ensure the extracted path will reside strictly inside project_root. A real containment test: the old
                # text-prefix test let '../<project>_x/file' through (".../knn_trading_bots_x" starts with
                # ".../knn_trading_bots") and wrote outside the project.
                target = (self.project_root / member).resolve()
                if not _is_inside(target, resolved_root):
                    raise SecurityError(f"Potential Path Traversal in zip entry: '{member}'")

            # 4. Extract archive members to their respective paths
            restored_files: List[str] = []
            for member in namelist:
                if member == "manifest.json":
                    continue
                target_dest = self.project_root / member
                target_dest.parent.mkdir(parents=True, exist_ok=True)

                with zf.open(member) as source, open(target_dest, "wb") as target:
                    shutil.copyfileobj(source, target)
                restored_files.append(member)

        logger.info(f"Successfully restored {len(restored_files)} files from {zip_path.name}.")
        return {
            "success": True,
            "archive": zip_path.name,
            "restored_count": len(restored_files),
            "restored_files": restored_files,
            "safety_snapshot": safety_info.get("filename") if safety_info else None,
            "manifest": manifest_data,
        }

    def delete_backup(self, backup_filename: str) -> Dict[str, Any]:
        """Safely removes a backup zip file from the backups directory."""
        clean_name = Path(backup_filename).name
        target = self.backups_dir / clean_name

        if not target.exists():
            raise FileNotFoundError(f"Backup archive '{clean_name}' does not exist.")

        # Ensure target is strictly inside backups_dir
        if not _is_inside(target.resolve(), self.backups_dir.resolve()):
            raise SecurityError(f"Attempted directory traversal in delete request: {backup_filename}")

        target.unlink()
        logger.info(f"Deleted backup archive: {clean_name}")
        return {"success": True, "deleted": clean_name}

    def get_backup_path(self, backup_filename: str) -> Path:
        """Returns verified safe absolute path for downloading a backup archive."""
        clean_name = Path(backup_filename).name
        target = (self.backups_dir / clean_name).resolve()

        if not _is_inside(target, self.backups_dir.resolve()):
            raise SecurityError(f"Invalid backup file path: {backup_filename}")

        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Backup archive '{clean_name}' does not exist.")

        return target

    @staticmethod
    def is_auto_backup(meta: Dict[str, Any]) -> bool:
        """True when a backup snapshot was created automatically by the scheduler or post-job hook."""
        note = str(meta.get("note") or "").strip()
        return note.startswith("[Auto]")

    def prune_auto_backups(self, keep_count: int = 14) -> List[str]:
        """
        Retains the newest `keep_count` automated snapshots (note starting with '[Auto]')
        and removes older automated snapshots. Manual snapshots and pre-restore safety
        snapshots are never pruned.
        """
        keep = max(1, int(keep_count))
        all_backups = self.list_backups()  # already sorted newest-first
        auto_backups = [b for b in all_backups if self.is_auto_backup(b)]
        pruned: List[str] = []
        for stale in auto_backups[keep:]:
            fname = stale.get("filename")
            if not fname:
                continue
            try:
                self.delete_backup(fname)
                pruned.append(fname)
            except Exception as e:
                logger.warning(f"Could not prune old auto-backup '{fname}': {e}")
        if pruned:
            logger.info(f"Pruned {len(pruned)} old automated backup(s), keeping latest {keep}.")
        return pruned

    def run_auto_backup(
        self,
        backup_type: str = "essential",
        reason: str = "Daily scheduled snapshot",
        keep_count: int = 14,
        asset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Creates an automated snapshot tagged with '[Auto]' and enforces retention pruning.
        """
        clean_type = backup_type if backup_type in ("essential", "models", "full") else "essential"
        note = reason if reason.startswith("[Auto]") else f"[Auto] {reason}"
        res = self.create_backup(backup_type=clean_type, asset_id=asset_id, note=note)
        pruned = self.prune_auto_backups(keep_count=keep_count)
        res["pruned"] = pruned
        res["pruned_count"] = len(pruned)
        return res


# Singleton instance
backup_manager = BackupManager()
