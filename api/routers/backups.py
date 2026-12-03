"""
Evo Trading Hub API - Automated Backups & System Snapshots Router
Provides institutional snapshot management, integrity verification, and instant restoration.
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from api.context import pipeline
from api.schemas import BackupCreateRequest, BackupRestoreRequest
# SecurityError was caught below but never imported: any restore / delete / download error other than "not found"
# (a corrupted archive, a path-traversal entry) raised NameError and answered a bare 500 instead of its message.
from core.backup_manager import BACKUPS_DIR, SecurityError, backup_manager

router = APIRouter(prefix="/api/backups", tags=["Backups & System Snapshots"])


@router.get("/policy")
def get_backup_policy_endpoint() -> Dict[str, Any]:
    """Returns automated backup schedule, retention settings, and last auto-backup telemetry."""
    s = pipeline.settings if pipeline else {}
    sched = pipeline.scheduler.get_status() if (pipeline and getattr(pipeline, "scheduler", None)) else {}
    all_bk = backup_manager.list_backups()
    auto_bk = [b for b in all_bk if backup_manager.is_auto_backup(b)]
    return {
        "auto_backup_enabled": bool(s.get("auto_backup_enabled", True)),
        "auto_backup_type": str(s.get("auto_backup_type", "essential")),
        "auto_backup_keep_count": int(s.get("auto_backup_keep_count", 14)),
        "auto_backup_on_job_complete": bool(s.get("auto_backup_on_job_complete", True)),
        "last_backup_date": sched.get("last_backup_date") or (auto_bk[0].get("created_at", "")[:10] if auto_bk else None),
        "last_backup_filename": sched.get("last_backup_filename") or (auto_bk[0].get("filename") if auto_bk else None),
        "last_backup_status": sched.get("last_backup_status", "IDLE"),
        "total_backups": len(all_bk),
        "auto_backups_count": len(auto_bk),
    }


@router.post("/auto-run")
def run_auto_backup_endpoint() -> Dict[str, Any]:
    """Triggers an immediate automated backup with retention pruning and updates scheduler state."""
    s = pipeline.settings if pipeline else {}
    bk_type = str(s.get("auto_backup_type", "essential")).strip().lower()
    if bk_type not in ("essential", "models", "full"):
        bk_type = "essential"
    keep_count = max(1, int(s.get("auto_backup_keep_count", 14)))
    try:
        res = backup_manager.run_auto_backup(
            backup_type=bk_type,
            reason="Automated snapshot",
            keep_count=keep_count,
        )
        if pipeline and getattr(pipeline, "scheduler", None) and backup_manager.backups_dir == BACKUPS_DIR:
            date_str = str(res.get("created_at") or "")[:10]
            pipeline.scheduler._mark_backup(date_str, res["filename"], res["created_at"])
            pipeline.scheduler._last_backup_status = f"OK ({res['filename']}, {res['size_mb']} MB)"
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Automated backup failed: {e}")


@router.get("", response_model=List[Dict[str, Any]])
def list_backups_endpoint() -> List[Dict[str, Any]]:
    """Returns a list of all local system backup archives, sorted by date descending."""
    return backup_manager.list_backups()


@router.post("/create", status_code=status.HTTP_201_CREATED)
def create_backup_endpoint(req: BackupCreateRequest) -> Dict[str, Any]:
    """Creates a timestamped snapshot of models, databases, and configuration settings."""
    try:
        return backup_manager.create_backup(
            backup_type=req.backup_type,
            asset_id=req.asset_id,
            note=req.note or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create backup: {e}")


@router.post("/restore")
def restore_backup_endpoint(req: BackupRestoreRequest) -> Dict[str, Any]:
    """Restores system state from a designated backup archive with safety rollback check."""
    try:
        return backup_manager.restore_backup(
            backup_filename_or_path=req.filename,
            safety_snapshot=req.safety_snapshot,
        )
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except (SecurityError, PermissionError) as se:
        raise HTTPException(status_code=403, detail=str(se))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Restoration failed: {e}")


@router.delete("/{filename}")
def delete_backup_endpoint(filename: str) -> Dict[str, Any]:
    """Deletes a designated backup archive from disk."""
    try:
        return backup_manager.delete_backup(filename)
    except FileNotFoundError as fe:
        raise HTTPException(status_code=404, detail=str(fe))
    except SecurityError as se:
        raise HTTPException(status_code=403, detail=str(se))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete backup: {e}")


@router.get("/download/{filename}")
def download_backup_endpoint(filename: str):
    """Downloads the backup ZIP file archive."""
    try:
        target_path = backup_manager.get_backup_path(filename)
        return FileResponse(
            path=str(target_path),
            media_type="application/zip",
            filename=target_path.name,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Backup archive '{filename}' not found.")
    except SecurityError:
        raise HTTPException(status_code=403, detail="Invalid backup file request.")


@router.post("/upload")
async def upload_backup_endpoint(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Uploads an external backup ZIP archive and saves it to the backups repository."""
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip backup archives are supported.")

    import zipfile

    safe_name = Path(file.filename).name
    dest_path = backup_manager.backups_dir / safe_name
    if dest_path.exists():
        # Never overwrite a backup that is already there: keep both, the upload gets a numbered name
        stem, n = dest_path.stem, 2
        while (backup_manager.backups_dir / f"{stem}_{n}.zip").exists():
            n += 1
        safe_name = f"{stem}_{n}.zip"
        dest_path = backup_manager.backups_dir / safe_name
    # Write to a temporary name and move it in only once the archive checks out. The old code wrote straight over
    # dest_path and deleted it on any error, so a corrupted upload named like an existing backup destroyed that backup.
    tmp_path = backup_manager.backups_dir / f".upload-{safe_name}.part"

    try:
        with open(tmp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        try:
            with zipfile.ZipFile(tmp_path, "r") as zf:
                bad = zf.testzip()
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid ZIP archive.")
        if bad is not None:
            raise HTTPException(status_code=400, detail=f"Uploaded archive is corrupted (first bad file: {bad}).")
        tmp_path.replace(dest_path)

        stat = dest_path.stat()
        return {
            "success": True,
            "filename": safe_name,
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "message": f"Successfully imported backup archive '{safe_name}'.",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload backup archive: {e}")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
