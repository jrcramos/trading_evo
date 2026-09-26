"""
OmniKNN API - Automated Backups & System Snapshots Router
Provides institutional snapshot management, integrity verification, and instant restoration.
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from api.schemas import BackupCreateRequest, BackupRestoreRequest
from core.backup_manager import backup_manager

router = APIRouter(prefix="/api/backups", tags=["Backups & System Snapshots"])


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

    safe_name = Path(file.filename).name
    dest_path = backup_manager.backups_dir / safe_name

    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Validate zip integrity
        import zipfile
        with zipfile.ZipFile(dest_path, "r") as zf:
            if zf.testzip() is not None:
                dest_path.unlink()
                raise HTTPException(status_code=400, detail="Uploaded file is corrupted.")

        stat = dest_path.stat()
        return {
            "success": True,
            "filename": safe_name,
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "message": f"Successfully imported backup archive '{safe_name}'.",
        }
    except Exception as e:
        if dest_path.exists():
            try:
                dest_path.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Failed to upload backup archive: {e}")
