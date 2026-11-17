"""
Unit Tests for OmniKNN Backup & Snapshot Manager
Verifies snapshot creation, listing, integrity verification, path traversal protection,
and REST API endpoints.
"""

import json
import sys
import zipfile
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pytest
from fastapi.testclient import TestClient

from api.app import app
from api.context import pipeline
from core.backup_manager import BackupManager, SecurityError, backup_manager


@pytest.fixture
def temp_env(tmp_path):
    """Creates a temporary project root and backup directory for isolated testing."""
    root = tmp_path / "project_root"
    root.mkdir()
    backups = tmp_path / "backups"
    backups.mkdir()

    # Create dummy journal
    journal_dir = root / "journal"
    journal_dir.mkdir()
    (journal_dir / "trade_journal.db").write_text("dummy-sqlite-data", encoding="utf-8")
    (journal_dir / "trade_journal.json").write_text("[]", encoding="utf-8")

    # Create dummy config
    config_dir = root / "config"
    config_dir.mkdir()
    (config_dir / "app_settings.json").write_text('{"capital": 1000}', encoding="utf-8")
    (config_dir / "assets.json").write_text('[{"id": "BTC"}]', encoding="utf-8")

    # Create dummy matlab engine data
    matlab_data = root / "matlab_engine" / "data"
    matlab_data.mkdir(parents=True)
    (matlab_data / "BTC_last_signal.json").write_text('{"direction": "LONG"}', encoding="utf-8")
    (matlab_data / "BTC_knn_model.mat").write_bytes(b"dummy-mat-binary-weights")

    mgr = BackupManager(project_root=root, backups_dir=backups)
    return mgr, root, backups


def test_create_essential_backup(temp_env):
    mgr, root, backups = temp_env
    res = mgr.create_backup(backup_type="essential", note="Test unit snapshot")

    assert res["success"] is True
    assert res["backup_type"] == "essential"
    assert res["files_count"] >= 4
    assert res["size_bytes"] > 0

    zip_file = backups / res["filename"]
    assert zip_file.exists()

    with zipfile.ZipFile(zip_file, "r") as zf:
        namelist = zf.namelist()
        assert "manifest.json" in namelist
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["backup_type"] == "essential"
        assert manifest["note"] == "Test unit snapshot"
        assert len(manifest["files"]) >= 4

        # Verify sha256 checksums are present
        for f in manifest["files"]:
            assert "sha256" in f
            assert len(f["sha256"]) == 64


def test_essential_backup_keeps_the_forward_ledger(temp_env):
    """The forward ledger is the pre-registered live test: its rows cannot be re-created, so it must be in every snapshot."""
    mgr, root, backups = temp_env
    (root / "journal" / "forward_ledger.csv").write_text("as_of,asset_id\n2026-10-01,BTC\n", encoding="utf-8")

    for kind in ("essential", "full"):
        res = mgr.create_backup(backup_type=kind)
        with zipfile.ZipFile(backups / res["filename"], "r") as zf:
            assert any(n.replace("\\", "/").endswith("journal/forward_ledger.csv") for n in zf.namelist()), kind

    # and a restore brings it back
    (root / "journal" / "forward_ledger.csv").unlink()
    latest = mgr.list_backups()[0]["filename"]
    mgr.restore_backup(latest, safety_snapshot=False)
    assert "2026-10-01,BTC" in (root / "journal" / "forward_ledger.csv").read_text(encoding="utf-8")


def test_create_models_backup(temp_env):
    mgr, root, backups = temp_env
    res = mgr.create_backup(backup_type="models", asset_id="BTC")

    assert res["success"] is True
    assert res["backup_type"] == "models"
    assert res["target_asset"] == "BTC"

    zip_file = backups / res["filename"]
    with zipfile.ZipFile(zip_file, "r") as zf:
        namelist = zf.namelist()
        assert any("BTC_knn_model.mat" in name for name in namelist)


def test_list_backups(temp_env):
    mgr, root, backups = temp_env
    assert len(mgr.list_backups()) == 0

    mgr.create_backup(backup_type="essential", note="Backup 1")
    mgr.create_backup(backup_type="essential", note="Backup 2")

    listed = mgr.list_backups()
    assert len(listed) == 2
    assert listed[0]["note"] == "Backup 2"
    assert listed[1]["note"] == "Backup 1"


def test_restore_backup_with_safety_snapshot(temp_env):
    mgr, root, backups = temp_env
    res_b = mgr.create_backup(backup_type="essential", note="Pre-change state")

    # Mutate the file
    journal_db = root / "journal" / "trade_journal.db"
    journal_db.write_text("modified-data", encoding="utf-8")
    assert journal_db.read_text(encoding="utf-8") == "modified-data"

    # Restore
    res_r = mgr.restore_backup(res_b["filename"], safety_snapshot=True)
    assert res_r["success"] is True
    assert res_r["safety_snapshot"] is not None
    assert journal_db.read_text(encoding="utf-8") == "dummy-sqlite-data"


def test_prevent_zip_slip_traversal(temp_env):
    mgr, root, backups = temp_env
    malicious_zip = backups / "malicious.zip"

    # Create zip with ../ path traversal
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("../outside.txt", "pwned")

    with pytest.raises(SecurityError):
        mgr.restore_backup(malicious_zip.name, safety_snapshot=False)


def test_delete_backup(temp_env):
    mgr, root, backups = temp_env
    res = mgr.create_backup(backup_type="essential")
    filename = res["filename"]
    assert (backups / filename).exists()

    mgr.delete_backup(filename)
    assert not (backups / filename).exists()


def test_api_backup_endpoints(temp_env, monkeypatch):
    # Hermetic: the endpoints work on a throw-away project. They used to snapshot and then RESTORE the real project
    # (byte-identical, but it rewrote the live journal and settings and raced with a running app).
    import api.routers.backups as backups_router

    mgr, _root, _backups = temp_env
    monkeypatch.setattr(backups_router, "backup_manager", mgr)
    client = TestClient(app)
    headers = {"X-API-Key": pipeline.get_api_key()}

    # 1. List backups
    resp = client.get("/api/backups")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)

    # 2. Create backup via API
    resp_create = client.post(
        "/api/backups/create",
        json={"backup_type": "essential", "note": "API test snapshot"},
        headers=headers,
    )
    assert resp_create.status_code == 201
    created_data = resp_create.json()
    assert created_data["success"] is True
    filename = created_data["filename"]

    # 3. Download backup
    resp_dl = client.get(f"/api/backups/download/{filename}")
    assert resp_dl.status_code == 200
    assert resp_dl.headers["content-type"] == "application/zip"

    # 4. Restore backup
    resp_restore = client.post(
        "/api/backups/restore",
        json={"filename": filename, "safety_snapshot": False},
        headers=headers,
    )
    assert resp_restore.status_code == 200
    assert resp_restore.json()["success"] is True

    # 5. Delete backup
    resp_del = client.delete(f"/api/backups/{filename}", headers=headers)
    assert resp_del.status_code == 200
    assert resp_del.json()["success"] is True


def test_api_backup_errors_and_upload_never_destroy_an_existing_backup(temp_env, monkeypatch):
    """SecurityError was caught in the router but never imported, so a corrupted restore answered a bare 500; and an
    upload named like an existing backup overwrote it, then deleted it when the upload proved corrupted."""
    import io
    import api.routers.backups as backups_router

    mgr, _root, backups = temp_env
    monkeypatch.setattr(backups_router, "backup_manager", mgr)
    client = TestClient(app)
    headers = {"X-API-Key": pipeline.get_api_key()}

    good = client.post("/api/backups/create", json={"backup_type": "essential"}, headers=headers).json()["filename"]
    good_bytes = (backups / good).read_bytes()

    # A corrupted upload with the SAME name: rejected with 400, and the existing backup is untouched
    resp = client.post("/api/backups/upload", files={"file": (good, io.BytesIO(b"not a zip"), "application/zip")}, headers=headers)
    assert resp.status_code == 400
    assert (backups / good).read_bytes() == good_bytes
    assert not list(backups.glob(".upload-*"))

    # A valid upload with the same name is kept beside it, not over it
    resp = client.post("/api/backups/upload", files={"file": (good, io.BytesIO(good_bytes), "application/zip")}, headers=headers)
    assert resp.status_code == 200 and resp.json()["filename"] != good
    assert (backups / good).read_bytes() == good_bytes

    # A path-traversal archive is refused with 403 and its message (it used to be a NameError -> bare 500)
    evil = backups / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../../outside.txt", "x")
    resp = client.post("/api/backups/restore", json={"filename": "evil.zip", "safety_snapshot": False}, headers=headers)
    assert resp.status_code in (400, 403) and "Traversal" in resp.json()["detail"]


def test_restore_refuses_a_sibling_folder_that_shares_the_project_prefix(temp_env):
    """'../project_root_x/file' resolves outside the project but starts with the project path as text; the old
    prefix test let it through."""
    mgr, root, backups = temp_env
    sneaky = backups / "sneaky.zip"
    with zipfile.ZipFile(sneaky, "w") as zf:
        zf.writestr(f"../{root.name}_x/planted.txt", "x")
    with pytest.raises(SecurityError):
        mgr.restore_backup("sneaky.zip", safety_snapshot=False)
    assert not (root.parent / f"{root.name}_x" / "planted.txt").exists()


def test_auto_backup_includes_evo_strategies_and_prunes_only_auto_snapshots(temp_env):
    """Automated backups include models/evo/*.json and prune older [Auto] snapshots while preserving manual ones."""
    mgr, root, backups = temp_env
    evo_dir = root / "models" / "evo"
    evo_dir.mkdir(parents=True)
    (evo_dir / "BTC.json").write_text('{"asset": "BTC", "max_leverage": 4}', encoding="utf-8")
    (evo_dir / "compare.json").write_text('{"built_at": "2026-11-17"}', encoding="utf-8")

    # Create 1 manual snapshot that must NEVER be pruned
    manual = mgr.create_backup(backup_type="essential", note="Manual baseline before test")
    # Create 4 automated snapshots with keep_count=2
    auto_1 = mgr.run_auto_backup(backup_type="essential", reason="Day 1", keep_count=2)
    auto_2 = mgr.run_auto_backup(backup_type="essential", reason="Day 2", keep_count=2)
    auto_3 = mgr.run_auto_backup(backup_type="essential", reason="Day 3", keep_count=2)
    auto_4 = mgr.run_auto_backup(backup_type="essential", reason="Day 4", keep_count=2)

    remaining = mgr.list_backups()
    remaining_names = {b["filename"] for b in remaining}
    assert manual["filename"] in remaining_names
    assert auto_4["filename"] in remaining_names
    assert auto_3["filename"] in remaining_names
    assert auto_1["filename"] not in remaining_names
    assert auto_2["filename"] not in remaining_names

    with zipfile.ZipFile(backups / auto_4["filename"], "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        assert "models/evo/BTC.json" in names
        assert "models/evo/compare.json" in names


def test_api_backup_policy_and_auto_run(temp_env, monkeypatch):
    import api.routers.backups as backups_router

    mgr, _root, _backups = temp_env
    monkeypatch.setattr(backups_router, "backup_manager", mgr)
    client = TestClient(app)
    headers = {"X-API-Key": pipeline.get_api_key()}

    pol = client.get("/api/backups/policy")
    assert pol.status_code == 200
    assert "auto_backup_enabled" in pol.json()
    assert "auto_backup_keep_count" in pol.json()

    run_resp = client.post("/api/backups/auto-run", headers=headers)
    assert run_resp.status_code == 200
    data = run_resp.json()
    assert data["success"] is True
    assert data["note"].startswith("[Auto]")
