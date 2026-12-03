"""
Tests for the Evo Trading Hub Real-Time WebSocket Streaming
Verifies:
  1. /ws/live-quotes connects, streams ticker snapshots with bid/ask/spread, and responds to ping/refresh.
  2. /ws/pipeline connects, streams active job snapshots, and responds to ping.
"""

from pathlib import Path
import sys
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi.testclient import TestClient
from api.app import app, pipeline
from api.websockets import websocket_manager


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_live_quotes_websocket_connection_and_snapshot(client):
    """Test connecting to /ws/live-quotes receives snapshot with bid, ask, and spread."""
    with client.websocket_connect("/ws/live-quotes") as ws:
        msg = ws.receive_json()
        assert msg["type"] in ("quotes_snapshot", "quotes")
        assert "board" in msg
        board = msg["board"]
        assert isinstance(board, list)
        if board:
            first = board[0]
            assert "id" in first
            assert "price" in first
            assert "bid" in first
            assert "ask" in first
            assert "spread" in first
            assert "spread_pct" in first
            assert first["bid"] <= first["ask"]


def test_live_quotes_websocket_ping_pong(client):
    """Test ping/pong interaction on /ws/live-quotes."""
    with client.websocket_connect("/ws/live-quotes") as ws:
        _ = ws.receive_json()

        ws.send_json({"action": "ping"})
        # Read until pong message received (handling any interleaved quote broadcast)
        res = ws.receive_json()
        if res.get("type") == "quotes":
            res = ws.receive_json()
        assert res["type"] == "pong"
        assert "time" in res


def test_pipeline_websocket_connection_and_snapshot(client):
    """Test connecting to /ws/pipeline receives job_snapshot."""
    with client.websocket_connect("/ws/pipeline") as ws:
        msg = ws.receive_json()
        assert msg["type"] in ("job_snapshot", "heartbeat")
        assert "active" in msg


def test_pipeline_websocket_ping(client):
    """Test ping on /ws/pipeline."""
    with client.websocket_connect("/ws/pipeline") as ws:
        _ = ws.receive_json()
        ws.send_json({"action": "ping"})
        res = ws.receive_json()
        if res.get("type") == "heartbeat":
            res = ws.receive_json()
        assert res["type"] == "pong"
