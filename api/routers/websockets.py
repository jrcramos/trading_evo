"""
Evo Trading Hub API - WebSocket Streaming Router
Provides low-latency bi-directional streaming for live market quotes and pipeline execution progress.
"""

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.context import pipeline
from api.websockets import websocket_manager

logger = logging.getLogger("Evo-WebSocketsRouter")

router = APIRouter(tags=["Real-Time WebSockets"])


@router.websocket("/ws/live-quotes")
async def websocket_live_quotes(websocket: WebSocket):
    """
    Low-latency real-time streaming market quote ticker board.
    Streams price ticks, bid/ask spreads, 24h ranges, and timestamps with zero polling delay.
    """
    await websocket_manager.connect_quotes(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            if action == "ping":
                await websocket.send_json({"type": "pong", "time": datetime.now(timezone.utc).isoformat()})
            elif action == "refresh_quotes":
                board = await asyncio.to_thread(pipeline.data_engine.get_live_ticker_board, force_refresh=True)
                await websocket.send_json({
                    "type": "quotes",
                    "board": board,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "count": len(board),
                })
    except WebSocketDisconnect:
        websocket_manager.disconnect_quotes(websocket)
    except Exception as e:
        logger.debug(f"Quote WebSocket connection closed: {e}")
        websocket_manager.disconnect_quotes(websocket)


@router.websocket("/ws/pipeline")
async def websocket_pipeline(websocket: WebSocket):
    """
    Real-time streaming pipeline execution progress, step updates, and log lines.
    Pushes updates instantly without requiring client HTTP polling.
    """
    await websocket_manager.connect_pipeline(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            if action == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        websocket_manager.disconnect_pipeline(websocket)
    except Exception as e:
        logger.debug(f"Pipeline WebSocket connection closed: {e}")
        websocket_manager.disconnect_pipeline(websocket)
