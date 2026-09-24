"""
OmniKNN Trading Hub — WebSocket Streaming Service
Provides low-latency real-time streaming for:
  1. /ws/live-quotes: Real-time price ticks, bid/ask spreads, 24h ranges, and market stats.
  2. /ws/pipeline: Event-driven pipeline execution progress, step updates, and log lines.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("OmniKNN-WebSockets")


class WebSocketManager:
    """Manages active WebSocket connections for live quotes and background pipeline jobs."""

    def __init__(self):
        self._quote_clients: Set[WebSocket] = set()
        self._pipeline_clients: Set[WebSocket] = set()
        self._quote_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._pipeline_ref = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def initialize(self, pipeline_instance, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Attaches pipeline instance and hooks into JobManager for live event streaming."""
        self._pipeline_ref = pipeline_instance
        self._loop = loop or asyncio.get_event_loop()

        # Register callback with JobManager so background worker events push straight to WebSockets
        try:
            from core.job_manager import get_job_manager
            jm = get_job_manager()
            jm.add_subscriber(self._handle_job_manager_event)
            logger.info("WebSocketManager successfully registered with JobManager pub/sub.")
        except Exception as e:
            logger.warning(f"Could not register WebSocketManager with JobManager: {e}")

    def _handle_job_manager_event(self, event_data: Dict[str, Any]) -> None:
        """Thread-safe event handler called by JobManager worker threads."""
        if not self._pipeline_clients or not self._loop or self._loop.is_closed():
            return

        event_name = event_data.get("event", "job_update")
        msg = {
            "type": event_name,
            "active": bool(event_data.get("job", {}).get("status") == "RUNNING"),
            "job": event_data.get("job"),
            "log": event_data.get("log"),
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        }

        asyncio.run_coroutine_threadsafe(self.broadcast_pipeline(msg), self._loop)

    # --- Live Quotes WebSocket Handlers ---

    async def connect_quotes(self, websocket: WebSocket) -> None:
        """Accepts and registers a client for live market quotes."""
        await websocket.accept()
        self._quote_clients.add(websocket)
        logger.info(f"Quote client connected. Total clients: {len(self._quote_clients)}")

        # Send immediate initial snapshot
        try:
            snapshot = await self._fetch_quotes_snapshot()
            await websocket.send_json({
                "type": "quotes_snapshot",
                "board": snapshot,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "count": len(snapshot),
            })
        except Exception as e:
            logger.debug(f"Failed to send initial quote snapshot: {e}")

        # Ensure background streaming loop is active
        self._ensure_quote_streaming_task()

    def disconnect_quotes(self, websocket: WebSocket) -> None:
        """Removes a quote client."""
        self._quote_clients.discard(websocket)
        logger.info(f"Quote client disconnected. Total clients: {len(self._quote_clients)}")

    async def broadcast_quotes(self, message: Dict[str, Any]) -> None:
        """Sends quotes payload to all connected clients."""
        if not self._quote_clients:
            return

        dead_sockets: List[WebSocket] = []
        for ws in list(self._quote_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead_sockets.append(ws)

        for ws in dead_sockets:
            self.disconnect_quotes(ws)

    async def _fetch_quotes_snapshot(self) -> List[Dict[str, Any]]:
        """Asynchronously fetches live ticker board without blocking the main event loop."""
        if not self._pipeline_ref:
            return []
        try:
            return await asyncio.to_thread(self._pipeline_ref.data_engine.get_live_ticker_board)
        except Exception as e:
            logger.debug(f"Error fetching live ticker snapshot: {e}")
            return []

    def _ensure_quote_streaming_task(self) -> None:
        """Starts background loop if not already running."""
        if self._quote_task is None or self._quote_task.done():
            self._quote_task = asyncio.create_task(self._run_quotes_broadcast_loop())

    async def _run_quotes_broadcast_loop(self) -> None:
        """Continuously streams live market quotes to subscribers every ~2.5 seconds."""
        logger.info("Starting live quotes streaming loop...")
        try:
            while True:
                if self._quote_clients:
                    board = await self._fetch_quotes_snapshot()
                    if board:
                        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                        await self.broadcast_quotes({
                            "type": "quotes",
                            "board": board,
                            "timestamp": now_utc,
                            "count": len(board),
                        })
                # Stream cadence: 2.5s for snappy updates without exceeding provider rate limits
                await asyncio.sleep(2.5)
        except asyncio.CancelledError:
            logger.info("Live quotes streaming loop cancelled.")
        except Exception as e:
            logger.error(f"Error in quotes broadcast loop: {e}", exc_info=True)

    # --- Pipeline Progress WebSocket Handlers ---

    async def connect_pipeline(self, websocket: WebSocket) -> None:
        """Accepts and registers a client for background pipeline job progress."""
        await websocket.accept()
        self._pipeline_clients.add(websocket)
        logger.info(f"Pipeline client connected. Total clients: {len(self._pipeline_clients)}")

        # Send immediate initial active job snapshot
        try:
            from core.job_manager import get_job_manager
            jm = get_job_manager()
            active_job = jm.get_active_job()
            await websocket.send_json({
                "type": "job_snapshot",
                "active": bool(active_job and active_job.status == "RUNNING"),
                "job": active_job.to_dict() if active_job else None,
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            })
        except Exception as e:
            logger.debug(f"Failed to send initial pipeline job snapshot: {e}")

        # Ensure heartbeat keepalive task is running
        self._ensure_heartbeat_task()

    def disconnect_pipeline(self, websocket: WebSocket) -> None:
        """Removes a pipeline client."""
        self._pipeline_clients.discard(websocket)
        logger.info(f"Pipeline client disconnected. Total clients: {len(self._pipeline_clients)}")

    async def broadcast_pipeline(self, message: Dict[str, Any]) -> None:
        """Broadcasts job status, progress, and logs to connected pipeline subscribers."""
        if not self._pipeline_clients:
            return

        dead_sockets: List[WebSocket] = []
        for ws in list(self._pipeline_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead_sockets.append(ws)

        for ws in dead_sockets:
            self.disconnect_pipeline(ws)

    def _ensure_heartbeat_task(self) -> None:
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._run_heartbeat_loop())

    async def _run_heartbeat_loop(self) -> None:
        """Sends periodic lightweight keepalive heartbeats to keep WebSockets alive."""
        try:
            while True:
                await asyncio.sleep(5.0)
                if self._pipeline_clients:
                    from core.job_manager import get_job_manager
                    jm = get_job_manager()
                    active_job = jm.get_active_job()
                    await self.broadcast_pipeline({
                        "type": "heartbeat",
                        "active": bool(active_job and active_job.status == "RUNNING"),
                        "job_id": active_job.id if active_job else None,
                        "status": active_job.status if active_job else "IDLE",
                    })
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug(f"Heartbeat loop notice: {e}")


# Singleton WebSocketManager instance
websocket_manager = WebSocketManager()
