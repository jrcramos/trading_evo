"""
OmniKNN API - Shared Execution Context & Engine Singletons
Provides thread-safe access to the master pipeline, analog engine, and WebSocket manager.
"""

from __future__ import annotations

import logging
from typing import Optional

from core.analog_engine import AnalogEngine
from core.pipeline import OmniKNNPipeline
from core.pipeline import get_pipeline as _get_shared_pipeline

try:
    from core.timesfm_engine import timesfm_engine
except ImportError:
    timesfm_engine = None

logger = logging.getLogger("OmniKNN-Context")

# Master singleton instances.
# Use the SAME pipeline object that background jobs (JobManager / scheduler) resolve via
# core.pipeline.get_pipeline(); a second instance would keep stale webhook/risk settings.
pipeline = _get_shared_pipeline()
if pipeline.scheduler:
    pipeline.scheduler.start()

analog_engine = AnalogEngine()


def get_pipeline() -> OmniKNNPipeline:
    """Returns the master OmniKNN pipeline instance."""
    return pipeline


def get_analog_engine() -> AnalogEngine:
    """Returns the walk-forward analog engine instance."""
    return analog_engine
