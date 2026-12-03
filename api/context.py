"""
API shared context: the one pipeline object every router, the job manager and the scheduler use.
"""

from __future__ import annotations

import logging

from core.pipeline import TradingPipeline
from core.pipeline import get_pipeline as _get_shared_pipeline

logger = logging.getLogger("Context")

# Use the SAME pipeline object that background jobs (JobManager / scheduler) resolve via core.pipeline.get_pipeline(); a second
# instance would keep stale webhook / risk settings.
pipeline = _get_shared_pipeline()
if pipeline.scheduler:
    pipeline.scheduler.start()


def get_pipeline() -> TradingPipeline:
    """Returns the master pipeline instance."""
    return pipeline
