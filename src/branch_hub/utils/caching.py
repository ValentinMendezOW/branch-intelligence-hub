"""Parquet-based local cache for API responses."""

import hashlib
import logging
import time
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from branch_hub.utils.config import CACHE_DIR

logger = logging.getLogger(__name__)


def _cache_path(key: str) -> Path:
    safe = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{safe}.parquet"


SOURCE_CACHE_TTL = 24 * 60 * 60


def cache_get(key: str, max_age_seconds: Optional[float] = None) -> Optional[pd.DataFrame]:
    p = _cache_path(key)
    if p.exists():
        age = time.time() - p.stat().st_mtime
        if max_age_seconds is not None and age > max_age_seconds:
            return None
        logger.info("Cache hit: %s", key)
        try:
            df = pd.read_parquet(p)
        except (OSError, ValueError):
            logger.warning("Unreadable cache: %s", key)
            return None
        df.attrs.setdefault("retrieved_at", datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat())
        df.attrs["delivery"] = "cached"
        return df
    return None


def cache_put(key: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    df.attrs["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    df.attrs["delivery"] = "fetched"
    p = _cache_path(key)
    # Readers should see either the previous complete response or the new one.
    with tempfile.NamedTemporaryFile(dir=p.parent, suffix=".parquet", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        df.to_parquet(temporary, index=False)
        os.replace(temporary, p)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info("Cached %d rows: %s", len(df), key)


def stale_cache(key: str) -> pd.DataFrame:
    """Use the last successful response only when a fresh fetch failed."""
    df = cache_get(key)
    if df is None:
        return pd.DataFrame()
    df.attrs["delivery"] = "stale fallback"
    return df
