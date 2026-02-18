"""Parquet-based local cache for API responses."""

import hashlib
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from branch_hub.utils.config import CACHE_DIR

logger = logging.getLogger(__name__)


def _cache_path(key: str) -> Path:
    safe = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{safe}.parquet"


def cache_get(key: str) -> Optional[pd.DataFrame]:
    p = _cache_path(key)
    if p.exists():
        logger.info("Cache hit: %s", key)
        return pd.read_parquet(p)
    return None


def cache_put(key: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    p = _cache_path(key)
    df.to_parquet(p, index=False)
    logger.info("Cached %d rows: %s", len(df), key)
