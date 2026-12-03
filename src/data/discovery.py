"""Набор «исследование» для OWN1 (см. PREREGISTRATION_OWN1.md): все уже виденные данные 2018-07…2026-11.

Сейф-2 (2019–2021) и сейф (2025–2026) уже открыты и использованы, поэтому здесь они служат для поиска,
а не для проверки. Каждое чтение всё равно пишется в журналы обоих сейфов, чтобы история доступа была полной.
Сейф-3 (2015-08…2018-06) этим модулем не читается.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/home/claude/market_data")
SOURCES = [ROOT / "holdout", ROOT / "stage_a", ROOT / "vault"]
EVAL_START = pd.Timestamp("2019-01-01", tz="UTC")
EVAL_END = pd.Timestamp("2026-12-01", tz="UTC")
LOGS = [ROOT / "holdout" / "access_log.jsonl", ROOT / "vault" / "access_log.jsonl"]


def _log(purpose: str):
    ev = {"event": "research_read", "candidate": "OWN1-discovery", "purpose": purpose,
          "at": datetime.now(timezone.utc).isoformat()}
    for p in LOGS:
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def _cat(sub: str) -> pd.DataFrame:
    files = []
    for s in SOURCES:
        files += sorted((s / sub).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df.index = df.index.as_unit("ns")
    return df


def load_discovery(purpose: str, with_micro: bool = True):
    """(m1, micro) за 2018-07…2026-11. Сделки учитывать с EVAL_START."""
    _log(purpose)
    m1 = _cat("months")
    if not with_micro:
        return m1, None
    return m1, _cat("micro")
