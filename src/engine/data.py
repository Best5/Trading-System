"""Работа с барами: загрузка этапа A и пересборка M1 в старшие таймфреймы.

Индекс старших баров — время ЗАКРЫТИЯ бара (label='right'). Сигнал, посчитанный
на баре с меткой T, известен только в момент T, и вход возможен с минуты T.
Так исключается заглядывание вперёд.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import vault  # noqa: E402


def load_m1(stage: str = "A", candidate_id: str | None = None) -> pd.DataFrame:
    if stage == "A":
        return vault.load_stage_a()
    if stage == "B":
        if not candidate_id:
            raise ValueError("Для этапа B нужен id кандидата")
        return vault.load_stage_b(candidate_id)
    raise ValueError(stage)


def resample(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """OHLC по bid + средний спред. tf: '5min', '15min', '1h', '4h', '1D'."""
    r = m1.resample(tf, label="right", closed="left")
    out = pd.DataFrame(
        {
            "open": r["bid_open"].first(),
            "high": r["bid_high"].max(),
            "low": r["bid_low"].min(),
            "close": r["bid_close"].last(),
            "spread": r["spread_mean"].mean(),
            "ticks": r["ticks"].sum(),
        }
    ).dropna(subset=["open"])
    return out
