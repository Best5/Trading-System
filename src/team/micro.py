"""Признаки микроструктуры тиков на момент сигнала (только закрытые минуты до t)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MICRO_DIR = Path("/home/claude/market_data/stage_a/micro")


def load_micro(symbol: str = "XAUUSD") -> pd.DataFrame:
    files = sorted(MICRO_DIR.glob(f"{symbol}_MICRO_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    return df[df.index < pd.Timestamp("2025-01-01", tz="UTC")]  # только этап A


class MicroFeatures:
    def __init__(self, m1: pd.DataFrame, micro_df: pd.DataFrame | None = None):
        """micro_df — микроструктура того же периода, что m1 (по умолчанию этап A)."""
        mi = (load_micro() if micro_df is None else micro_df).reindex(m1.index).fillna(0.0)
        self.t = m1.index.as_unit("ns").asi8
        self.c_up = np.r_[0.0, np.cumsum(mi.up.to_numpy())]
        self.c_dn = np.r_[0.0, np.cumsum(mi.down.to_numpy())]
        self.c_path = np.r_[0.0, np.cumsum(mi.path.to_numpy())]
        self.close = m1.bid_close.to_numpy()
        ticks = (mi.up + mi.down).to_numpy()
        self.c_ticks = np.r_[0.0, np.cumsum(ticks)]

    def _k(self, times: pd.DatetimeIndex) -> np.ndarray:
        """Число закрытых минут строго до t (индекс конца окна в кумулятивных суммах)."""
        return np.searchsorted(self.t, times.as_unit("ns").asi8, side="left")

    def build(self, times: pd.DatetimeIndex, side: np.ndarray) -> pd.DataFrame:
        k = self._k(times)
        out = {}
        for w in (15, 60, 240):
            j = np.maximum(k - w, 0)
            up = self.c_up[k] - self.c_up[j]
            dn = self.c_dn[k] - self.c_dn[j]
            tot = np.maximum(up + dn, 1)
            out[f"imb_{w}"] = (up - dn) / tot * side
            path = self.c_path[k] - self.c_path[j]
            disp = np.abs(self.close[np.maximum(k - 1, 0)] - self.close[np.maximum(j - 1, 0)])
            out[f"eff_{w}"] = disp / np.maximum(path, 1e-9)       # эффективность движения
            move = (self.close[np.maximum(k - 1, 0)] - self.close[np.maximum(j - 1, 0)]) * side
            out[f"div_{w}"] = np.sign(move) - np.sign(out[f"imb_{w}"])  # расхождение цена/поток
        j60 = np.maximum(k - 60, 0)
        j20d = np.maximum(k - 60 * 24 * 20, 0)
        act60 = (self.c_ticks[k] - self.c_ticks[j60]) / 60
        act20d = (self.c_ticks[k] - self.c_ticks[j20d]) / np.maximum(k - j20d, 1)
        out["activity"] = act60 / np.maximum(act20d, 1e-9)
        return pd.DataFrame(out, index=range(len(times)))
