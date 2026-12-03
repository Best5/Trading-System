"""Общие функции исследования OWN1: массивы цен, ATR, вилка TP/SL с издержками (см. PREREGISTRATION_OWN1.md)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SLIP = 0.05


class Market:
    def __init__(self, m1: pd.DataFrame):
        m1 = m1[~m1.index.duplicated()].sort_index()
        self.m1 = m1
        self.idx = m1.index.as_unit("ns")
        self.t = self.idx.asi8
        for k in ["bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close"]:
            setattr(self, k.replace("bid_", "b").replace("ask_", "a").replace("open", "o").replace("high", "h").replace("low", "l").replace("close", "c"),
                    m1[k].to_numpy(np.float64))
        self.mo = (self.bo + self.ao) / 2
        self.mh = (self.bh + self.ah) / 2
        self.ml = (self.bl + self.al) / 2
        self.mc = (self.bc + self.ac) / 2
        self.spread = m1["spread_mean"].to_numpy(np.float64)
        self._atr_m5 = self._atr("5min", 24)

    def _atr(self, rule: str, n: int) -> np.ndarray:
        """ATR по mid; значение на строке τ использует только бары, закрытые к моменту τ (открытие строки)."""
        mid = pd.DataFrame({"h": self.mh, "l": self.ml, "c": self.mc}, index=self.idx)
        b = mid.resample(rule, label="right", closed="left").agg({"h": "max", "l": "min", "c": "last"}).dropna()
        pc = b.c.shift(1)
        tr = np.maximum(b.h - b.l, np.maximum((b.h - pc).abs(), (b.l - pc).abs()))
        atr = tr.rolling(n).mean()
        lab = atr.index.as_unit("ns").asi8
        pos = np.searchsorted(lab, self.t, side="right") - 1
        out = np.full(len(self.t), np.nan)
        ok = pos >= 0
        out[ok] = atr.to_numpy()[pos[ok]]
        return out

    def atr_m5(self, pos):
        return self._atr_m5[pos]

    def pos_at(self, ts_ns):
        """Первая строка с временем ≥ ts."""
        return np.searchsorted(self.t, ts_ns, side="left")

    def bracket(self, pos: int, side: int, d: float, cap_min: int, kind: str = "mkt", price: float | None = None,
                tp: float | None = None, sl: float | None = None, use_bracket: bool = True):
        """Одна сделка. Возвращает (R, exit_pos, reason, entry). R = side·(exit−entry)/d за вычетом издержек.

        kind="mkt": вход по открытию строки pos (ask/bid ± SLIP), выходы проверяются с той же строки, SL первым.
        kind="lim": вход по price внутри строки pos (исполнение проверяет вызывающий); в строке входа проверяется
        только SL (консервативно), TP — со следующей строки.
        """
        n = len(self.t)
        if pos >= n or not np.isfinite(d) or d <= 0:
            return np.nan, pos, "skip", np.nan
        if kind == "mkt":
            entry = self.ao[pos] + SLIP if side == 1 else self.bo[pos] - SLIP
        else:
            entry = price
        end = min(np.searchsorted(self.t, self.t[pos] + cap_min * 60_000_000_000, side="left"), n - 1)
        if use_bracket:
            SL = sl if sl is not None else entry - side * d
            TP = tp if tp is not None else entry + side * d
            w = slice(pos, end)
            if side == 1:
                sl_hit = self.bl[w] <= SL
                tp_hit = self.bh[w] >= TP
            else:
                sl_hit = self.ah[w] >= SL
                tp_hit = self.al[w] <= TP
            if kind == "lim" and len(tp_hit):
                tp_hit = tp_hit.copy()
                tp_hit[0] = False
            i_sl = np.argmax(sl_hit) if sl_hit.any() else None
            i_tp = np.argmax(tp_hit) if tp_hit.any() else None
            if i_sl is not None and (i_tp is None or i_sl <= i_tp):
                p = pos + i_sl
                if side == 1:
                    ex = min(SL, self.bo[p]) - SLIP if p > pos else SL - SLIP
                else:
                    ex = max(SL, self.ao[p]) + SLIP if p > pos else SL + SLIP
                return side * (ex - entry) / d, p, "SL", entry
            if i_tp is not None:
                return side * (TP - entry) / d, pos + i_tp, "TP", entry
        ex = self.bo[end] - SLIP if side == 1 else self.ao[end] + SLIP
        return side * (ex - entry) / d, end, "TIME", entry


def summarize(name: str, ev: pd.DataFrame) -> dict:
    """ev: колонки time (UTC), R. t по событиям и t по дням (кластеризация по дню — консервативнее)."""
    ev = ev.dropna(subset=["R"])
    if len(ev) < 5:
        return {"hyp": name, "n": len(ev)}
    r = ev.R.to_numpy()
    day = ev.time.dt.floor("D")
    dm = ev.groupby(day).R.sum()
    t_ev = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    t_day = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm)))
    yr = ev.groupby(ev.time.dt.year).R.mean()
    pos_years = int((yr > 0).sum())
    pf = r[r > 0].sum() / max(-r[r < 0].sum(), 1e-9)
    out = {"hyp": name, "n": len(r), "wr": (r > 0).mean(), "mean_R": r.mean(), "pf_R": pf, "t_ev": t_ev,
           "t_day": t_day, "pos_years": f"{pos_years}/{len(yr)}"}
    for y, v in yr.items():
        out[str(y)] = v
    return out
