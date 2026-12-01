"""Совместимость и эффективность комбинаций стратегий (пары и тройки).

Каждая стратегия торгует своей позицией (по одной на стратегию) с риском risk_pct.
Портфель = все сделки, упорядоченные по времени закрытия. Просадка считается
консервативно: капитал на момент входа + худшая точка сделки, плюс закрытые результаты.

Совместимость пары:
- корреляция дневных результатов (ниже — лучше, стратегии дополняют друг друга);
- доля дней, где торгуют обе (пересечение) и где торгует хотя бы одна (покрытие).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC")


def portfolio_metrics(trades: pd.DataFrame, trading_days: pd.DatetimeIndex, init: float) -> dict:
    if trades.empty:
        return {"trades": 0}
    t = trades.sort_values("exit_time").reset_index(drop=True)
    eq_after = init + t.pnl.cumsum().to_numpy()
    # капитал до входа: всё, что закрылось раньше входа этой сделки
    closed_before = np.searchsorted(t.exit_time.to_numpy(), t.entry_time.to_numpy(), side="right")
    cum = np.r_[0.0, t.pnl.cumsum().to_numpy()]
    eq_at_entry = init + cum[closed_before]
    peak = np.maximum.accumulate(np.r_[init, eq_after])
    peak_at_entry = peak[closed_before]
    dd_in = (peak_at_entry - (eq_at_entry + t.mae.to_numpy())) / peak_at_entry
    dd_close = (peak[1:] - eq_after) / peak[1:]
    w = t.pnl > 0
    gl = -t.pnl[~w].sum()
    days = t.entry_time.dt.normalize().unique()
    net = float(t.pnl.sum())
    def part(mask):
        x = t[mask]
        if x.empty:
            return 0.0, 0.0
        ww = x.pnl > 0
        g = -x.pnl[~ww].sum()
        return float(ww.mean()), float(x.pnl[ww].sum() / g) if g > 0 else 99.0
    trw, trp = part(t.entry_time < TRAIN_END)
    vaw, vap = part(t.entry_time >= TRAIN_END)
    return {
        "trades": int(len(t)), "win_rate": float(w.mean()),
        "profit_factor": float(t.pnl[w].sum() / gl) if gl > 0 else 99.0,
        "net": net, "max_dd": float(max(dd_in.max(), dd_close.max(), 0)),
        "day_coverage": len(days) / max(1, len(trading_days)),
        "avg_daily_usd": net / max(1, len(trading_days)),
        "train_wr": trw, "train_pf": trp, "valid_wr": vaw, "valid_pf": vap,
    }


def daily_pnl(trades: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    s = trades.groupby(trades.entry_time.dt.normalize()).pnl.sum()
    return s.reindex(days.tz_localize("UTC") if days.tz is None else days, fill_value=0.0)


def compatibility(a: pd.DataFrame, b: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    pa, pb = daily_pnl(a, days), daily_pnl(b, days)
    da, db = set(a.entry_time.dt.normalize()), set(b.entry_time.dt.normalize())
    n = max(1, len(days))
    return {
        "corr": float(pa.corr(pb)) if pa.std() > 0 and pb.std() > 0 else 0.0,
        "both_days": len(da & db) / n,
        "union_days": len(da | db) / n,
    }


def scan_combos(members: dict[str, pd.DataFrame], days, init, sizes=(2, 3)) -> pd.DataFrame:
    rows = []
    keys = list(members)
    for k in sizes:
        for combo in itertools.combinations(keys, k):
            tags = [c.split("#")[0] for c in combo]
            if len(set(tags)) < len(tags):
                continue  # одна и та же стратегия с разными параметрами — не комбинация
            tr = pd.concat([members[c] for c in combo], ignore_index=True)
            m = portfolio_metrics(tr, days, init)
            row = {"combo": " + ".join(combo), "size": k, **m}
            if k == 2:
                row.update(compatibility(members[combo[0]], members[combo[1]], days))
            rows.append(row)
    return pd.DataFrame(rows)
