"""Раунд 2 OWN1: «ночной дрейф» (PREREGISTRATION_OWN1.md, раздел 8). Один и тот же код для исследования и сейфа-3."""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "research_own1")
from common import Market  # noqa: E402

ET = "America/New_York"
VARIANTS = {
    "OD1": dict(t_in=(16, 50), t_out=(20, 0), next_day=False, swap=True),
    "OD2": dict(t_in=(18, 15), t_out=(2, 0), next_day=True, swap=False),
    "OD3": dict(t_in=(16, 50), t_out=(2, 0), next_day=True, swap=True),
}
SWAP_LONG = -45.5
RISK = 0.005
EQ0 = 50_000.0
NS_MIN = 60 * 10**9


def daily_sma(mk: Market, n=20):
    c = pd.Series(mk.mc, index=mk.idx).resample("1D").last().dropna()
    return c.rolling(n).mean()  # значение за день D использует закрытия по D включительно → брать D−1


def trades(mk: Market, var: str, filt: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    v = VARIANTS[var]
    atr_h1 = mk._atr("1h", 24)
    sma = daily_sma(mk)
    out = []
    days = pd.date_range(start.tz_convert(ET).date(), end.tz_convert(ET).date(), freq="D")
    for d in days:
        if d.weekday() > 3:  # пн–чт по Нью-Йорку
            continue
        tin = pd.Timestamp(d.date()).replace(hour=v["t_in"][0], minute=v["t_in"][1]).tz_localize(ET).tz_convert("UTC")
        dout = d + pd.Timedelta(days=1) if v["next_day"] else d
        tout = pd.Timestamp(dout.date()).replace(hour=v["t_out"][0], minute=v["t_out"][1]).tz_localize(ET).tz_convert("UTC")
        if not (start <= tin < end):
            continue
        p = mk.pos_at(tin.value)
        if p >= len(mk.t) or mk.t[p] > tin.value + 5 * NS_MIN:
            continue
        if filt == "F1":
            prev_day = (pd.Timestamp(mk.t[p], tz="UTC").normalize() - pd.Timedelta(days=1))
            s = sma.asof(prev_day)
            if not np.isfinite(s) or mk.mo[p] <= s:
                continue
        dist = 2.0 * atr_h1[p]
        if not np.isfinite(dist) or dist <= 0:
            continue
        cap = int((tout.value - mk.t[p]) // NS_MIN)
        R, xp, why, entry = mk.bracket(p, +1, dist, cap, tp=1e12)
        worst = (mk.bl[p:xp + 1].min() - 0.05 - entry) / dist
        nights = 0
        if v["swap"]:
            nights = 3 if d.weekday() == 2 else 1
        out.append(dict(entry_time=mk.idx[p], exit_time=mk.idx[xp], entry=entry, dist=dist, R_px=R, worst_R=min(worst, R),
                        reason=why, nights=nights))
    return pd.DataFrame(out)


def equity_sim(tr: pd.DataFrame) -> pd.DataFrame:
    eq, peak = EQ0, EQ0
    rows = []
    for _, t in tr.iterrows():
        lots = max(0.01, math.floor(RISK * eq / (t.dist * 100) * 100) / 100)
        swap = SWAP_LONG * lots * t.nights
        pnl = t.R_px * t.dist * 100 * lots + swap
        low = eq + min(t.worst_R * t.dist * 100 * lots + swap, pnl)
        dd_int = (peak - low) / peak
        eq_before = eq
        eq += pnl
        peak = max(peak, eq)
        rows.append({**t.to_dict(), "lots": lots, "swap": swap, "pnl": pnl, "r_net": pnl / (RISK * eq_before),
                     "eq_before": eq_before, "eq_after": eq, "dd_intra": dd_int})
    return pd.DataFrame(rows)


def dsr(r: np.ndarray, n_trials: int) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014), Sharpe по сделкам; V[SR] ≈ 1/T."""
    T = len(r)
    if T < 10:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g = 0.5772156649
    v = 1.0 / T
    sr0 = math.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * math.e)))
    sk = pd.Series(r).skew()
    ku = pd.Series(r).kurt() + 3
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr**2))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))


def metrics(e: pd.DataFrame, n_trials=(41, 11714)) -> dict:
    if e.empty:
        return {"n": 0}
    w, l = e[e.pnl > 0], e[e.pnl <= 0]
    gp, gl = w.pnl.sum(), -l.pnl.sum()
    r = e.r_net.to_numpy()
    yr = e.groupby(e.entry_time.dt.year).pnl.agg(["sum", lambda s: s[s > 0].sum() / max(-s[s <= 0].sum(), 1e-9)])
    yr.columns = ["usd", "pf"]
    eqc = np.concatenate([[EQ0], e.eq_after.to_numpy()])
    peak = np.maximum.accumulate(eqc)
    dd_close = ((peak - eqc) / peak).max()
    days = (e.entry_time.iloc[-1] - e.entry_time.iloc[0]).days or 1
    m = {"n": len(e), "wr": len(w) / len(e), "payoff": (w.pnl.mean() / -l.pnl.mean()) if len(l) and len(w) else np.nan,
         "pf": gp / max(gl, 1e-9), "net_usd": e.pnl.sum(), "usd_per_day": e.pnl.sum() / (days * 252 / 365),
         "dd": max(dd_close, e.dd_intra.max()), "mean_r": r.mean(), "t": r.mean() / (r.std(ddof=1) / math.sqrt(len(r))),
         "pos_years": int((yr.usd > 0).sum()), "n_years": len(yr), "years_pf_ge_1_2": int((yr.pf >= 1.2).sum()),
         "swap_usd": e.swap.sum(), "dsr_41": dsr(r, n_trials[0]), "dsr_all": dsr(r, n_trials[1])}
    for y, row in yr.iterrows():
        m[f"pf_{y}"] = row.pf
        m[f"usd_{y}"] = row.usd
    return m


def tier(m: dict, min_trades=100, years_need=(7, 6), vault=False) -> str:
    if m.get("n", 0) == 0:
        return "—"
    if vault:
        t1 = m["wr"] >= .59 and m["payoff"] >= 1.4 and m["pf"] >= 2.0 and m["dd"] <= .08 and m["n"] >= 30
        t2 = m["pf"] >= 1.3 and m["mean_r"] > 0 and m["t"] >= 2
    else:
        t1 = (m["wr"] >= .59 and m["payoff"] >= 1.4 and m["pf"] >= 2.0 and m["dd"] <= .08 and m["n"] >= min_trades
              and m["years_pf_ge_1_2"] >= years_need[0])
        t2 = m["pf"] >= 1.3 and m["t"] >= 3 and m["pos_years"] >= years_need[1]
    return "уровень 1" if t1 else ("уровень 2" if t2 else "не прошёл")
