"""Скальпинг с добором позиции, безубытком и подтягиванием стопа (PREREGISTRATION_SCALP.md)."""
from __future__ import annotations

import math

import numba as nb
import numpy as np
import pandas as pd

SLIP = 0.05


# ---------------------------------------------------------------- индикаторы
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def bars(mid: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Бары по mid; метка — время закрытия (без заглядывания вперёд)."""
    b = mid.resample(rule, label="right", closed="left").agg(
        {"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    return b


class Data:
    def __init__(self, m1: pd.DataFrame):
        m1 = m1[~m1.index.duplicated()].sort_index()
        m1.index = m1.index.as_unit("ns")
        self.m1 = m1
        self.idx = m1.index
        g = lambda k: m1[k].to_numpy(np.float64)
        self.bo, self.bh, self.bl, self.bc = g("bid_open"), g("bid_high"), g("bid_low"), g("bid_close")
        self.ao, self.ah, self.al, self.ac = g("ask_open"), g("ask_high"), g("ask_low"), g("ask_close")
        self.mid = pd.DataFrame({"o": (self.bo + self.ao) / 2, "h": (self.bh + self.ah) / 2, "l": (self.bl + self.al) / 2,
                                 "c": (self.bc + self.ac) / 2, "v": m1["ticks"].to_numpy(np.float64) if "ticks" in m1 else 1.0},
                                index=self.idx)
        mins = self.idx.hour * 60 + self.idx.minute
        self.mod = np.asarray(mins, dtype=np.int64)
        self.day = np.asarray((self.idx.asi8 // (86400 * 10**9)), dtype=np.int64)
        self.m5 = bars(self.mid, "5min")
        a5 = atr(self.m5.h, self.m5.l, self.m5.c, 14)
        self.atr5_row = self._asof(a5)
        # VWAP дня (UTC) по M1, объём = число тиков
        typ = (self.mid.h + self.mid.l + self.mid.c) / 3
        v = self.mid.v.clip(lower=1)
        key = self.idx.normalize()
        self.vwap_m1 = (typ * v).groupby(key).cumsum() / v.groupby(key).cumsum()

    def _asof(self, s: pd.Series) -> np.ndarray:
        lab = s.index.as_unit("ns").asi8
        pos = np.searchsorted(lab, self.idx.asi8, side="right") - 1
        out = np.full(len(self.idx), np.nan)
        ok = pos >= 0
        out[ok] = s.to_numpy()[pos[ok]]
        return out

    def row_at(self, times: pd.DatetimeIndex) -> np.ndarray:
        """Первая строка M1 с временем ≥ t (момент исполнения сигнала, закрытого в t)."""
        return np.searchsorted(self.idx.asi8, times.as_unit("ns").asi8, side="left")


# ---------------------------------------------------------------- входы
def _pack(D: Data, t: pd.DatetimeIndex, side: np.ndarray, stop: np.ndarray, src: str) -> pd.DataFrame:
    pos = D.row_at(t)
    df = pd.DataFrame({"pos": pos, "side": side.astype(np.int64), "stop": stop, "t": t, "src": src})
    df = df[(df.pos < len(D.idx)) & np.isfinite(df.stop)]
    hr = df.t.dt.hour * 60 + df.t.dt.minute
    df = df[(hr >= 7 * 60) & (hr <= 19 * 60)]
    return df.sort_values("pos").reset_index(drop=True)


def sig_e1(D: Data) -> pd.DataFrame:
    b = D.m5
    e9, e20, e50 = ema(b.c, 9), ema(b.c, 20), ema(b.c, 50)
    a = atr(b.h, b.l, b.c, 14)
    vw = pd.Series(D.vwap_m1.to_numpy(), index=D.idx)
    vwap = pd.Series(vw.reindex(b.index - pd.Timedelta(minutes=1)).to_numpy(), index=b.index)
    up = (e9 > e20) & (e20 > e50) & (b.c > vwap) & (b.l <= e20) & (b.c > e20) & (b.c > b.o)
    dn = (e9 < e20) & (e20 < e50) & (b.c < vwap) & (b.h >= e20) & (b.c < e20) & (b.c < b.o)
    out = []
    for m, s in ((up, 1), (dn, -1)):
        stop = (b.l - 0.1 * a) if s == 1 else (b.h + 0.1 * a)
        dist = (b.c - stop) * s
        ok = m & (dist >= 0.3 * a) & (dist <= 2.0 * a)
        out.append(_pack(D, b.index[ok], np.full(ok.sum(), s), stop[ok].to_numpy(), "E1"))
    return pd.concat(out).sort_values("pos").reset_index(drop=True)


def _htf_trend(D: Data, rule: str, idx: pd.DatetimeIndex) -> pd.Series:
    h = bars(D.mid, rule)
    e20, e34, e100 = ema(h.c, 20), ema(h.c, 34), ema(h.c, 100)
    tr = np.where((e20 > e34) & (e34 > e100), 1, np.where((e20 < e34) & (e34 < e100), -1, 0))
    tr = pd.Series(tr, index=h.index)
    pos = np.searchsorted(h.index.as_unit("ns").asi8, idx.as_unit("ns").asi8, side="right") - 1
    v = np.where(pos >= 0, tr.to_numpy()[np.clip(pos, 0, None)], 0)
    return pd.Series(v, index=idx)


def sig_e2(D: Data) -> pd.DataFrame:
    b = D.m5
    a = atr(b.h, b.l, b.c, 14)
    vw = pd.Series(D.vwap_m1.to_numpy(), index=D.idx)
    vwap = pd.Series(vw.reindex(b.index - pd.Timedelta(minutes=1)).to_numpy(), index=b.index)
    h1, h4 = _htf_trend(D, "1h", b.index), _htf_trend(D, "4h", b.index)
    pc, pv = b.c.shift(1), vwap.shift(1)
    up = (b.c > vwap) & (pc <= pv) & (h1 == 1) & (h4 == 1)
    dn = (b.c < vwap) & (pc >= pv) & (h1 == -1) & (h4 == -1)
    out = []
    for m, s in ((up, 1), (dn, -1)):
        stop = b.c - s * 1.5 * a
        out.append(_pack(D, b.index[m], np.full(m.sum(), s), stop[m].to_numpy(), "E2"))
    return pd.concat(out).sort_values("pos").reset_index(drop=True)


def sig_e3(D: Data) -> pd.DataFrame:
    c = D.mid.c
    r = rsi(c, 14)
    e200 = ema(c, 200)
    a1 = atr(D.mid.h, D.mid.l, c, 14)
    up = (r < 30) & (r.shift(1) >= 30) & (c > e200)
    dn = (r > 70) & (r.shift(1) <= 70) & (c < e200)
    t_close = D.idx + pd.Timedelta(minutes=1)          # сигнал по закрытию минуты
    out = []
    for m, s in ((up, 1), (dn, -1)):
        stop = c - s * 1.5 * a1
        out.append(_pack(D, t_close[m.to_numpy()], np.full(int(m.sum()), s), stop[m].to_numpy(), "E3"))
    return pd.concat(out).sort_values("pos").reset_index(drop=True)


def sig_e4(D: Data) -> pd.DataFrame:
    b = D.m5
    a = atr(b.h, b.l, b.c, 14)
    rows = []
    days = b.index.normalize().unique()
    hh = b.index.hour * 60 + b.index.minute
    for start in (7 * 60, 13 * 60 + 30):
        rng_mask = (hh > start) & (hh <= start + 30)          # бары, закрывшиеся в 07:05–07:30
        after = (hh > start + 30) & (hh <= 19 * 60)
        bd = b.index.normalize()
        for d in days:
            dm = bd == d
            r = b[dm & rng_mask]
            if len(r) < 6:
                continue
            hi, lo = r.h.max(), r.l.min()
            w = b[dm & after]
            if w.empty:
                continue
            brk_up = w.index[w.c > hi]
            brk_dn = w.index[w.c < lo]
            first = None
            if len(brk_up) and (not len(brk_dn) or brk_up[0] < brk_dn[0]):
                first, s, stop = brk_up[0], 1, lo
            elif len(brk_dn):
                first, s, stop = brk_dn[0], -1, hi
            if first is None:
                continue
            dist = (b.c[first] - stop) * s
            if 0.3 * a[first] <= dist <= 3.0 * a[first]:
                rows.append((first, s, stop))
    if not rows:
        return pd.DataFrame(columns=["pos", "side", "stop", "t", "src"])
    t = pd.DatetimeIndex([r[0] for r in rows])
    return _pack(D, t, np.array([r[1] for r in rows]), np.array([r[2] for r in rows], float), "E4")


SIGNALS = {"E1": sig_e1, "E2": sig_e2, "E3": sig_e3, "E4": sig_e4}


# ---------------------------------------------------------------- симулятор
@nb.njit(cache=True)
def simulate(bo, bh, bl, bc, ao, ah, al, ac, atr5, mod, day,
             sig_pos, sig_side, sig_stop,
             base_tp_r, be_at, trail_start, trail_dist, add_k, add_frac, max_adds, slip, fc_min,
             max_per_day, max_consec_loss):
    n = len(bo)
    ns = len(sig_pos)
    o_entry = np.empty(ns, np.int64); o_exit = np.empty(ns, np.int64); o_side = np.empty(ns, np.int64)
    o_R = np.empty(ns); o_pnlR = np.empty(ns); o_maeR = np.empty(ns); o_adds = np.empty(ns, np.int64)
    o_reason = np.empty(ns, np.int64)   # 0 SL/стоп, 1 TP, 2 закрытие сессии
    k = 0
    free_at = -1
    cur_day = -1; cnt_day = 0; consec = 0
    for q in range(ns):
        p = sig_pos[q]
        if p <= free_at or p >= n - 1:
            continue
        if day[p] != cur_day:
            cur_day = day[p]; cnt_day = 0; consec = 0
        if cnt_day >= max_per_day or consec >= max_consec_loss:
            continue
        if mod[p] >= fc_min:
            continue
        s = sig_side[q]
        e0 = ao[p] + slip if s == 1 else bo[p] - slip
        stop = sig_stop[q]
        R = s * (e0 - stop)
        if R <= 0.0:
            continue
        U = 1.0; A = e0; nadd = 0
        tp = e0 + s * base_tp_r * R if base_tp_r > 0 else np.nan
        peak = e0
        mae = 0.0
        pend_add = False
        reason = 2; xp = 0.0; j = p
        while j < n:
            if day[j] != day[p] or mod[j] >= fc_min:
                xp = bo[j] - slip if s == 1 else ao[j] + slip
                reason = 2
                break
            if pend_add:
                pa = ao[j] + slip if s == 1 else bo[j] - slip
                A = (A * U + pa * add_frac) / (U + add_frac)
                U += add_frac
                nadd += 1
                pend_add = False
                if s == 1:
                    if A + 0.05 > stop:
                        stop = A + 0.05
                else:
                    if A - 0.05 < stop:
                        stop = A - 0.05
            # стоп
            if s == 1:
                if bl[j] <= stop:
                    xp = (min(stop, bo[j]) if j > p else stop) - slip
                    reason = 0
                    wv = (min(bl[j], xp) - A) * U
                    if wv < mae:
                        mae = wv
                    break
                if base_tp_r > 0 and bh[j] >= tp and j > p - 1:
                    xp = tp; reason = 1
                    break
                wv = (bl[j] - A) * U
            else:
                if ah[j] >= stop:
                    xp = (max(stop, ao[j]) if j > p else stop) + slip
                    reason = 0
                    wv = (A - max(ah[j], xp)) * U
                    if wv < mae:
                        mae = wv
                    break
                if base_tp_r > 0 and al[j] <= tp:
                    xp = tp; reason = 1
                    break
                wv = (A - ah[j]) * U
            if wv < mae:
                mae = wv
            # после закрытия минуты: пик, безубыток, трейлинг, добор
            if s == 1:
                if bh[j] > peak:
                    peak = bh[j]
            else:
                if al[j] < peak:
                    peak = al[j]
            fav = s * (peak - e0) / R
            if be_at > 0 and fav >= be_at:
                if s == 1:
                    if A + 0.05 > stop:
                        stop = A + 0.05
                else:
                    if A - 0.05 < stop:
                        stop = A - 0.05
            if trail_start > 0 and fav >= trail_start:
                ts = peak - s * trail_dist * R
                if s == 1:
                    if ts > stop:
                        stop = ts
                else:
                    if ts < stop:
                        stop = ts
            if add_k > 0 and nadd < max_adds and fav >= add_k * (nadd + 1) and j + 1 < n:
                cur = bc[j] if s == 1 else ac[j]
                pa = ao[j + 1] + slip if s == 1 else bo[j + 1] - slip
                A2 = (A * U + pa * add_frac) / (U + add_frac)
                room = s * (cur - A2)
                if room >= 1.5 * atr5[j]:
                    pend_add = True
            j += 1
        if j >= n:
            j = n - 1
            xp = bc[j] - slip if s == 1 else ac[j] + slip
        pnl = s * (xp - A) * U
        o_entry[k] = p; o_exit[k] = j; o_side[k] = s; o_R[k] = R
        o_pnlR[k] = pnl / R; o_maeR[k] = mae / R; o_adds[k] = nadd; o_reason[k] = reason
        k += 1
        free_at = j
        cnt_day += 1
        if pnl < 0:
            consec += 1
        else:
            consec = 0
    return o_entry[:k], o_exit[:k], o_side[:k], o_R[:k], o_pnlR[:k], o_maeR[:k], o_adds[:k], o_reason[:k]


def run_variant(D: Data, sig: pd.DataFrame, v: dict) -> pd.DataFrame:
    r = simulate(D.bo, D.bh, D.bl, D.bc, D.ao, D.ah, D.al, D.ac, np.nan_to_num(D.atr5_row, nan=1e9), D.mod, D.day,
                 sig.pos.to_numpy(np.int64), sig.side.to_numpy(np.int64), sig.stop.to_numpy(np.float64),
                 v["tp"], v["be"], v["ts"], v["td"], v["add"], 0.5, 2, SLIP, 20 * 60 + 45, 6, 2)
    cols = ["entry", "exit", "side", "R", "pnl_R", "mae_R", "adds", "reason"]
    t = pd.DataFrame(dict(zip(cols, r)))
    t["entry_time"] = D.idx[t.entry]
    t["exit_time"] = D.idx[t.exit]
    return t


def equity(t: pd.DataFrame, eq0=50_000.0, risk=0.005) -> pd.DataFrame:
    eq, peak, rows = eq0, eq0, []
    for r in t.itertuples():
        lots = max(0.01, math.floor(risk * eq / (r.R * 100) * 100) / 100)
        pnl = r.pnl_R * r.R * 100 * lots
        low = eq + min(r.mae_R * r.R * 100 * lots, pnl)
        ddi = (peak - low) / peak
        eq += pnl
        peak = max(peak, eq)
        rows.append((lots, pnl, eq, ddi))
    e = t.copy()
    e[["lots", "pnl", "equity", "dd_intra"]] = rows if rows else np.empty((0, 4))
    return e


def metrics(e: pd.DataFrame, trading_days: int) -> dict:
    if e.empty:
        return {"n": 0}
    p = e.pnl.to_numpy()
    w, l = p[p > 0], p[p <= 0]
    eqc = np.concatenate([[50_000.0], e["equity"].to_numpy()])
    pk = np.maximum.accumulate(eqc)
    dd = max(((pk - eqc) / pk).max(), e.dd_intra.max())
    r = e.pnl_R.to_numpy()
    y = e.entry_time.dt.year
    pfy = {int(k): float(p[(y == k).to_numpy()][p[(y == k).to_numpy()] > 0].sum() / max(-p[(y == k).to_numpy()][p[(y == k).to_numpy()] <= 0].sum(), 1e-9)) for k in sorted(y.unique())}
    return {"n": len(p), "per_day": len(p) / trading_days, "wr": len(w) / len(p), "pf": w.sum() / max(-l.sum(), 1e-9),
            "payoff": (w.mean() / -l.mean()) if len(w) and len(l) else np.nan, "net": p.sum(), "dd": dd,
            "t": r.mean() / (r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 2 else np.nan,
            "usd_day": p.sum() / trading_days, "avg_adds": e.adds.mean(), "pf_by_year": pfy}


def grid():
    out = [dict(name="base TP2R", tp=2.0, be=0.0, ts=0.0, td=0.0, add=0.0)]
    for be in (0.5, 1.0):
        for td in (1.0, 1.5):
            for add in (0.0, 1.0, 2.0, 5.0):
                out.append(dict(name=f"BE{be} trail{td} add{add or '—'}", tp=0.0, be=be, ts=1.0, td=td, add=add))
    return out
