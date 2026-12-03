"""Проверка гипотез H1–H8 на наборе «исследование» 2019–2026 (см. PREREGISTRATION_OWN1.md, разделы 4–5).

Уточнение, принятое ДО первого запуска: для H5, H6 и H7 действуют выходы из таблицы гипотез
(по времени / по гэпу), а не общая вилка; R нормируется на d = ATR(M5, 24).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src/data")
sys.path.insert(0, "src/team")
sys.path.insert(0, "research_own1")
from common import Market, summarize  # noqa: E402
from discovery import load_discovery, EVAL_START, EVAL_END  # noqa: E402
from news_calendar import events as news_events  # noqa: E402

CAP = 240
OUT = Path("reports/own1")
OUT.mkdir(parents=True, exist_ok=True)


def in_eval(mk, pos):
    t = mk.t[pos]
    return EVAL_START.value <= t < EVAL_END.value


def round_level_events(mk: Market, offset: float, step: float = 10.0):
    """Первое касание уровня сетки (step, offset) за 240 строк. Возвращает список (pos, approach, L)."""
    mh = pd.Series(mk.mh)
    ml = pd.Series(mk.ml)
    prevH = mh.rolling(240).max().shift(1).to_numpy()
    prevL = ml.rolling(240).min().shift(1).to_numpy()
    Lb = np.floor((prevH - offset) / step) * step + step + offset
    La = np.ceil((prevL - offset) / step) * step - step + offset
    below = (mk.mh >= Lb) & (mk.mo < Lb)
    above = (mk.ml <= La) & (mk.mo > La)
    ev = [(p, +1, Lb[p]) for p in np.flatnonzero(below)] + [(p, -1, La[p]) for p in np.flatnonzero(above)]
    return sorted(ev)


def h1_h2(mk: Market, offset: float):
    r1, r2 = [], []
    for p, appr, L in round_level_events(mk, offset):
        if not in_eval(mk, p):
            continue
        d = mk.atr_m5(p)
        # H1: отскок — лимит против подхода на уровне, исполнение только при проходе на $0.05
        side = -appr
        filled = mk.bh[p] >= L + 0.05 if side == -1 else mk.al[p] <= L - 0.05
        if filled:
            R, _, why, _ = mk.bracket(p, side, d, CAP, kind="lim", price=L)
            r1.append((mk.idx[p], R, why))
        # H2: пробой — первая минута, закрывшаяся за уровнем на $0.5, вход по рынку на следующей
        end = min(p + CAP, len(mk.t) - 1)
        seg = mk.mc[p:end]
        hit = seg >= L + 0.5 if appr == 1 else seg <= L - 0.5
        if hit.any():
            u = p + int(np.argmax(hit)) + 1
            if u < len(mk.t):
                R, _, why, _ = mk.bracket(u, appr, mk.atr_m5(u), CAP)
                r2.append((mk.idx[u], R, why))
    f = lambda r: pd.DataFrame(r, columns=["time", "R", "why"])
    return f(r1), f(r2)


def news_times_ns():
    e = news_events()
    return np.sort(e.time.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()), e


def week_starts(mk: Market):
    gap = np.diff(mk.t, prepend=mk.t[0] - 10**18)
    return mk.t[gap > 12 * 3600 * 10**9]


def h3(mk: Market, news_ns):
    mc = pd.Series(mk.mc)
    r5 = (mc - mc.shift(5))
    sig = r5.rolling(1440, min_periods=720).std().shift(1)
    cand = np.flatnonzero((r5.abs() >= 4 * sig).to_numpy())
    ws = week_starts(mk)
    out, last = [], None
    H = 3600 * 10**9
    for p in cand:
        t = mk.t[p]
        if (last is not None and t - last < H) or not in_eval(mk, p) or p + 1 >= len(mk.t):
            continue
        k = np.searchsorted(news_ns, t)
        near = min(abs(t - news_ns[k - 1]) if k > 0 else 2**62, abs(news_ns[k] - t) if k < len(news_ns) else 2**62)
        j = np.searchsorted(ws, t, side="right") - 1
        if near <= H or (j >= 0 and t - ws[j] < H):
            continue
        last = t
        side = -int(np.sign(r5.iat[p]))
        R, _, why, _ = mk.bracket(p + 1, side, mk.atr_m5(p + 1), CAP)
        out.append((mk.idx[p + 1], R, why))
    return pd.DataFrame(out, columns=["time", "R", "why"])


def h4(mk: Market, news_df):
    out = []
    M = 60 * 10**9
    for _, e in news_df.iterrows():
        t0 = e.time.tz_convert("UTC").value
        p0 = mk.pos_at(t0)
        if p0 <= 0 or p0 >= len(mk.t) or mk.t[p0] != t0 or not in_eval(mk, p0):
            continue
        p4 = mk.pos_at(t0 + 4 * M)
        p6 = mk.pos_at(t0 + 6 * M)
        if p6 >= len(mk.t) or mk.t[p4] != t0 + 4 * M:
            continue
        move = mk.mc[p4] - mk.mc[p0 - 1]
        if move == 0:
            continue
        side = int(np.sign(move))
        R, _, why, _ = mk.bracket(p6, side, mk.atr_m5(p6), CAP)
        out.append((mk.idx[p6], R, why, e.event))
    return pd.DataFrame(out, columns=["time", "R", "why", "event"])


def timed(mk: Market, hh_in, mm_in, hh_out, mm_out, side, tz="UTC"):
    """Сделки по времени: вход в hh_in:mm_in, выход в hh_out:mm_out (локальное время tz), каждый будний день."""
    days = pd.date_range(EVAL_START.tz_convert(None).normalize(), EVAL_END.tz_convert(None).normalize(), freq="B")
    out = []
    for d in days:
        ti = pd.Timestamp(d.date()).replace(hour=hh_in, minute=mm_in).tz_localize(tz).tz_convert("UTC").value
        to = pd.Timestamp(d.date()).replace(hour=hh_out, minute=mm_out).tz_localize(tz).tz_convert("UTC").value
        pi = mk.pos_at(ti)
        if pi >= len(mk.t) or mk.t[pi] != ti:
            continue
        R, _, why, _ = mk.bracket(pi, side, mk.atr_m5(pi), (to - ti) // (60 * 10**9), use_bracket=False)
        out.append((mk.idx[pi], R, why))
    return pd.DataFrame(out, columns=["time", "R", "why"])


def h6(mk: Market):
    out = []
    days = pd.date_range(EVAL_START.tz_convert(None).normalize(), EVAL_END.tz_convert(None).normalize(), freq="B")
    for d in days:
        for hh, mm in [(10, 30), (15, 0)]:
            fx = pd.Timestamp(d.date()).replace(hour=hh, minute=mm).tz_localize("Europe/London").tz_convert("UTC").value
            pf = mk.pos_at(fx)
            pp = mk.pos_at(fx - 30 * 60 * 10**9)
            pe = mk.pos_at(fx + 60 * 10**9)
            if pe >= len(mk.t) or mk.t[pf] != fx or mk.t[pp] != fx - 30 * 60 * 10**9 or mk.t[pe] != fx + 60 * 10**9:
                continue
            rpre = mk.mo[pf] - mk.mo[pp]
            if rpre == 0:
                continue
            side = -int(np.sign(rpre))
            R, _, why, _ = mk.bracket(pe, side, mk.atr_m5(pe), 60, use_bracket=False)
            out.append((mk.idx[pe], R, why))
    return pd.DataFrame(out, columns=["time", "R", "why"])


def h7(mk: Market):
    mid = pd.DataFrame({"h": mk.mh, "l": mk.ml, "c": mk.mc}, index=mk.idx)
    dd = mid.resample("1D").agg({"h": "max", "l": "min", "c": "last"}).dropna()
    pc = dd.c.shift(1)
    tr = np.maximum(dd.h - dd.l, np.maximum((dd.h - pc).abs(), (dd.l - pc).abs()))
    atr_d = tr.rolling(14).mean()
    ws = week_starts(mk)
    out = []
    for t in ws:
        p = mk.pos_at(t)
        if p == 0 or not EVAL_START.value <= t < EVAL_END.value:
            continue
        fri = mk.mc[p - 1]
        gap = mk.mo[p] - fri
        day_prev = pd.Timestamp(mk.t[p - 1], tz="UTC").normalize()
        a = atr_d.asof(day_prev)
        if not np.isfinite(a) or abs(gap) < 0.3 * a:
            continue
        pe = p + 5
        if pe >= len(mk.t):
            continue
        side = -int(np.sign(gap))
        entry = mk.ao[pe] + 0.05 if side == 1 else mk.bo[pe] - 0.05
        dist = abs(fri - entry)
        if side * (fri - entry) <= 0:  # гэп уже закрылся до входа
            continue
        mon = pd.Timestamp(mk.t[pe], tz="UTC")
        tend = mon.normalize() + pd.Timedelta(hours=20)
        if mon.weekday() == 6:  # открытие в воскресенье вечером → понедельник
            tend += pd.Timedelta(days=1)
        cap = max(1, int((tend - mon).total_seconds() // 60))
        R, _, why, _ = mk.bracket(pe, side, dist, cap, tp=fri, sl=entry - side * dist)
        # нормируем на ATR(M5,24), как остальные гипотезы
        R = R * dist / mk.atr_m5(pe)
        out.append((mk.idx[pe], R, why))
    return pd.DataFrame(out, columns=["time", "R", "why"])


def h8(mk: Market, micro: pd.DataFrame):
    mi = micro.reindex(mk.idx)
    up = mi["up"].fillna(0).to_numpy()
    dn = mi["down"].fillna(0).to_numpy()
    cu = np.concatenate([[0], np.cumsum(up)])
    cd = np.concatenate([[0], np.cumsum(dn)])
    hours = np.flatnonzero((mk.idx.minute == 0))
    rows = []
    for p in hours:
        q = mk.pos_at(mk.t[p] - 3600 * 10**9)
        u, d_ = cu[p] - cu[q], cd[p] - cd[q]
        if u + d_ < 50:
            continue
        rows.append((p, (u - d_) / (u + d_)))
    df = pd.DataFrame(rows, columns=["p", "imb"])
    df["time"] = mk.idx[df.p]
    df = df.set_index("time")
    thr = df.imb.abs().rolling("30D", min_periods=200).quantile(0.9).shift(1)
    sel = df[(df.imb.abs() >= thr)]
    out = []
    for t, r in sel.iterrows():
        p = int(r.p)
        if not in_eval(mk, p):
            continue
        side = int(np.sign(r.imb))
        R, _, why, _ = mk.bracket(p, side, mk.atr_m5(p), CAP)
        out.append((mk.idx[p], R, why))
    return pd.DataFrame(out, columns=["time", "R", "why"])


def main():
    m1, micro = load_discovery("OWN1 hyp: проверка гипотез H1–H8")
    mk = Market(m1)
    news_ns, news_df = news_times_ns()
    res, store = [], {}

    def add(name, ev):
        store[name] = ev
        ev.to_csv(OUT / f"events_{name}.csv", index=False)
        s = summarize(name, ev)
        res.append(s)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)

    h1r, h2r = h1_h2(mk, 0.0)
    add("H1", h1r)
    add("H2", h2r)
    c1, c2 = [], []
    for off in (3.3, 6.7):
        a, b = h1_h2(mk, off)
        c1.append(a)
        c2.append(b)
    add("H1_control", pd.concat(c1, ignore_index=True))
    add("H2_control", pd.concat(c2, ignore_index=True))
    add("H3", h3(mk, news_ns))
    add("H4", h4(mk, news_df))
    add("H5a", timed(mk, 1, 0, 7, 0, +1))
    add("H5b", timed(mk, 13, 30, 20, 0, -1))
    add("H6", h6(mk))
    add("H7", h7(mk))
    add("H8", h8(mk, micro))
    for h in ("H1", "H2"):
        a, b = store[h].R.dropna(), store[h + "_control"].R.dropna()
        tdiff = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
        print(f"{h}: круглые − контроль = {a.mean() - b.mean():+.4f} R, t = {tdiff:.2f}")
        for r in res:
            if r["hyp"] == h:
                r["t_vs_control"] = tdiff
    df = pd.DataFrame(res)
    df.to_csv(OUT / "hypotheses.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
