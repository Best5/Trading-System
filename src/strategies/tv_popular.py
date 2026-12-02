"""Популярные индикаторы TradingView (https://www.tradingview.com/scripts/, 02.12.2026), перенесённые как
сигналы или признаки. «Объём» у XAUUSD CFD — число тиков за бар; «дельта» — тики вверх минус тики вниз
(настоящая поминутная микроструктура Exness, src/team/micro.py).
Все расчёты — только по закрытым барам и прошлому (k-NN — только по уже завершившимся событиям).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import indicators as ind

NY = "America/New_York"


def _frame(t, side, sl, tp, tag, **extra):
    df = pd.DataFrame({"time": t, "side": side, "sl": sl, "tp": tp, "tag": tag, **extra})
    return df[(df.sl > 0) & (df.tp > 0)].reset_index(drop=True)


def _bars(ctx, tf):
    """Бар + тиковый объём + дельта (если есть микроструктура)."""
    key = ("tvp_bars", tf)
    if key not in ctx._cache:
        f = ctx.tf(tf).copy()
        mi = getattr(ctx, "micro", None)
        if mi is not None:
            r = mi.resample(tf, label="right", closed="left")
            up, dn = r["up"].sum(), r["down"].sum()
            f["delta"] = (up - dn).reindex(f.index).fillna(0.0)
            f["vol"] = (up + dn).reindex(f.index).fillna(0.0)
        else:
            f["delta"] = 0.0
            f["vol"] = f["ticks"]
        ctx._cache[key] = f
    return ctx._cache[key]


# ------------------------------------------------------------------ Titpaud Barbed Wire
def barbed_wire(ctx, tf="1h", ext_len=20, mode="delta", pct=80, pct_win=100, wick_min=0.5, reclaim=3, rr=2.0,
                sl_buf_atr=0.1):
    """Новый экстремум 20 баров при давлении в обратную сторону (дельта ≥ 80-го перцентиля или нижняя тень ≥ 50%)
    → «отметка»; вход, если за 3 бара закрытие возвращается за пробитый уровень без нового экстремума.
    Стоп за экстремумом, цель rr (в оригинале цели нет — это «зона внимания»)."""
    f = _bars(ctx, tf)
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = ind.atr(f, 14).to_numpy()
    rng = np.maximum(h - l, 1e-9)
    ratio = (f.delta / f.vol.replace(0, np.nan)).fillna(0).to_numpy()
    q_l = pd.Series(ratio).shift(1).rolling(pct_win).quantile(pct / 100).to_numpy()
    q_s = pd.Series(-ratio).shift(1).rolling(pct_win).quantile(pct / 100).to_numpy()
    hunted_l = pd.Series(l).rolling(ext_len).min().shift(1).to_numpy()
    hunted_h = pd.Series(h).rolling(ext_len).max().shift(1).to_numpy()
    lw = (np.minimum(o, c) - l) / rng
    uw = (h - np.maximum(o, c)) / rng
    rows = []
    mark = {1: None, -1: None}   # [уровень, экстремум, баров осталось]
    for i in range(len(f)):
        if l[i] < hunted_l[i]:
            press = ratio[i] >= q_l[i] if mode == "delta" else lw[i] >= wick_min
            if press:
                mark[1] = [hunted_l[i], l[i], reclaim]
        if h[i] > hunted_h[i]:
            press = -ratio[i] >= q_s[i] if mode == "delta" else uw[i] >= wick_min
            if press:
                mark[-1] = [hunted_h[i], h[i], reclaim]
        for side in (1, -1):
            m = mark[side]
            if m is None:
                continue
            if (side > 0 and l[i] < m[1] and i > 0 and m[2] < reclaim) or (side < 0 and h[i] > m[1] and m[2] < reclaim):
                mark[side] = None; continue   # новый экстремум — отметка сгорает
            back = c[i] > m[0] if side > 0 else c[i] < m[0]
            if back and m[2] < reclaim:
                sl = (c[i] - m[1] if side > 0 else m[1] - c[i]) + sl_buf_atr * atr[i]
                rows.append({"time": f.index[i], "side": side, "sl": sl, "tp": sl * rr, "tag": "tv_barbed_wire"})
                mark[side] = None; continue
            m[2] -= 1
            if m[2] < 0:
                mark[side] = None
    df = pd.DataFrame(rows)
    return df[df.sl > 0].reset_index(drop=True) if len(df) else df


# ------------------------------------------------------------------ PhenLabs VWAP Band Exhaustion
def vwap_exhaustion(ctx, tf="15min", outer=2.0, inner=1.0, max_adx=32.0, vol_mult=1.15, wick_min=0.28, arm_bars=6,
                    sl_buf=0.25, min_rr=0.6, min_bars=8, target="vwap"):
    """Сессионный VWAP (тиковый объём): касание −2σ с истощением (объём ≥1.15×, тень ≥0.28 или бычья свеча),
    ADX ≤ 32 → «взведено» до 6 баров; закрытие обратно выше −2σ → покупка. Стоп под минимумом −0.25 ATR,
    TP1 = −1σ (половина, затем безубыток), TP2 = VWAP."""
    f = _bars(ctx, tf)
    src = (f.high + f.low + f.close) / 3
    v = f.vol.where(f.vol > 0, 1.0)
    day = (f.index - pd.Timedelta(tf)).normalize()
    g = pd.DataFrame({"pv": src * v, "v": v, "p2v": src * src * v, "one": 1}).groupby(day).cumsum()
    vw = g.pv / g.v
    sd = np.sqrt((g.p2v / g.v - vw * vw).clip(lower=0))
    n_in = g.one
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = ind.atr(f, 14).to_numpy()
    adx = ind.adx(f).to_numpy()
    vavg = v.rolling(20).mean().to_numpy()
    rng = np.maximum(h - l, 1e-9)
    lw = (np.minimum(o, c) - l) / rng
    uw = (h - np.maximum(o, c)) / rng
    VW, SD, N = vw.to_numpy(), sd.to_numpy(), n_in.to_numpy()
    rows = []
    arm = {1: None, -1: None}
    for i in range(len(f)):
        if N[i] < min_bars or not SD[i] > 0 or not atr[i] > 0:
            arm = {1: None, -1: None}; continue
        dn2, up2 = VW[i] - outer * SD[i], VW[i] + outer * SD[i]
        ok = adx[i] <= max_adx
        vs = v.iat[i] >= vavg[i] * vol_mult
        if ok and l[i] <= dn2 and (vs or lw[i] >= wick_min or c[i] > o[i]):
            arm[1] = [l[i] if arm[1] is None else min(arm[1][0], l[i]), 0]
        if ok and h[i] >= up2 and (vs or uw[i] >= wick_min or c[i] < o[i]):
            arm[-1] = [h[i] if arm[-1] is None else max(arm[-1][0], h[i]), 0]
        for side in (1, -1):
            a = arm[side]
            if a is None:
                continue
            a[1] += 1
            back = c[i] > dn2 if side > 0 else c[i] < up2
            if back and a[1] > 0:
                stop = a[0] - sl_buf * atr[i] if side > 0 else a[0] + sl_buf * atr[i]
                sl = abs(c[i] - stop)
                t1 = abs((VW[i] - side * inner * SD[i]) - c[i])
                t2 = abs(VW[i] - c[i])
                if sl > 0 and t1 / sl >= min_rr and (VW[i] - c[i]) * side > 0:
                    row = {"time": f.index[i], "side": side, "sl": sl, "tp": t2 if target == "vwap" else t1,
                           "tag": "tv_vwap_exh"}
                    if target == "vwap" and 0 < t1 < t2:
                        row.update(tp1_r=t1 / sl, tp1_frac=0.5, be_after_tp1=True)
                    rows.append(row)
                arm[side] = None
            elif a[1] >= arm_bars:
                arm[side] = None
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ JPT High Volume Rejection
def hv_rejection(ctx, tf="1h", vol_mult=1.5, wick_ratio=2.0, close_pos=0.6, rr=2.0, sl_buf_atr=0.1):
    """Свеча с высоким объёмом (≥1.5× SMA20) и тенью отказа ≥ 2× тела, закрытие в верхних 40% → зона спроса;
    вход на закрытии, стоп под тенью, цель rr (зеркально для предложения)."""
    f = _bars(ctx, tf)
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    v = f.vol.to_numpy()
    va = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    atr = ind.atr(f, 14).to_numpy()
    rng = np.maximum(h - l, 1e-9)
    body = np.maximum(np.abs(c - o), 0.01)
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    hv = v >= va * vol_mult
    bull = hv & (lw >= body * wick_ratio) & ((c - l) / rng >= close_pos)
    bear = hv & (uw >= body * wick_ratio) & ((h - c) / rng >= close_pos)
    idx = np.flatnonzero(bull | bear)
    side = np.where(bull[idx], 1, -1)
    sl = np.where(side > 0, c[idx] - l[idx], h[idx] - c[idx]) + sl_buf_atr * atr[idx]
    return _frame(f.index[idx], side, sl, sl * rr, "tv_hv_rejection")


# ------------------------------------------------------------------ EMA Trend Trade Planner
def ema_planner(ctx, tf="1h", fast=20, slow=50, trend=200, atr_mult=1.5, tp3=3.0):
    """Пересечение EMA20/EMA50 по направлению EMA200 → вход; стоп 1.5 ATR; TP1 1R (затем безубыток), TP3 3R."""
    f = ctx.tf(tf)
    c = f.close
    ef, es, et = ind.ema(c, fast), ind.ema(c, slow), ind.ema(c, trend)
    up = (ef > es) & (ef.shift(1) <= es.shift(1)) & (c > et)
    dn = (ef < es) & (ef.shift(1) >= es.shift(1)) & (c < et)
    atr = ind.atr(f, 14)
    mk = (up | dn).to_numpy()
    sl = (atr * atr_mult)[mk].to_numpy()
    df = _frame(f.index[mk], np.where(up.to_numpy()[mk], 1, -1), sl, sl * tp3, "tv_ema_planner")
    df["tp1_r"], df["tp1_frac"], df["be_after_tp1"] = 1.0, 1 / 3, True
    return df


# ------------------------------------------------------------------ RC Tools KAMA
def kama(close: pd.Series, n=10, fast=2, slow=30):
    ch = (close - close.shift(n)).abs()
    vol = close.diff().abs().rolling(n).sum()
    er = (ch / vol).fillna(0)
    sc = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
    out = np.full(len(close), np.nan)
    cv, scv = close.to_numpy(), sc.to_numpy()
    for i in range(n, len(close)):
        out[i] = cv[i] if np.isnan(out[i - 1]) else out[i - 1] + scv[i] * (cv[i] - out[i - 1])
    return pd.Series(out, index=close.index), er


def kama_turn(ctx, tf="1h", n=10, flat_atr=0.05, sl_atr=2.0, cap_min=10 * 1440):
    """Разворот KAMA (наклон меняет знак сильнее порога плоскости) → вход; выход на обратном развороте; стоп 2 ATR."""
    f = ctx.tf(tf)
    k, er = kama(f.close, n)
    atr = ind.atr(f, 14)
    slope = k.diff()
    d = np.where(slope > flat_atr * atr, 1, np.where(slope < -flat_atr * atr, -1, 0))
    d = pd.Series(d, index=f.index).replace(0, np.nan).ffill()
    turn = d.ne(d.shift(1)) & d.notna() & d.shift(1).notna()
    t = f.index[turn.to_numpy()]
    s = d[turn].to_numpy().astype(int)
    sl = (atr * sl_atr)[turn].to_numpy()
    tv = t.as_unit("ns").asi8
    mm = np.r_[np.diff(tv) // 60_000_000_000, cap_min].clip(1, cap_min)
    return _frame(t, s, sl, np.full(len(t), 1e6), "tv_kama", max_min=mm)


# ------------------------------------------------------------------ LunqFX Renko
def renko_reversal(ctx, tf="15min", brick_atr=1.0, atr_tf="1h", rr=2.0, min_run=3):
    """Кирпичи Ренко размером ATR(H1) по закрытиям; разворот на 2 кирпича после серии ≥ min_run → вход по новому
    направлению; стоп = 2 кирпича, цель rr."""
    f = ctx.tf(tf)
    c = f.close.to_numpy()
    box = ctx.asof(ctx.tf(atr_tf)["atr14"], f.index) * brick_atr
    base, dirn, run = np.nan, 0, 0
    rows = []
    for i in range(len(c)):
        b = box[i]
        if not np.isfinite(b) or b <= 0:
            continue
        if np.isnan(base):
            base = c[i]; continue
        if dirn >= 0 and c[i] >= base + b:
            k = int((c[i] - base) // b); base += k * b; run = run + k if dirn == 1 else k; dirn = 1
        elif dirn <= 0 and c[i] <= base - b:
            k = int((base - c[i]) // b); base -= k * b; run = run + k if dirn == -1 else k; dirn = -1
        elif dirn == 1 and c[i] <= base - 2 * b:
            if run >= min_run:
                rows.append({"time": f.index[i], "side": -1, "sl": 2 * b, "tp": 2 * b * rr})
            k = int((base - c[i]) // b); base -= k * b; dirn, run = -1, k - 1
        elif dirn == -1 and c[i] >= base + 2 * b:
            if run >= min_run:
                rows.append({"time": f.index[i], "side": 1, "sl": 2 * b, "tp": 2 * b * rr})
            k = int((c[i] - base) // b); base += k * b; dirn, run = 1, k - 1
    df = pd.DataFrame(rows)
    return _frame(df.time, df.side, df.sl, df.tp, "tv_renko") if len(df) else df


# ------------------------------------------------------------------ Almazov Bayesian First Passage
def bayes_first_passage(ctx, tf="15min", look=6, min_sigma=1.0, tp_atr=1.5, sl_atr=1.0, horizon=32,
                        k_near=60, min_hist=150, min_ev=0.15, min_lead=0.1, prior=2.0):
    """Импульс за 6 баров (лог-доходность ≥ 1σ) → среди ПРОШЛЫХ похожих импульсов (ближайшие по Δ/σ, только
    завершившиеся) оценивается вероятность «цель раньше стопа» для покупки и продажи (бета-априорное 2:2);
    сигнал, если ожидаемый R ≥ min_ev и лучше другой стороны на min_lead."""
    f = ctx.tf(tf)
    c = f.close.to_numpy()
    h, l = f.high.to_numpy(), f.low.to_numpy()
    atr = ind.atr(f, 14).to_numpy()
    lr = np.log(c)
    d6 = lr - np.r_[np.full(look, np.nan), lr[:-look]]
    sig = pd.Series(np.r_[np.nan, np.diff(lr)]).rolling(500, min_periods=100).std().to_numpy() * np.sqrt(look)
    z = d6 / sig
    ev_idx = np.flatnonzero(np.abs(z) >= min_sigma)
    # исход каждого события для покупки (1 = цель раньше стопа) — известен только после завершения
    outc_l = np.full(len(c), np.nan)
    outc_s = np.full(len(c), np.nan)
    done_at = np.full(len(c), np.iinfo(np.int64).max)
    for i in ev_idx:
        if not np.isfinite(atr[i]):
            continue
        tpL, slL = c[i] + tp_atr * atr[i], c[i] - sl_atr * atr[i]
        tpS, slS = c[i] - tp_atr * atr[i], c[i] + sl_atr * atr[i]
        rl = rs = np.nan
        end = min(len(c), i + 1 + horizon)
        for j in range(i + 1, end):
            if np.isnan(rl):
                if l[j] <= slL: rl = 0
                elif h[j] >= tpL: rl = 1
            if np.isnan(rs):
                if h[j] >= slS: rs = 0
                elif l[j] <= tpS: rs = 1
            if not np.isnan(rl) and not np.isnan(rs):
                done_at[i] = j; break
        else:
            done_at[i] = end - 1
        outc_l[i] = 0 if np.isnan(rl) else rl
        outc_s[i] = 0 if np.isnan(rs) else rs
    rows = []
    zz = z[ev_idx]
    for n_, i in enumerate(ev_idx):
        if not np.isfinite(z[i]) or not np.isfinite(atr[i]):
            continue
        past = ev_idx[:n_]
        past = past[done_at[past] < i]
        if len(past) < min_hist:
            continue
        near = past[np.argsort(np.abs(z[past] - z[i]))[:k_near]]
        pl = (np.nansum(outc_l[near]) + prior) / (len(near) + 2 * prior)
        ps = (np.nansum(outc_s[near]) + prior) / (len(near) + 2 * prior)
        R = tp_atr / sl_atr
        evl, evs = pl * R - (1 - pl), ps * R - (1 - ps)
        if evl >= min_ev and evl - evs >= min_lead:
            side = 1
        elif evs >= min_ev and evs - evl >= min_lead:
            side = -1
        else:
            continue
        rows.append({"time": f.index[i], "side": side, "sl": sl_atr * atr[i], "tp": tp_atr * atr[i],
                     "max_min": horizon * int(pd.Timedelta(tf).total_seconds() // 60), "ev": max(evl, evs)})
    df = pd.DataFrame(rows)
    return _frame(df.time, df.side, df.sl, df.tp, "tv_bayes_fp", max_min=df.max_min, ev=df.ev) if len(df) else df


# ------------------------------------------------------------------ GBB Ghost Days
def ghost_days(ctx, at_hour=13, k=12, min_agree=0.75, min_days=120, sl_atr=1.0, rr=1.5):
    """Путь цены сегодня с открытия дня (UTC) до at_hour по часам, нормированный на ATR, сравнивается с ПРОШЛЫМИ
    днями (евклидово расстояние); 12 ближайших дней показывают, что было дальше до конца дня. Если ≥75% из них
    закрылись в одну сторону — вход в эту сторону в at_hour; стоп 1 ATR(H1), цель rr, закрытие в конце дня."""
    h1 = ctx.tf("1h")
    atr = h1["atr14"]
    day = (h1.index - pd.Timedelta(hours=1)).normalize()
    hr = (h1.index - pd.Timedelta(hours=1)).hour
    df = pd.DataFrame({"c": h1.close.to_numpy(), "o": h1.open.to_numpy(), "atr": atr.to_numpy(), "day": day, "hr": hr})
    paths, fwd, times, atrs = [], [], [], []
    for d, g in df.groupby("day"):
        g = g.set_index("hr")
        if d.weekday() >= 5 or not set(range(1, at_hour + 1)).issubset(g.index) or 20 not in g.index:
            continue
        a = g.atr.get(at_hour, np.nan)
        if not np.isfinite(a) or a <= 0:
            continue
        o0 = g.o.iloc[0]
        paths.append((g.c.loc[1:at_hour].to_numpy() - o0) / a)
        fwd.append(np.sign(g.c.loc[20] - g.c.loc[at_hour]))
        times.append(d + pd.Timedelta(hours=at_hour + 1))   # закрытие бара at_hour
        atrs.append(a)
    P, F = np.array(paths), np.array(fwd)
    rows = []
    for i in range(min_days, len(P)):
        dist = np.sqrt(((P[:i] - P[i]) ** 2).sum(axis=1))
        nn = np.argsort(dist)[:k]
        up = (F[nn] > 0).mean()
        side = 1 if up >= min_agree else (-1 if 1 - up >= min_agree else 0)
        if side:
            rows.append({"time": times[i], "side": side, "sl": sl_atr * atrs[i], "tp": sl_atr * atrs[i] * rr})
    d_ = pd.DataFrame(rows)
    return _frame(d_.time, d_.side, d_.sl, d_.tp, "tv_ghost_days") if len(d_) else d_


# ------------------------------------------------------------------ признаки для фильтра босса
def env_score(ctx, tf="1h") -> pd.DataFrame:
    """Trade Environment Filter (Uncle_the_shooter): доля из 14 условий, согласных с покупкой (−1…+1 → по стороне).
    Условия: цена vs EMA200, порядок EMA20/50/100, H4 vs EMA50, Supertrend, Parabolic SAR→EMA-прокси,
    структура HH/HL, RSI vs 50, MACD-гистограмма, +DI/−DI, цена vs VWAP, ADX>20, Choppiness<61.8,
    нет сжатия, ATR ≥ 0.8×средней."""
    f = _bars(ctx, tf)
    c, h, l = f.close, f.high, f.low
    e200, e20, e50, e100 = (ind.ema(c, n) for n in (200, 20, 50, 100))
    h4 = ctx.tf("4h")
    h4dir = pd.Series(ctx.asof(np.sign(h4.close - ind.ema(h4.close, 50)), f.index), index=f.index)
    st = ind.supertrend(f, 10, 3.0)
    rsi = ind.rsi(c, 14)
    m, s_ = ind.macd(c)
    atr = ind.atr(f, 14)
    up_m, dn_m = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=f.index).ewm(alpha=1 / 14).mean()
    mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=f.index).ewm(alpha=1 / 14).mean()
    adx = ind.adx(f)
    chop = 100 * np.log10(atr.rolling(14).sum() / (h.rolling(14).max() - l.rolling(14).min())) / np.log10(14)
    lb, _, ub = ind.bollinger(c, 20, 2.0)
    kl, _, ku = ind.keltner(f, 20, 1.5)
    squeeze = (ub < ku) & (lb > kl)
    day = (f.index - pd.Timedelta(tf)).normalize()
    v = f.vol.where(f.vol > 0, 1)
    vw = ((c * v).groupby(day).cumsum() / v.groupby(day).cumsum())
    hh = (h.rolling(10).max() > h.rolling(10).max().shift(10)) & (l.rolling(10).min() > l.rolling(10).min().shift(10))
    ll = (h.rolling(10).max() < h.rolling(10).max().shift(10)) & (l.rolling(10).min() < l.rolling(10).min().shift(10))
    dirs = [np.sign(c - e200), np.where((e20 > e50) & (e50 > e100), 1, np.where((e20 < e50) & (e50 < e100), -1, 0)),
            h4dir, st, np.sign(c - e50), np.where(hh, 1, np.where(ll, -1, 0)), np.sign(rsi - 50), np.sign(m - s_),
            np.sign(pdm - mdm), np.sign(c - vw)]
    direction = sum(pd.Series(np.asarray(d, float), index=f.index).fillna(0) for d in dirs) / len(dirs)
    quality = ((adx > 20).astype(int) + (chop < 61.8).astype(int) + (~squeeze).astype(int)
               + (atr >= 0.8 * atr.rolling(50).mean()).astype(int)) / 4
    _, er = kama(c, 10)
    vwz = (c - vw) / atr
    return pd.DataFrame({"env_dir": direction, "env_quality": quality, "kama_er": er, "chop": chop,
                         "vwap_z": vwz}, index=f.index)


REGISTRY = {"barbed_wire": barbed_wire, "vwap_exhaustion": vwap_exhaustion, "hv_rejection": hv_rejection,
            "ema_planner": ema_planner, "kama_turn": kama_turn, "renko_reversal": renko_reversal,
            "bayes_first_passage": bayes_first_passage, "ghost_days": ghost_days}

SOURCES = {
    "barbed_wire": "https://www.tradingview.com/script/AINhiAmd/",
    "vwap_exhaustion": "https://www.tradingview.com/script/TLJoQF2M-VWAP-Band-Exhaustion-Reversal-Signals-PhenLabs/",
    "hv_rejection": "https://www.tradingview.com/script/RDxYpzyQ-High-Volume-Rejection-D-S-Zones-JPT/",
    "ema_planner": "https://www.tradingview.com/script/gAtQOVRu-EMA-Trend-Trade-Planner/",
    "kama_turn": "https://www.tradingview.com/script/2WGDeOz2-Kaufman-Adaptive-Moving-Average-RC-Tools/",
    "renko_reversal": "https://www.tradingview.com/script/vZwpgyEu-Renko-Bricks-Overlay-Trend-Run-Reversal-Stats-LunqFX/",
    "bayes_first_passage": "https://www.tradingview.com/script/ztvWKvYS-almazov-trade-bayesian-first-passage/",
    "ghost_days": "https://www.tradingview.com/script/yh35tK18-Ghost-Days-GBB/",
    "env_score": "https://www.tradingview.com/script/D2zNPQU9-Trade-Environment-Filter/",
}
