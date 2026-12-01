"""Стратегии «Smart Money» с TradingView, перенесённые с исходного кода Pine (открытые скрипты).

Список: https://www.tradingview.com/scripts/search/smart%20money/?script_type=strategies (страница 1, 02.12.2026)
Каждая функция повторяет логику входа/выхода оригинала; отличия, вызванные устройством движка,
отмечены в описании («приближение»). Сигнал — по закрытию бара, вход на следующей минуте.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import indicators as ind

NY = "America/New_York"
BIG = 10**7


def _pivots(h, l, n):
    """Pine ta.pivothigh/pivotlow(n, n): значение появляется на баре k+n (подтверждение)."""
    N = len(h)
    ph = np.full(N, np.nan)
    pl = np.full(N, np.nan)
    for k in range(n, N - n):
        win_h = h[k - n:k + n + 1]
        if h[k] == win_h.max() and (h[k] > h[k - n:k]).all():
            ph[k + n] = h[k]
        win_l = l[k - n:k + n + 1]
        if l[k] == win_l.min() and (l[k] < l[k - n:k]).all():
            pl[k + n] = l[k]
    return ph, pl


def _until_opposite(times: pd.DatetimeIndex, sides: np.ndarray, cap_min: int) -> np.ndarray:
    """Минут до следующего сигнала противоположного направления (переворот позиции)."""
    out = np.full(len(times), cap_min, dtype=np.int64)
    nxt_t = None
    nxt_side = 0
    tv = times.as_unit("ns").asi8
    # идём с конца: для каждой стороны помним ближайший будущий сигнал
    last = {1: None, -1: None}
    for i in range(len(times) - 1, -1, -1):
        opp = last[-sides[i]]
        if opp is not None:
            out[i] = min(cap_min, max(1, int((opp - tv[i]) // 60_000_000_000)))
        last[sides[i]] = tv[i]
    return out


def _frame(times, side, sl, tp, tag, **extra):
    df = pd.DataFrame({"time": times, "side": side, "sl": sl, "tp": tp, "tag": tag, **extra})
    return df[(df.sl > 0) & (df.tp > 0)].reset_index(drop=True)


# ---------------------------------------------------------------- 1. Smart Money Pivot / Uncle Sam
def pivot_bos(ctx, tf="15min", period=20, sl_pct=1.0, tp_pct=1.5, ma_len=None, cap_min=7 * 1440):
    """Jason Kasei «Smart Money Pivot» и UncleSamTrading «Smart Money Concept» (одинаковое ядро):
    тень пробивает последний подтверждённый пивот (period/period) → вход по закрытию; SL/TP в % от цены;
    противоположный сигнал переворачивает позицию. ma_len — опциональный фильтр SMA (Uncle Sam, по умолчанию выкл.)."""
    f = ctx.tf(tf)
    h, l, c = f.high.to_numpy(), f.low.to_numpy(), f.close.to_numpy()
    ph, pl = _pivots(h, l, period)
    ma = ind.sma(f.close, ma_len).to_numpy() if ma_len else None
    up_lvl = dn_lvl = np.nan
    up_act = dn_act = False
    sig_i, sig_s = [], []
    for i in range(len(f)):
        if not np.isnan(ph[i]) and ph[i] != up_lvl:
            up_lvl, up_act = ph[i], True
        if not np.isnan(pl[i]) and pl[i] != dn_lvl:
            dn_lvl, dn_act = pl[i], True
        if up_act and h[i] > up_lvl:
            up_act = False
            if ma is None or c[i] > ma[i]:
                sig_i.append(i); sig_s.append(1)
        if dn_act and l[i] < dn_lvl:
            dn_act = False
            if ma is None or c[i] < ma[i]:
                sig_i.append(i); sig_s.append(-1)
    t = f.index[sig_i]
    s = np.array(sig_s)
    cl = c[sig_i]
    return _frame(t, s, cl * sl_pct / 100, cl * tp_pct / 100, "tv_pivot_bos",
                  max_min=_until_opposite(t, s, cap_min))


# ---------------------------------------------------------------- 2. TrendSync Pro (SMC)
def trendsync(ctx, tf="15min", period=20, htf="1h", sl_pct=1.0, tp_pct=5.0, cap_min=7 * 1440):
    """shubham_singh_1927 «TrendSync Pro»: уровень = последний пивот; long — закрытие пересекает уровень вверх,
    последний пивот был минимумом и закрытие H1 выше предыдущего; выход — обратное пересечение уровня."""
    f = ctx.tf(tf)
    h, l, c = f.high.to_numpy(), f.low.to_numpy(), f.close.to_numpy()
    ph, pl = _pivots(h, l, period)
    hc = ctx.tf(htf).close
    htf_dir = ctx.asof(np.sign(hc.diff()), f.index)   # последний закрытый бар H1
    tv = np.full(len(f), np.nan)
    up = np.zeros(len(f), bool)
    lvl, d = np.nan, False
    for i in range(len(f)):
        if not np.isnan(ph[i]):
            lvl, d = ph[i], False
        if not np.isnan(pl[i]):
            lvl, d = pl[i], True
        tv[i], up[i] = lvl, d
    prev_c = np.r_[np.nan, c[:-1]]
    prev_tv = np.r_[np.nan, tv[:-1]]
    x_up = (c > tv) & (prev_c <= prev_tv)
    x_dn = (c < tv) & (prev_c >= prev_tv)
    long_ = x_up & (htf_dir > 0) & up
    short = x_dn & (htf_dir < 0) & ~up
    idx = np.flatnonzero(long_ | short)
    side = np.where(long_[idx], 1, -1)
    # выход: ближайшее обратное пересечение после входа
    tvals = f.index.as_unit("ns").asi8
    up_t, dn_t = tvals[x_up], tvals[x_dn]
    mm = []
    for i, s in zip(idx, side):
        arr = dn_t if s > 0 else up_t
        k = np.searchsorted(arr, tvals[i], side="right")
        mm.append(min(cap_min, int((arr[k] - tvals[i]) // 60_000_000_000)) if k < len(arr) else cap_min)
    cl = c[idx]
    return _frame(f.index[idx], side, cl * sl_pct / 100, cl * tp_pct / 100, "tv_trendsync", max_min=np.array(mm))


# ---------------------------------------------------------------- 3. 16. SMC Strategy (Free990)
def smc16(ctx, tf="15min", swing=8, sma_len=50, sl_pct=2.0, cap_min=7 * 1440):
    """Зоны премиум/дисконт: свинг-максимум/минимум обновляется, когда текущий бар — экстремум 8 баров.
    Покупка: закрытие между минимумом и серединой и выше SMA50; продажа — зеркально. Всегда в рынке
    (переворот), стоп 2%. Приближение: после стопа повторный вход не моделируется до смены сигнала."""
    f = ctx.tf(tf)
    h, l, c = f.high, f.low, f.close
    sh = h.where(h == h.rolling(swing).max()).ffill()
    sl_ = l.where(l == l.rolling(swing).min()).ffill()
    eq = (sh + sl_) / 2
    sma = ind.sma(c, sma_len)
    buy = ((c < eq) & (c > sl_) & (c > sma)).to_numpy()
    sell = ((c > eq) & (c < sh) & (c < sma)).to_numpy()
    pos, idx, side = 0, [], []
    for i in range(len(f)):
        if buy[i] and pos != 1:
            pos = 1; idx.append(i); side.append(1)
        elif sell[i] and pos != -1:
            pos = -1; idx.append(i); side.append(-1)
    t = f.index[idx]
    s = np.array(side)
    cl = c.to_numpy()[idx]
    return _frame(t, s, cl * sl_pct / 100, np.full(len(idx), 1e6), "tv_smc16", max_min=_until_opposite(t, s, cap_min))


# ---------------------------------------------------------------- 4. Gold Prime / Gold Sniper (bobd01003)
def gold_prime(ctx, tf="5min", liq_lookback=30, liq_buffer=3, liq_rr=2.0, liq_sl_mult=0.5, liq_max_bars=20,
               rsi_len=14, rsi_os=40.0, rsi_ob=60.0, div_lb=10, rsi_rr=1.5, rsi_atr_mult=1.0, rsi_max_bars=15,
               use_liq=True, use_rsi=True):
    """XAU/USD M5: (а) снятие 30-барного экстремума (со сдвигом 3) и возврат внутрь: SL за тенью + 0.5 глубины,
    TP 2R, не дольше 20 баров; (б) RSI-дивергенция: SL 1 ATR, TP 1.5 ATR, не дольше 15 баров.
    Сессия 08–20 UTC (принудительное закрытие — в конфигурации движка)."""
    f = ctx.tf(tf)
    m = int(tf.replace("min", ""))
    h, l, c = f.high, f.low, f.close
    rsi = ind.rsi(c, rsi_len)
    atr = ind.atr(f, rsi_len)
    run_hi = h.rolling(liq_lookback).max().shift(liq_buffer)
    run_lo = l.rolling(liq_lookback).min().shift(liq_buffer)
    bull = (l.shift(1) < run_lo) & (c > run_lo) & (c > c.shift(1))
    bear = (h.shift(1) > run_hi) & (c < run_hi) & (c < c.shift(1))
    out = []
    if use_liq:
        d_b = run_lo - l.shift(1)
        d_s = h.shift(1) - run_hi
        for mask, side, slp in ((bull & (d_b > 0), 1, c - (l.shift(1) - d_b * liq_sl_mult)),
                                (bear & (d_s > 0), -1, (h.shift(1) + d_s * liq_sl_mult) - c)):
            x = f[mask.fillna(False)]
            sd = slp[mask.fillna(False)].to_numpy()
            out.append(pd.DataFrame({"time": x.index, "side": side, "sl": sd, "tp": sd * liq_rr,
                                     "max_min": liq_max_bars * m, "tag": "tv_gold_prime_liq"}))
    if use_rsi:
        p_lo, r_lo = c.rolling(div_lb).min(), rsi.rolling(div_lb).min()
        p_hi, r_hi = c.rolling(div_lb).max(), rsi.rolling(div_lb).max()
        bdiv = (c < p_lo.shift(3)) & (rsi > r_lo.shift(3)) & (rsi < rsi_os)
        sdiv = (c > p_hi.shift(3)) & (rsi < r_hi.shift(3)) & (rsi > rsi_ob)
        for mask, side in ((bdiv, 1), (sdiv, -1)):
            mk = mask.fillna(False)
            sd = (atr * rsi_atr_mult)[mk].to_numpy()
            out.append(pd.DataFrame({"time": f.index[mk], "side": side, "sl": sd, "tp": sd * rsi_rr,
                                     "max_min": rsi_max_bars * m, "tag": "tv_gold_prime_rsi"}))
    df = pd.concat(out).sort_values("time", kind="stable")
    # в оригинале сначала проверяется снятие, потом дивергенция: на одном баре берём первый
    df = df.drop_duplicates("time", keep="first")
    return df[(df.sl > 0)].reset_index(drop=True)


# ---------------------------------------------------------------- 5. Liquidity Sweep Tracker (blitz_algo)
def liq_sweep_tracker(ctx, tf="15min", swing_len=7, max_swings=20, sweep_buf=0.15, confirm_bars=5,
                      stop_buf=0.1, max_stop_atr=5.0, fallback_atr=3.0, trail_atr=2.5, partial=0.5, cap_bars=200):
    """Снятие подтверждённого свинга на ≥0.15 ATR → закрытие обратно за уровнем в течение 5 баров → вход.
    Стоп за экстремумом снятия (+0.1 ATR × режим волатильности, не дальше 5 ATR); T2 — ближайший несломанный
    противоположный свинг (иначе 3 ATR); T1 — середина ближайшего незаполненного FVG (50% позиции).
    Приближение: трейлинг по структуре заменён ATR-трейлингом 2.5 (бэкстоп оригинала); выход по смене
    структуры и по времени не моделируются; переворот позиции не моделируется (одна позиция)."""
    f = ctx.tf(tf)
    m = int(pd.Timedelta(tf).total_seconds() // 60)
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = ind.atr(f, 14).to_numpy()
    regime = (pd.Series(atr) / pd.Series(atr).rolling(50).mean()).to_numpy()
    ph, pl = _pivots(h, l, swing_len)
    highs, lows = [], []         # [уровень, сломан]
    bull_fvg, bear_fvg = [], []  # [верх, низ, заполнен]
    pend = {1: None, -1: None}   # [уровень, экстремум, осталось баров]
    rows = []
    for i in range(2, len(f)):
        a = atr[i]
        if not np.isnan(ph[i]):
            highs.append([ph[i], False]); highs = highs[-max_swings:]
        if not np.isnan(pl[i]):
            lows.append([pl[i], False]); lows = lows[-max_swings:]
        if l[i] > h[i - 2]:
            bull_fvg.append([l[i], h[i - 2], False]); bull_fvg = bull_fvg[-20:]
        if h[i] < l[i - 2]:
            bear_fvg.append([l[i - 2], h[i], False]); bear_fvg = bear_fvg[-20:]
        for g in bull_fvg:
            if not g[2] and l[i] <= g[0]:
                g[2] = True
        for g in bear_fvg:
            if not g[2] and h[i] >= g[1]:
                g[2] = True
        if not np.isfinite(a) or not np.isfinite(regime[i]):
            continue
        if pend[-1] is None:
            for s in reversed(highs):
                if not s[1] and h[i] > s[0] + a * sweep_buf:
                    pend[-1] = [s[0], h[i], confirm_bars]; s[1] = True; break
        if pend[1] is None:
            for s in reversed(lows):
                if not s[1] and l[i] < s[0] - a * sweep_buf:
                    pend[1] = [s[0], l[i], confirm_bars]; s[1] = True; break
        rm = min(2.0, max(0.5, regime[i]))
        for side in (-1, 1):
            p = pend[side]
            if p is None:
                continue
            p[1] = max(p[1], h[i]) if side < 0 else min(p[1], l[i])
            inside = c[i] < p[0] if side < 0 else c[i] > p[0]
            if not inside:
                p[2] -= 1
                if p[2] <= 0:
                    pend[side] = None
                continue
            pend[side] = None
            if side < 0:
                stop = min(p[1] + a * stop_buf * rm, c[i] + a * max_stop_atr)
                t2 = max([s[0] for s in lows if not s[1] and s[0] < c[i]], default=c[i] - a * fallback_atr)
                mids = [(g[0] + g[1]) / 2 for g in bull_fvg + bear_fvg if not g[2]]
                t1c = [x for x in mids if t2 < x < c[i]]
                t1 = max(t1c) if t1c else t2
                sl_d, tp_d, tp1 = stop - c[i], c[i] - t2, c[i] - t1
            else:
                stop = max(p[1] - a * stop_buf * rm, c[i] - a * max_stop_atr)
                t2 = min([s[0] for s in highs if not s[1] and s[0] > c[i]], default=c[i] + a * fallback_atr)
                mids = [(g[0] + g[1]) / 2 for g in bull_fvg + bear_fvg if not g[2]]
                t1c = [x for x in mids if c[i] < x < t2]
                t1 = min(t1c) if t1c else t2
                sl_d, tp_d, tp1 = c[i] - stop, t2 - c[i], t1 - c[i]
            if sl_d <= 0 or tp_d <= 0:
                continue
            row = {"time": f.index[i], "side": side, "sl": sl_d, "tp": tp_d, "max_min": cap_bars * m,
                   "trail_start_r": 0.0, "trail_r": trail_atr * a / sl_d, "tag": "tv_liq_sweep"}
            if 0 < tp1 < tp_d:
                row.update(tp1_r=tp1 / sl_d, tp1_frac=partial, be_after_tp1=False)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. Silver Surfer (finnp17)
def _cisd_state(f: pd.DataFrame) -> np.ndarray:
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    st = np.zeros(len(f))
    bull_t = bear_t = np.nan
    state = 0
    for i in range(1, len(f)):
        inside = h[i] < h[i - 1] and l[i] > l[i - 1]
        if not np.isnan(bull_t) and c[i] > bull_t and c[i - 1] <= bull_t:
            state = 1
        if not np.isnan(bear_t) and c[i] < bear_t and c[i - 1] >= bear_t:
            state = -1
        if c[i] < o[i] and not inside:
            bull_t = o[i]
        if c[i] > o[i] and not inside:
            bear_t = o[i]
        st[i] = state
    return st


def silver_surfer(ctx, tf="15min", htf="1h", rr=1.5, sl_atr=1.5, use_bos=False):
    """CISD-состояние на M15 и H1 совпадает + FVG на текущем баре → вход; SL 1.5 ATR, TP 1.5R.
    Приближение: в оригинале стоп/цель пересчитываются от каждого закрытия (плывут); здесь фиксированы от входа."""
    f = ctx.tf(tf)
    st_l = _cisd_state(f)
    st_h = ctx.asof(pd.Series(_cisd_state(ctx.tf(htf)), index=ctx.tf(htf).index), f.index)
    h, l = f.high, f.low
    fvg_b = (l > h.shift(2)).to_numpy()
    fvg_s = (h < l.shift(2)).to_numpy()
    bos_b = (h > h.rolling(10).max().shift(1)).to_numpy()
    bos_s = (l < l.rolling(10).min().shift(1)).to_numpy()
    long_ = (st_l == 1) & (st_h == 1) & fvg_b & (bos_b if use_bos else True)
    short = (st_l == -1) & (st_h == -1) & fvg_s & (bos_s if use_bos else True)
    atr = ind.atr(f, 14).to_numpy()
    idx = np.flatnonzero(long_ | short)
    sd = atr[idx] * sl_atr
    return _frame(f.index[idx], np.where(long_[idx], 1, -1), sd, sd * rr, "tv_silver_surfer")


# ---------------------------------------------------------------- 7. AS 1M Smart Money (ColasBreugnon)
def as_1m(ctx, tf="1min", tp_mult=2.5, sl_mult=1.5, use_time=True, min_score=3):
    """Баллы 0–4: тренд (close>SMA50>SMA500), пересечение SMA7, FVG, снятие 15-барного экстремума;
    сигнал при ≥3 баллах, если ATR5>ATR14 и нет сжатия Боллинджера; сессия США 09:30–16:00 NY.
    SL 1.5 ATR, TP 2.5 ATR. Приближение: повторные сигналы во время позиции не переставляют стоп/цель."""
    f = ctx.tf(tf)
    c, h, l = f.close, f.high, f.low
    s7, s50, s500 = ind.sma(c, 7), ind.sma(c, 50), ind.sma(c, 500)
    atr, atr5 = ind.atr(f, 14), ind.atr(f, 5)
    bb_b, bb_d = ind.sma(c, 20), c.rolling(20).std()
    bbw = (4 * bb_d) / bb_b
    valid = (atr5 > atr) & ~(bbw < bbw.rolling(50).min() * 1.1)
    sh, sl_ = h.rolling(15).max(), l.rolling(15).min()
    sweep_h = (h > sh.shift(1)) & (c < sh.shift(1))
    sweep_l = (l < sl_.shift(1)) & (c > sl_.shift(1))
    bull_tr = (c > s50) & (s50 > s500)
    bear_tr = (c < s50) & (s50 < s500)
    x_up = (c > s7) & (c.shift(1) <= s7.shift(1))
    x_dn = (c < s7) & (c.shift(1) >= s7.shift(1))
    sl_score = bull_tr.astype(int) + x_up.astype(int) + (l > h.shift(2)).astype(int) + sweep_l.astype(int)
    ss_score = bear_tr.astype(int) + x_dn.astype(int) + (h < l.shift(2)).astype(int) + sweep_h.astype(int)
    loc = (f.index - pd.Timedelta(tf)).tz_convert(NY)   # время открытия бара
    tod = loc.hour * 60 + loc.minute
    sess = (tod >= 570) & (tod < 960) & (loc.weekday < 5) if use_time else np.ones(len(f), bool)
    long_ = (sl_score >= min_score) & valid & sess
    short = (ss_score >= min_score) & valid & sess
    mk = (long_ | short).to_numpy()
    sd = (atr * sl_mult)[mk].to_numpy()
    return _frame(f.index[mk], np.where(long_.to_numpy()[mk], 1, -1), sd, sd / sl_mult * tp_mult, "tv_as1m")


# ---------------------------------------------------------------- 8. Smart Money Index (Don Hays / HPotter)
def smi_hays(ctx, length=18, sl_pct=3.0, cap_min=30 * 1440):
    """Индекс «умных денег» Дона Хейса на D1: SMI_t = SMI_{t−1} − изменение первого часа дня + изменение
    последнего часа; long, если SMA(18) выше SMI, иначе short (как в скрипте HPotter); всегда в рынке.
    Приближение: стоп 3% добавлен как аварийный (в оригинале стопа нет)."""
    h1 = ctx.tf("1h")
    day = (h1.index - pd.Timedelta(hours=1)).normalize()
    g = h1.groupby(day)
    first = g.apply(lambda x: x.close.iloc[0] - x.open.iloc[0])
    last = g.apply(lambda x: x.close.iloc[-1] - x.open.iloc[-1])
    d = pd.DataFrame({"first": first, "last": last})
    d = d[d.index.weekday < 5]
    smi = (1.0 - d["first"] + d["last"]).cumsum()
    pos = np.sign(smi.rolling(length).mean() - smi).replace(0, np.nan).ffill()
    chg = pos.ne(pos.shift(1)) & pos.notna()
    t = (d.index[chg.to_numpy()] + pd.Timedelta(days=1))  # известен на закрытии дня
    s = pos[chg].to_numpy().astype(int)
    px = ctx.asof(ctx.tf("1D").close, t)
    return _frame(t, s, px * sl_pct / 100, np.full(len(t), 1e6), "tv_smi", max_min=_until_opposite(t, s, cap_min))


REGISTRY = {
    "pivot_bos": pivot_bos, "trendsync": trendsync, "smc16": smc16, "gold_prime": gold_prime,
    "liq_sweep_tracker": liq_sweep_tracker, "silver_surfer": silver_surfer, "as_1m": as_1m, "smi_hays": smi_hays,
}

SOURCES = {
    "pivot_bos": ["https://www.tradingview.com/script/IMTwV7U8/",
                  "https://www.tradingview.com/script/KUeL7SY5-Smart-Money-Concept-Strategy-Uncle-Sam/"],
    "trendsync": ["https://www.tradingview.com/script/5gjSs3NM-TrendSync-Pro-SMC/"],
    "smc16": ["https://www.tradingview.com/script/QSNkX7W1-16-SMC-Strategy-with-SL-low-Timeframe/"],
    "gold_prime": ["https://www.tradingview.com/script/hOQRDd8y-Gold-Prime/"],
    "liq_sweep_tracker": ["https://www.tradingview.com/script/On7JaUut-Liquidity-Sweep-Tracker-Smart-Money-Stop-Hunts/"],
    "silver_surfer": ["https://www.tradingview.com/script/Z8eVxEaX/"],
    "as_1m": ["https://www.tradingview.com/script/TpFezRmd/"],
    "smi_hays": ["https://www.tradingview.com/script/YyNeevML-Smart-Money-Index-SMI-Backtest/"],
}
