"""Библиотека стратегий XAUUSD из открытых источников.

Каждая стратегия — функция (ctx, **params) -> DataFrame сигналов в формате движка:
    time, side, sl, tp, tag  (+ признаки для команды).
time = время закрытия бара, на котором сигнал известен (без заглядывания вперёд).
SL/TP — расстояния в $ за унцию.

Источники перечислены в SOURCES внизу файла.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import indicators as ind  # noqa: E402
from data import resample  # noqa: E402

LONDON = "Europe/London"
MAX_SL = 30.0  # предел стопа, $/унцию (для swing поднимается)
NEW_YORK = "America/New_York"


class Context:
    """Кэш таймфреймов и индикаторов поверх минуток."""

    def __init__(self, m1: pd.DataFrame):
        self.m1 = m1
        self._tf: dict[str, pd.DataFrame] = {}
        self._cache: dict = {}

    def tf(self, tf: str) -> pd.DataFrame:
        if tf not in self._tf:
            df = resample(self.m1, tf)
            df["atr14"] = ind.atr(df, 14)
            self._tf[tf] = df
        return self._tf[tf]

    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def htf_trend(self, tf: str = "1h", fast: int = 50, slow: int = 200) -> pd.Series:
        """+1/-1 по EMA старшего ТФ; индекс — время закрытия бара."""
        def calc():
            h = self.tf(tf)
            return np.sign(ind.ema(h["close"], fast) - ind.ema(h["close"], slow)).rename("htf")
        return self.cached(("htf", tf, fast, slow), calc)

    def asof(self, series: pd.Series, times: pd.Index) -> np.ndarray:
        """Значение series, известное на момент times (последний закрытый бар)."""
        s = series.dropna()
        idx = s.index.searchsorted(times, side="right") - 1
        out = np.full(len(times), np.nan)
        ok = idx >= 0
        out[ok] = s.to_numpy()[idx[ok]]
        return out


def _frame(times, side, sl, tp, tag, **extra) -> pd.DataFrame:
    df = pd.DataFrame({"time": times, "side": side, "sl": sl, "tp": tp, "tag": tag, **extra})
    df = df[(df.sl > 0) & (df.tp > 0) & df.side.isin([-1, 1])]
    return df.reset_index(drop=True)


def _hours_mask(index: pd.DatetimeIndex, h0: int, h1: int) -> np.ndarray:
    h = index.hour
    return (h >= h0) & (h < h1)


def _sltp(close, atr, side, sl_atr, rr, min_sl=1.0, max_sl=30.0):
    sl = np.clip(atr * sl_atr, min_sl, max_sl)
    return sl, sl * rr


# --------------------------------------------------------------------------- сессии

def _session_ranges(ctx: Context, tf: str, tz: str, start: str, end: str):
    """Для каждого местного дня: high/low баров, закрывшихся в (start, end] местного времени."""
    f = ctx.tf(tf)
    loc = f.index.tz_convert(tz)
    tod = loc.hour * 60 + loc.minute
    s = int(start[:2]) * 60 + int(start[3:])
    e = int(end[:2]) * 60 + int(end[3:])
    day = loc.normalize()
    m = (tod > s) & (tod <= e)
    g = f[m].groupby(day[m])
    return pd.DataFrame({"hi": g["high"].max(), "lo": g["low"].min(), "n": g.size()}), loc, tod, day


def asian_breakout(ctx: Context, tf="15min", range_end="07:00", trade_until="11:00",
                   buffer=0.3, rr=1.0, sl_mode="range", sl_atr=1.5, min_range_atr=0.0,
                   max_range_atr=99.0, with_trend=False):
    """Пробой азиатского диапазона на открытии Лондона (время Лондона)."""
    f = ctx.tf(tf)
    rng, loc, tod, day = _session_ranges(ctx, tf, LONDON, "00:00", range_end)
    e = int(range_end[:2]) * 60 + int(range_end[3:])
    u = int(trade_until[:2]) * 60 + int(trade_until[3:])
    m = (tod > e) & (tod <= u)
    cand = f[m].copy()
    cand["day"] = day[m]
    cand = cand.join(rng, on="day").dropna(subset=["hi"])
    h1atr = ctx.asof(ctx.tf("1h")["atr14"], cand.index)
    width = cand.hi - cand.lo
    okw = (width >= min_range_atr * h1atr) & (width <= max_range_atr * h1atr)
    up = (cand.close > cand.hi + buffer) & okw
    dn = (cand.close < cand.lo - buffer) & okw
    cand["side"] = np.where(up, 1, np.where(dn, -1, 0))
    if with_trend:
        tr = ctx.asof(ctx.htf_trend(), cand.index)
        cand.loc[cand.side != tr, "side"] = 0
    first = cand[cand.side != 0].groupby("day").head(1)
    if sl_mode == "range":
        sl = np.where(first.side > 0, first.close - first.lo, first.hi - first.close) + buffer
    else:
        sl = first.atr14.to_numpy() * sl_atr
    sl = np.clip(sl, 1.0, 40.0)
    return _frame(first.index, first.side.to_numpy(), sl, sl * rr, "asian_breakout",
                  range_width=(first.hi - first.lo).to_numpy())


def asian_fakeout(ctx: Context, tf="15min", range_end="07:00", trade_until="12:00",
                  buffer=0.2, rr=1.0, tp_mode="rr", sl_pad=0.5):
    """Ложный пробой азиатского диапазона (сбор ликвидности) и разворот внутрь."""
    f = ctx.tf(tf)
    rng, loc, tod, day = _session_ranges(ctx, tf, LONDON, "00:00", range_end)
    e = int(range_end[:2]) * 60 + int(range_end[3:])
    u = int(trade_until[:2]) * 60 + int(trade_until[3:])
    m = (tod > e) & (tod <= u)
    c = f[m].copy()
    c["day"] = day[m]
    c = c.join(rng, on="day").dropna(subset=["hi"])
    short = (c.high > c.hi + buffer) & (c.close < c.hi)
    long_ = (c.low < c.lo - buffer) & (c.close > c.lo)
    c["side"] = np.where(short, -1, np.where(long_, 1, 0))
    first = c[c.side != 0].groupby("day").head(1)
    sl = np.where(first.side < 0, first.high - first.close, first.close - first.low) + sl_pad
    sl = np.clip(sl, 1.0, MAX_SL)
    if tp_mode == "opposite":
        tp = np.where(first.side < 0, first.close - first.lo, first.hi - first.close)
    elif tp_mode == "mid":
        tp = np.abs(first.close - (first.hi + first.lo) / 2)
    else:
        tp = sl * rr
    return _frame(first.index, first.side.to_numpy(), sl, np.asarray(tp, float), "asian_fakeout")


def ny_orb(ctx: Context, tf="5min", or_minutes=15, trade_until="12:00", buffer=0.2, rr=1.0,
           sl_mode="range", with_trend=False, max_or_atr=99.0):
    """Пробой диапазона открытия Нью-Йорка 9:30 ET (по времени Нью-Йорка, с учётом DST)."""
    f = ctx.tf(tf)
    end = 9 * 60 + 30 + or_minutes
    rng, loc, tod, day = _session_ranges(ctx, tf, NEW_YORK, "09:30", f"{end//60:02d}:{end%60:02d}")
    u = int(trade_until[:2]) * 60 + int(trade_until[3:])
    m = (tod > end) & (tod <= u)
    c = f[m].copy()
    c["day"] = day[m]
    c = c.join(rng, on="day").dropna(subset=["hi"])
    h1atr = ctx.asof(ctx.tf("1h")["atr14"], c.index)
    ok = (c.hi - c.lo) <= max_or_atr * h1atr
    up = (c.close > c.hi + buffer) & ok
    dn = (c.close < c.lo - buffer) & ok
    c["side"] = np.where(up, 1, np.where(dn, -1, 0))
    if with_trend:
        tr = ctx.asof(ctx.htf_trend(), c.index)
        c.loc[c.side != tr, "side"] = 0
    first = c[c.side != 0].groupby("day").head(1)
    if sl_mode == "range":
        sl = np.where(first.side > 0, first.close - first.lo, first.hi - first.close) + buffer
    else:
        sl = np.abs(first.close - (first.hi + first.lo) / 2) + buffer
    sl = np.clip(sl, 1.0, MAX_SL)
    return _frame(first.index, first.side.to_numpy(), sl, sl * rr, "ny_orb")


def prev_day_sweep(ctx: Context, tf="15min", h0=7, h1=17, buffer=0.2, rr=1.0, sl_pad=0.5):
    """Снятие максимума/минимума прошлого дня и возврат (ICT liquidity sweep)."""
    f = ctx.tf(tf)
    d = ctx.cached(("daily_hl",), lambda: _daily_hl(ctx))
    day = f.index.tz_convert(LONDON).normalize()
    c = f.copy()
    c["day"] = day
    c = c.join(d, on="day").dropna(subset=["pdh"])
    c = c[_hours_mask(c.index, h0, h1)]
    short = (c.high > c.pdh + buffer) & (c.close < c.pdh)
    long_ = (c.low < c.pdl - buffer) & (c.close > c.pdl)
    c["side"] = np.where(short, -1, np.where(long_, 1, 0))
    first = c[c.side != 0].groupby("day").head(1)
    sl = np.where(first.side < 0, first.high - first.close, first.close - first.low) + sl_pad
    sl = np.clip(sl, 1.0, MAX_SL)
    return _frame(first.index, first.side.to_numpy(), sl, sl * rr, "prev_day_sweep")


def _daily_hl(ctx: Context) -> pd.DataFrame:
    m1 = ctx.m1
    day = m1.index.tz_convert(LONDON).normalize()
    g = m1.groupby(day)
    d = pd.DataFrame({"hi": g["bid_high"].max(), "lo": g["bid_low"].min(), "cl": g["bid_close"].last()})
    d = d[d.index.weekday < 5]
    out = pd.DataFrame({"pdh": d.hi.shift(1), "pdl": d.lo.shift(1), "pdc": d.cl.shift(1)}, index=d.index)
    p = (out.pdh + out.pdl + out.pdc) / 3
    out["pp"], out["r1"], out["s1"] = p, 2 * p - out.pdl, 2 * p - out.pdh
    return out


def pivot_fade(ctx: Context, tf="15min", h0=7, h1=17, rr=1.0, sl_atr=1.0, tp_mode="pp"):
    """Отбой от классических пивотов R1/S1 прошлого дня к центральному пивоту."""
    f = ctx.tf(tf)
    d = ctx.cached(("daily_hl",), lambda: _daily_hl(ctx))
    c = f.copy()
    c["day"] = f.index.tz_convert(LONDON).normalize()
    c = c.join(d, on="day").dropna(subset=["pp"])
    c = c[_hours_mask(c.index, h0, h1)]
    short = (c.high >= c.r1) & (c.close < c.r1)
    long_ = (c.low <= c.s1) & (c.close > c.s1)
    c["side"] = np.where(short, -1, np.where(long_, 1, 0))
    first = c[c.side != 0].groupby("day").head(1)
    sl = np.clip(first.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    tp = np.abs(first.close - first.pp).to_numpy() if tp_mode == "pp" else sl * rr
    return _frame(first.index, first.side.to_numpy(), sl, tp, "pivot_fade")


# --------------------------------------------------------------------------- индикаторы

def rsi2(ctx: Context, tf="15min", lo=5, hi=95, trend_len=200, sl_atr=1.5, rr=1.0, tp_mode="rr",
         h0=1, h1=19, cooldown=4):
    """Connors RSI(2): откат против краткосрочного движения по направлению тренда (SMA200)."""
    f = ctx.tf(tf)
    key = ("rsi2", tf, trend_len)
    r, trend, sma5 = ctx.cached(key, lambda: (ind.rsi(f.close, 2), ind.sma(f.close, trend_len),
                                              ind.sma(f.close, 5)))
    side = np.where((r < lo) & (f.close > trend), 1, np.where((r > hi) & (f.close < trend), -1, 0))
    side = pd.Series(side, index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    side = _cooldown(side, cooldown)
    s = f[side != 0]
    sd = side[side != 0].to_numpy()
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    tp = np.abs(sma5[side != 0] - s.close).to_numpy() if tp_mode == "sma5" else sl * rr
    return _frame(s.index, sd, sl, tp, "rsi2")


def bb_fade(ctx: Context, tf="15min", n=20, k=2.0, adx_max=20, sl_atr=1.5, tp_mode="mid", rr=1.0,
            h0=1, h1=19, cooldown=4):
    """Возврат к средней Боллинджера во флэте (ADX ниже порога)."""
    f = ctx.tf(tf)
    lb, mb, ub = ctx.cached(("bb", tf, n, k), lambda: ind.bollinger(f.close, n, k))
    a = ctx.cached(("adx", tf), lambda: ind.adx(f))
    side = np.where((f.close < lb) & (a < adx_max), 1, np.where((f.close > ub) & (a < adx_max), -1, 0))
    side = pd.Series(side, index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    side = _cooldown(side, cooldown)
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    tp = np.abs(mb[m] - s.close).to_numpy() if tp_mode == "mid" else sl * rr
    return _frame(s.index, side[m].to_numpy(), sl, tp, "bb_fade")


def ema_pullback(ctx: Context, tf="15min", ema_n=20, sl_atr=1.5, rr=1.0, h0=7, h1=17, cooldown=4,
                 htf="1h"):
    """Откат к EMA20 по тренду старшего ТФ (EMA50/EMA200 на H1)."""
    f = ctx.tf(tf)
    e = ctx.cached(("ema", tf, ema_n), lambda: ind.ema(f.close, ema_n))
    tr = ctx.asof(ctx.htf_trend(htf), f.index)
    long_ = (tr > 0) & (f.low <= e) & (f.close > e) & (f.close > f.open)
    short = (tr < 0) & (f.high >= e) & (f.close < e) & (f.close < f.open)
    side = pd.Series(np.where(long_, 1, np.where(short, -1, 0)), index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    side = _cooldown(side, cooldown)
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    return _frame(s.index, side[m].to_numpy(), sl, sl * rr, "ema_pullback")


def supertrend_flip(ctx: Context, tf="15min", n=10, mult=3.0, sl_atr=1.5, rr=1.0, h0=7, h1=17,
                    with_trend=True):
    """Смена направления Supertrend, опционально по тренду H1."""
    f = ctx.tf(tf)
    st = ctx.cached(("st", tf, n, mult), lambda: ind.supertrend(f, n, mult))
    flip = st.diff().fillna(0) != 0
    side = pd.Series(np.where(flip, st, 0), index=f.index)
    if with_trend:
        tr = ctx.asof(ctx.htf_trend(), f.index)
        side[side.to_numpy() != tr] = 0
    side[~_hours_mask(f.index, h0, h1)] = 0
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    return _frame(s.index, side[m].to_numpy().astype(int), sl, sl * rr, "supertrend_flip")


def donchian_breakout(ctx: Context, tf="1h", n=20, sl_atr=1.5, rr=1.0, h0=7, h1=17, cooldown=3):
    """Пробой канала Дончиана (идея черепах), внутри дня."""
    f = ctx.tf(tf)
    lo, hi = ctx.cached(("don", tf, n), lambda: ind.donchian(f, n))
    side = pd.Series(np.where(f.close > hi, 1, np.where(f.close < lo, -1, 0)), index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    side = _cooldown(side, cooldown)
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    return _frame(s.index, side[m].to_numpy(), sl, sl * rr, "donchian_breakout")


def squeeze_breakout(ctx: Context, tf="15min", n=20, bb_k=2.0, kc_k=1.5, min_squeeze=6, sl_atr=1.5,
                     rr=1.0, h0=7, h1=17):
    """Сжатие: Боллинджер внутри Кельтнера, затем выход цены за полосу Боллинджера."""
    f = ctx.tf(tf)
    lb, mb, ub = ctx.cached(("bb", tf, n, bb_k), lambda: ind.bollinger(f.close, n, bb_k))
    kl, km, ku = ctx.cached(("kc", tf, n, kc_k), lambda: ind.keltner(f, n, kc_k))
    sq = (ub < ku) & (lb > kl)
    run = sq.groupby((~sq).cumsum()).cumsum()
    was = run.shift(1).fillna(0) >= min_squeeze
    side = pd.Series(np.where(was & (f.close > ub), 1, np.where(was & (f.close < lb), -1, 0)), index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    return _frame(s.index, side[m].to_numpy(), sl, sl * rr, "squeeze_breakout")


def macd_trend(ctx: Context, tf="15min", sl_atr=1.5, rr=1.0, trend_len=200, h0=7, h1=17):
    """Пересечение MACD/сигнальной по направлению EMA200."""
    f = ctx.tf(tf)
    m_, s_ = ctx.cached(("macd", tf), lambda: ind.macd(f.close))
    e = ctx.cached(("ema", tf, trend_len), lambda: ind.ema(f.close, trend_len))
    up = (m_ > s_) & (m_.shift(1) <= s_.shift(1)) & (f.close > e) & (m_ < 0)
    dn = (m_ < s_) & (m_.shift(1) >= s_.shift(1)) & (f.close < e) & (m_ > 0)
    side = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=f.index)
    side[~_hours_mask(f.index, h0, h1)] = 0
    m = side != 0
    s = f[m]
    sl = np.clip(s.atr14.to_numpy() * sl_atr, 1.0, MAX_SL)
    return _frame(s.index, side[m].to_numpy(), sl, sl * rr, "macd_trend")


def nr7_breakout(ctx: Context, n=7, entry_tf="1h", sl_mode="range", rr=1.0, with_trend=True,
                 trade_until_h=20):
    """NR7 (Toby Crabel): после самого узкого дня из n — пробой его максимума/минимума
    на следующий день (по закрытию часового бара), по тренду EMA20/50 на D1."""
    d = ctx.tf("1D")
    rng = d.high - d.low
    nr = rng <= rng.rolling(n).min()
    trend = np.sign(ind.ema(d.close, 20) - ind.ema(d.close, 50))
    setup = pd.DataFrame({"hi": d.high, "lo": d.low, "trend": trend, "nr": nr})
    setup = setup[setup.nr]
    f = ctx.tf(entry_tf)
    day = (f.index - pd.Timedelta(minutes=1)).floor("D")
    # дневной бар с меткой закрытия D (= начало дня D) описывает день D−1
    c = f.copy()
    c["key"] = day
    c = c.join(setup, on="key").dropna(subset=["hi"])
    c = c[c.index.hour < trade_until_h]
    up = c.close > c.hi
    dn = c.close < c.lo
    c["side"] = np.where(up, 1, np.where(dn, -1, 0))
    if with_trend:
        c.loc[c.side != c.trend, "side"] = 0
    first = c[c.side != 0].groupby("key").head(1)
    if sl_mode == "range":
        sl = np.where(first.side > 0, first.close - first.lo, first.hi - first.close)
    else:
        sl = np.abs(first.close - (first.hi + first.lo) / 2)
    sl = np.clip(sl, 2.0, 60.0)
    return _frame(first.index, first.side.to_numpy(), sl, sl * rr, "nr7_breakout")


def _cooldown(side: pd.Series, bars: int) -> pd.Series:
    """Не чаще одного сигнала за `bars` баров."""
    if bars <= 1:
        return side
    v = side.to_numpy().copy()
    last = -10**9
    for i in np.flatnonzero(v):
        if i - last < bars:
            v[i] = 0
        else:
            last = i
    return pd.Series(v, index=side.index)


STRATEGIES = {
    "asian_breakout": asian_breakout,
    "asian_fakeout": asian_fakeout,
    "ny_orb": ny_orb,
    "prev_day_sweep": prev_day_sweep,
    "pivot_fade": pivot_fade,
    "rsi2": rsi2,
    "bb_fade": bb_fade,
    "ema_pullback": ema_pullback,
    "supertrend_flip": supertrend_flip,
    "donchian_breakout": donchian_breakout,
    "squeeze_breakout": squeeze_breakout,
    "macd_trend": macd_trend,
    "nr7_breakout": nr7_breakout,
}

SOURCES = {
    "asian_breakout": [
        "https://www.mql5.com/en/blogs/post/777540",
        "https://roboforex.com/blog/education/gold-trading-xauusd/",
    ],
    "asian_fakeout": [
        "https://th.tradingview.com/script/uHN2BQiV-Session-Liquidity-Reversion-Strategy-Asia-Range-False-Breakout",
        "https://www.tradingview.com/script/8Iv42BDE-Gold-H1-Breakout-Failure-V11-0",
    ],
    "ny_orb": [
        "https://ru.tradingview.com/script/oYW9gdag-Gold-ORB-Strategy-15-min-Range-5-min-Entry",
        "https://www.alexandria.unisg.ch/server/api/core/bitstreams/3c2989c4-688d-4d78-8a71-f02690990d51/content",
    ],
    "prev_day_sweep": ["https://www.mql5.com/en/blogs/post/774935"],
    "pivot_fade": ["Классические пивоты (floor trader pivots), общедоступная методика"],
    "rsi2": [
        "https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2",
        "https://www.mql5.com/en/articles/17636",
    ],
    "bb_fade": ["Bollinger Bands + ADX-фильтр флэта, общедоступная методика"],
    "ema_pullback": ["Откат к EMA по тренду, общедоступная методика"],
    "supertrend_flip": ["Supertrend (Olivier Seban), общедоступная методика"],
    "donchian_breakout": ["Turtle trading / Donchian channels, общедоступная методика"],
    "squeeze_breakout": ["TTM Squeeze (John Carter), общедоступная методика"],
    "macd_trend": ["MACD (Gerald Appel) с фильтром EMA200, общедоступная методика"],
    "nr7_breakout": ["Toby Crabel, Day Trading with Short Term Price Patterns and Opening Range Breakout (1990): NR7"],
}
