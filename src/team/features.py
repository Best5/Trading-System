"""Признаки аналитика на момент сигнала (только прошлое и текущий закрытый бар)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import indicators as ind
from news_calendar import NewsManager

LONDON = "Europe/London"


class FeatureBuilder:
    def __init__(self, ctx):
        self.ctx = ctx
        h1 = ctx.tf("1h")
        m15 = ctx.tf("15min")
        self.h1_trend = ctx.htf_trend("1h")
        self.h1_adx = ind.adx(h1)
        self.h1_volpct = h1["atr14"].rolling(500, min_periods=100).rank(pct=True)
        self.h1_atr = h1["atr14"]
        self.m15_atr = m15["atr14"]
        self.m15_rsi = ind.rsi(m15["close"], 14)
        self.m15_close = m15["close"]
        self.h4_trend = np.sign(ind.ema(ctx.tf("4h")["close"], 20) - ind.ema(ctx.tf("4h")["close"], 50))
        d1 = ctx.tf("1D")
        self.d1_ret5 = d1["close"].pct_change(5)
        m1 = ctx.m1
        day = m1.index.tz_convert(LONDON).normalize()
        self.day_open = m1["bid_open"].groupby(day).transform("first")
        self.day_hi = m1["bid_high"].groupby(day).cummax()
        self.day_lo = m1["bid_low"].groupby(day).cummin()
        self.spread = m1["spread_mean"]
        self.news = NewsManager()

    def _asof_m1(self, s: pd.Series, t: pd.DatetimeIndex) -> np.ndarray:
        i = s.index.searchsorted(t, side="left") - 1  # последняя ЗАКРЫТАЯ минута до t
        i = np.clip(i, 0, len(s) - 1)
        return s.to_numpy()[i]

    def build(self, sig: pd.DataFrame) -> pd.DataFrame:
        t = pd.DatetimeIndex(pd.to_datetime(sig["time"], utc=True))
        a = self.ctx.asof
        side = sig["side"].to_numpy()
        h1atr = a(self.h1_atr, t)
        close = a(self.m15_close, t)
        dopen = self._asof_m1(self.day_open, t)
        dhi, dlo = self._asof_m1(self.day_hi, t), self._asof_m1(self.day_lo, t)
        rng = np.maximum(dhi - dlo, 1e-6)
        ev = self.news.ev["time"].to_numpy()
        tv = t.tz_convert("UTC").tz_localize(None).to_numpy()
        evn = self.news.ev["time"].dt.tz_convert(None).to_numpy()
        k = np.searchsorted(evn, tv, side="right")
        nxt = np.where(k < len(evn), (evn[np.minimum(k, len(evn) - 1)] - tv) / np.timedelta64(1, "m"), 1e5)
        prv = np.where(k > 0, (tv - evn[np.maximum(k - 1, 0)]) / np.timedelta64(1, "m"), 1e5)
        loc = t.tz_convert(LONDON)
        f = pd.DataFrame({
            "hour": loc.hour + loc.minute / 60,
            "weekday": loc.weekday,
            "side": side,
            "trend_h1": a(self.h1_trend, t) * side,
            "trend_h4": a(self.h4_trend, t) * side,
            "adx_h1": a(self.h1_adx, t),
            "volpct_h1": a(self.h1_volpct, t),
            "atr_ratio": a(self.m15_atr, t) / h1atr,
            "rsi_m15": (a(self.m15_rsi, t) - 50) * side,
            "from_open_atr": (close - dopen) / h1atr * side,
            "pos_in_day": ((close - dlo) / rng - 0.5) * side,
            "day_range_atr": rng / h1atr,
            "ret5d": a(self.d1_ret5, t) * side,
            "spread": self._asof_m1(self.spread, t),
            "min_to_news": np.minimum(nxt, 2000),
            "min_from_news": np.minimum(prv, 2000),
            "sl_atr": sig["sl"].to_numpy() / h1atr,
            "tp_sl": sig["tp"].to_numpy() / sig["sl"].to_numpy(),
        }, index=sig.index)
        return f.replace([np.inf, -np.inf], np.nan)
