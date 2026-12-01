"""Индикаторы на pandas. Все считаются только по прошлым и текущему закрытому бару."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0):
    m = sma(s, n)
    sd = s.rolling(n, min_periods=n).std(ddof=0)
    return m - k * sd, m, m + k * sd


def keltner(df: pd.DataFrame, n: int = 20, k: float = 1.5):
    m = ema(df["close"], n)
    a = atr(df, n)
    return m - k * a, m, m + k * a


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    """Возвращает направление: +1 вверх, -1 вниз."""
    a = atr(df, n).to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    ub = hl2 + mult * a
    lb = hl2 - mult * a
    fub, flb = ub.copy(), lb.copy()
    direction = np.zeros(len(df))
    for i in range(1, len(df)):
        if np.isnan(a[i]):
            continue
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or close[i - 1] > fub[i - 1] or np.isnan(fub[i - 1])) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or close[i - 1] < flb[i - 1] or np.isnan(flb[i - 1])) else flb[i - 1]
        if direction[i - 1] <= 0:
            direction[i] = 1 if close[i] > fub[i - 1] else -1
        else:
            direction[i] = -1 if close[i] < flb[i - 1] else 1
    return pd.Series(direction, index=df.index)


def donchian(df: pd.DataFrame, n: int = 20):
    """Каналы по ПРЕДЫДУЩИМ n барам (без текущего)."""
    return df["low"].rolling(n).min().shift(1), df["high"].rolling(n).max().shift(1)


def macd(s: pd.Series, f: int = 12, sl: int = 26, sig: int = 9):
    m = ema(s, f) - ema(s, sl)
    return m, ema(m, sig)
