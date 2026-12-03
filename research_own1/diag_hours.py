"""Диагностика: дрейф mid по часам UTC (в $ и в долях ATR H1) и спред по часам, по годам 2019–2026."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src/data")
from discovery import load_discovery, EVAL_START, EVAL_END
m1, _ = load_discovery("OWN1 diag: дрейф и спред по часам", with_micro=False)
m1 = m1[(m1.index >= EVAL_START) & (m1.index < EVAL_END)]
mid_o = (m1.bid_open + m1.ask_open) / 2
h = mid_o.resample("1h").first().dropna()
ret = h.shift(-1) - h                       # движение за час, начинающийся в h
hl = ((m1.bid_high + m1.ask_high) / 2).resample("1h").max(); ll = ((m1.bid_low + m1.ask_low) / 2).resample("1h").min()
atr_h1 = (hl - ll).rolling(24 * 5, min_periods=24).mean().shift(1).reindex(ret.index)
x = pd.DataFrame({"ret": ret, "rn": ret / atr_h1, "hour": ret.index.hour, "year": ret.index.year, "dow": ret.index.dayofweek}).dropna()
x = x[x.dow < 5]
pd.set_option("display.width", 250)
print("== средний дрейф за час, в долях ATR(H1) ×100, по годам (строки — час UTC)")
t = x.pivot_table(index="hour", columns="year", values="rn", aggfunc="mean") * 100
t["all"] = x.groupby("hour").rn.mean() * 100
t["t"] = x.groupby("hour").rn.apply(lambda s: s.mean() / s.std() * np.sqrt(len(s)))
t["pos_yrs"] = (t[[c for c in t.columns if isinstance(c, (int, np.integer))]] > 0).sum(axis=1)
print(t.round(1).to_string())
print("\n== средний дрейф в $ за час, по годам")
print(x.pivot_table(index="hour", columns="year", values="ret", aggfunc="mean").round(2).to_string())
sp = m1.spread_mean.groupby([m1.index.year, m1.index.hour]).median().unstack(0)
print("\n== медианный спред по часам, $")
print(sp.round(3).to_string())
