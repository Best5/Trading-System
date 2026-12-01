"""Помогает ли микроструктура отделять хорошие сигналы? Корзины по признаку: средний R по годам."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L
from micro import MicroFeatures

m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1); mf = MicroFeatures(m1)
L.MAX_SL = 200.0
sets = {
  "rsi2_H4_swing": (L.rsi2(ctx, tf="4h", lo=10, hi=90, trend_len=50, sl_atr=3.0, tp_mode="rr", rr=1.0, cooldown=1, h0=0, h1=24),
                    dict(force_close=None, max_hold_min=4320), 3.0),
  "ny_orb": (L.ny_orb(ctx, tf="5min", or_minutes=30, trade_until="12:30", buffer=0.3, sl_mode="range", with_trend=True, rr=1.5),
             dict(entry_mode="limit", limit_off_r=0.3, limit_wait=60, tp1_r=0.7, tp1_frac=0.5), 1.5),
  "ema_pullback_M15": (L.ema_pullback(ctx), {}, 1.0),
  "donchian_M15": (L.donchian_breakout(ctx, tf="15min", n=55, sl_atr=2.0, h0=12), {}, 1.0),
}
rows = []
for name, (s, kw, rr) in sets.items():
    s = s.copy(); s["tp"] = s.sl * rr
    tr = bt.run(A, s, bt.Config(kill_switch=False, daily_loss_limit_pct=100, single_position=False, **kw))["trades"]
    sg = s.iloc[tr.sig_k.to_numpy()]
    f = mf.build(pd.DatetimeIndex(pd.to_datetime(sg.time, utc=True)), sg.side.to_numpy())
    f["r"] = tr.r.to_numpy(); f["year"] = tr.entry_time.dt.year.to_numpy(); f["set"] = name
    rows.append(f)
P = pd.concat(rows, ignore_index=True)
P.to_parquet(ROOT / "reports/micro_paper.parquet")
for col in ["imb_15", "imb_60", "imb_240", "eff_60", "div_60", "activity"]:
    P["q"] = P.groupby("set")[col].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["низ", "сред", "верх"]))
    t = P.groupby(["set", "q", "year"], observed=True).r.mean().unstack("year").round(2)
    print(f"\n=== {col}: средний R по третям признака ===\n{t.to_string()}")
