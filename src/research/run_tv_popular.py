"""Популярные индикаторы TradingView как сигналы: этап A, PF по годам."""
import sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L, tv_popular as P
from micro import load_micro
pf = lambda x: float(x[x > 0].sum() / -x[x <= 0].sum()) if (x <= 0).any() and len(x) else 0.0
INTRA = dict(kill_switch=False, daily_loss_limit_pct=100)
SWING = dict(kill_switch=False, daily_loss_limit_pct=100, force_close=None, max_hold_min=10 * 1440, entry_end_hour=24,
             reentry_same_minute=True)
RUNS = [(n, fn, kw, cfg) for n, fn, kw, cfg in [
    ("Barbed Wire H1 (дельта тиков)", "barbed_wire", dict(tf="1h"), SWING),
    ("Barbed Wire H1 (тень, как для золота)", "barbed_wire", dict(tf="1h", mode="wick"), SWING),
    ("Barbed Wire H4 (дельта)", "barbed_wire", dict(tf="4h"), SWING),
    ("Barbed Wire M15 (дельта)", "barbed_wire", dict(tf="15min"), INTRA),
    ("VWAP Exhaustion M15", "vwap_exhaustion", dict(tf="15min"), INTRA),
    ("VWAP Exhaustion M5", "vwap_exhaustion", dict(tf="5min"), INTRA),
    ("High Volume Rejection H1", "hv_rejection", dict(tf="1h"), SWING),
    ("High Volume Rejection M15", "hv_rejection", dict(tf="15min"), INTRA),
    ("EMA Trend Planner H1", "ema_planner", dict(tf="1h"), SWING),
    ("EMA Trend Planner H4", "ema_planner", dict(tf="4h"), SWING),
    ("KAMA разворот H1", "kama_turn", dict(tf="1h"), SWING),
    ("KAMA разворот H4", "kama_turn", dict(tf="4h"), SWING),
    ("Renko разворот M15", "renko_reversal", dict(tf="15min"), SWING),
    ("Bayesian First Passage M15", "bayes_first_passage", dict(tf="15min"), INTRA),
    ("Bayesian First Passage H1", "bayes_first_passage", dict(tf="1h", horizon=24), SWING),
    ("Ghost Days 13:00 UTC", "ghost_days", dict(), INTRA),
    ("Ghost Days 09:00 UTC", "ghost_days", dict(at_hour=9), INTRA),
]]
m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1); ctx.micro = load_micro()
rows = []
for name, fn, kw, cfgkw in RUNS:
    t0 = time.time()
    s = P.REGISTRY[fn](ctx, **kw)
    if s is None or len(s) == 0:
        print(name, "нет сигналов"); continue
    r = bt.run(A, s, bt.Config(**cfgkw)); t = r["trades"]; m = bt.metrics(r)
    y = t.entry_time.dt.year
    row = {"strategy": name, "signals": len(s), "trades": len(t), "win_rate": m["win_rate"], "pf": m["profit_factor"],
           **{f"pf_{k}": pf(t.pnl[y == k]) for k in (2022, 2023, 2024)}, "max_dd": m["max_dd"]}
    rows.append(row)
    print(f"{name:38s} сигн {len(s):5d} сделок {len(t):5d} WR {m['win_rate']*100:5.1f}% PF {m['profit_factor']:.2f} "
          f"[{row['pf_2022']:.2f} / {row['pf_2023']:.2f} / {row['pf_2024']:.2f}] DD {m['max_dd']*100:5.1f}% ({time.time()-t0:.0f}с)", flush=True)
pd.DataFrame(rows).to_csv(ROOT / "reports/stageA_tv_popular.csv", index=False)
