"""Стратегии Smart Money с TradingView на этапе A: родные настройки, PF по годам."""
import sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L, smc_tv as T
pf = lambda x: float(x[x > 0].sum() / -x[x <= 0].sum()) if (x <= 0).any() and len(x) else 0.0
SWING = dict(kill_switch=False, daily_loss_limit_pct=100, force_close=None, max_hold_min=30 * 1440,
             entry_end_hour=24, reentry_same_minute=True)
RUNS = [
    ("Smart Money Pivot / Uncle Sam M15", "pivot_bos", dict(tf="15min"), SWING),
    ("Smart Money Pivot / Uncle Sam H1", "pivot_bos", dict(tf="1h"), SWING),
    ("Uncle Sam + SMA200 H1", "pivot_bos", dict(tf="1h", ma_len=200), SWING),
    ("TrendSync Pro M15", "trendsync", dict(tf="15min"), SWING),
    ("TrendSync Pro H1 (HTF 4h)", "trendsync", dict(tf="1h", htf="4h"), SWING),
    ("16. SMC Strategy M15", "smc16", dict(tf="15min"), SWING),
    ("16. SMC Strategy H1", "smc16", dict(tf="1h"), SWING),
    ("Gold Prime M5 (оба движка)", "gold_prime", dict(), dict(kill_switch=False, daily_loss_limit_pct=100,
        entry_start_hour=8, entry_end_hour=20, force_close="20:00")),
    ("Liquidity Sweep Tracker M15", "liq_sweep_tracker", dict(tf="15min"), SWING),
    ("Liquidity Sweep Tracker H1", "liq_sweep_tracker", dict(tf="1h"), SWING),
    ("Silver Surfer M15/H1", "silver_surfer", dict(), SWING),
    ("AS 1M Smart Money M1", "as_1m", dict(), SWING),
    ("Smart Money Index D1", "smi_hays", dict(), SWING),
]
m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1)
rows = []
for name, fn, kw, cfgkw in RUNS:
    t0 = time.time()
    s = T.REGISTRY[fn](ctx, **kw)
    r = bt.run(A, s, bt.Config(**cfgkw)); t = r["trades"]; m = bt.metrics(r)
    y = t.entry_time.dt.year if len(t) else pd.Series(dtype=int)
    row = {"strategy": name, "signals": len(s), "trades": len(t), "win_rate": m["win_rate"], "pf": m["profit_factor"],
           **{f"pf_{k}": pf(t.pnl[y == k]) if len(t) else 0 for k in (2022, 2023, 2024)},
           "max_dd": m["max_dd"], "net": m["net"], "sec": round(time.time() - t0)}
    rows.append(row)
    print(f"{name:36s} сигн {len(s):6d} сделок {len(t):5d} WR {m['win_rate']*100:5.1f}% PF {m['profit_factor']:.2f} "
          f"[{row['pf_2022']:.2f} / {row['pf_2023']:.2f} / {row['pf_2024']:.2f}] DD {m['max_dd']*100:5.1f}% ({row['sec']}с)", flush=True)
pd.DataFrame(rows).to_csv(ROOT / "reports/stageA_tv_smc.csv", index=False)
