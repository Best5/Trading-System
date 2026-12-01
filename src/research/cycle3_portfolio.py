"""Цикл 3: кандидаты с фильтром микроструктуры и портфель из них."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L, combos as C
from micro import MicroFeatures
from features import FeatureBuilder

m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1); mf = MicroFeatures(m1); fb = FeatureBuilder(ctx)
L.MAX_SL = 200.0
pf = lambda x: x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else 99
yrs = (2022, 2023, 2024)
RISK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5

def run(name, s, cfg, quiet=False):
    r = bt.run(A, s, cfg); t = r["trades"]; m = bt.metrics(r)
    y = t.entry_time.dt.year
    if not quiet:
        print(f"{name:46s} n={len(t):3d} WR {m['win_rate']*100:4.1f}% PF {m['profit_factor']:.2f} "
              f"[{' / '.join(f'{pf(t.pnl[y==k]):.2f}' for k in yrs)}] DD {m['max_dd']*100:.1f}%")
    return t

def micro_f(s):
    return mf.build(pd.DatetimeIndex(pd.to_datetime(s.time, utc=True)), s.side.to_numpy())

def tr_mask(s):
    return (pd.to_datetime(s.time, utc=True).dt.year < 2024).to_numpy()

swing = dict(kill_switch=False, daily_loss_limit_pct=100, force_close=None, max_hold_min=4320,
             trail_start_r=1.0, trail_r=1.0, risk_pct=RISK)
members = {}
for tf in ("1h", "2h", "4h"):
    s = L.rsi2(ctx, tf=tf, lo=10, hi=90, trend_len=50, sl_atr=3.0, tp_mode="rr", rr=10.0, cooldown=1, h0=0, h1=24)
    f = micro_f(s)
    thr = np.quantile(f.imb_15[tr_mask(s)], 0.5)
    run(f"rsi2 {tf} swing без фильтра", s, bt.Config(**swing))
    t = run(f"rsi2 {tf} swing + выдохшиеся продавцы", s[(f.imb_15 <= thr).to_numpy()].reset_index(drop=True), bt.Config(**swing))
    members[f"rsi2_{tf}"] = t

s = L.ny_orb(ctx, tf="5min", or_minutes=30, trade_until="12:30", buffer=0.3, sl_mode="range", with_trend=True, rr=1.5)
f = micro_f(s); vol = fb.build(s).volpct_h1
cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, entry_mode="limit", limit_off_r=0.3, limit_wait=60,
                tp1_r=0.7, tp1_frac=0.5, risk_pct=RISK)
members["ny_orb"] = run("ny_orb + поток + волатильность", s[((f.div_60 <= 0) & (vol > 0.5)).to_numpy()].reset_index(drop=True), cfg)

print("\nПортфели (каждая стратегия — своя позиция, риск", RISK, "% на сделку):")
for combo in (["rsi2_4h", "rsi2_2h"], ["rsi2_4h", "ny_orb"], ["rsi2_4h", "rsi2_2h", "ny_orb"],
              ["rsi2_4h", "rsi2_2h", "rsi2_1h"], ["rsi2_4h", "rsi2_2h", "rsi2_1h", "ny_orb"]):
    tr = pd.concat([members[k] for k in combo], ignore_index=True)
    m = C.portfolio_metrics(tr, A.trading_days, 50_000.0)
    y = tr.entry_time.dt.year
    print(f"{' + '.join(combo):40s} n={m['trades']:3d} WR {m['win_rate']*100:4.1f}% PF {m['profit_factor']:.2f} "
          f"[{' / '.join(f'{pf(tr.pnl[y==k]):.2f}' for k in yrs)}] DD {m['max_dd']*100:.1f}% "
          f"дней {m['day_coverage']*100:.0f}% ${m['avg_daily_usd']:.0f}/день")
pd.to_pickle(members, ROOT / "reports/cycle3_members.pkl")
