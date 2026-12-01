"""Цикл 3: финальные портфели кандидатов и проверка планок этапа A."""
import sys, json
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
YRS = (2022, 2023, 2024)
RISK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5

def micro_f(s): return mf.build(pd.DatetimeIndex(pd.to_datetime(s.time, utc=True)), s.side.to_numpy())
def trm(s): return (pd.to_datetime(s.time, utc=True).dt.year < 2024).to_numpy()
def med_mask(s, feat, how):
    f = micro_f(s); thr = float(np.quantile(f[feat][trm(s)], 0.5))
    return ((f[feat] <= thr) if how == "le" else (f[feat] >= thr)).to_numpy(), thr

SW = dict(kill_switch=False, daily_loss_limit_pct=100, force_close=None, trail_start_r=1.0, trail_r=1.0, risk_pct=RISK)
spec, members = {}, {}

s = L.rsi2(ctx, tf="4h", lo=10, hi=90, trend_len=50, sl_atr=3.0, tp_mode="rr", rr=10.0, cooldown=1, h0=0, h1=24)
mk, thr = med_mask(s, "imb_15", "le")
members["A_rsi2_h4_10"] = bt.run(A, s[mk].reset_index(drop=True), bt.Config(max_hold_min=4320, **SW))["trades"]
spec["A_rsi2_h4_10"] = {"strategy": "rsi2", "params": dict(tf="4h", lo=10, hi=90, trend_len=50, sl_atr=3.0, rr=10.0, cooldown=1, h0=0, h1=24),
                        "filter": {"imb_15_le": thr}, "exit": "trail 1R после +1R, до 3 дней", "max_hold_min": 4320}

s = L.rsi2(ctx, tf="4h", lo=5, hi=90, trend_len=50, sl_atr=1.5, tp_mode="rr", rr=10.0, cooldown=1, h0=0, h1=24)
mk, thr = med_mask(s, "imb_15", "le")
members["A2_rsi2_h4_5"] = bt.run(A, s[mk].reset_index(drop=True), bt.Config(max_hold_min=7200, **SW))["trades"]
spec["A2_rsi2_h4_5"] = {"strategy": "rsi2", "params": dict(tf="4h", lo=5, hi=90, trend_len=50, sl_atr=1.5, rr=10.0, cooldown=1, h0=0, h1=24),
                        "filter": {"imb_15_le": thr}, "exit": "trail 1R после +1R, до 5 дней", "max_hold_min": 7200}

s = L.ny_orb(ctx, tf="5min", or_minutes=30, trade_until="12:30", buffer=0.3, sl_mode="range", with_trend=True, rr=1.5)
f = micro_f(s); vol = fb.build(s).volpct_h1
members["B_ny_orb"] = bt.run(A, s[((f.div_60 <= 0) & (vol > 0.5)).to_numpy()].reset_index(drop=True),
    bt.Config(kill_switch=False, daily_loss_limit_pct=100, entry_mode="limit", limit_off_r=0.3, limit_wait=60,
              tp1_r=0.7, tp1_frac=0.5, risk_pct=RISK))["trades"]
spec["B_ny_orb"] = {"strategy": "ny_orb", "params": dict(tf="5min", or_minutes=30, trade_until="12:30", buffer=0.3, sl_mode="range", with_trend=True, rr=1.5),
                    "filter": {"div_60_le": 0, "volpct_h1_gt": 0.5}, "entry": "лимит 0.3R, ждать 60 мин", "exit": "50% на 0.7R, остаток 1.5R, безубыток"}

s = L.ema_pullback(ctx, tf="4h", ema_n=20, sl_atr=3.0, rr=10.0, cooldown=2, h0=0, h1=24, htf="4h")
mk, thr = med_mask(s, "eff_60", "le")
members["C_ema_h4"] = bt.run(A, s[mk].reset_index(drop=True), bt.Config(max_hold_min=7200, **SW))["trades"]
spec["C_ema_h4"] = {"strategy": "ema_pullback", "params": dict(tf="4h", ema_n=20, sl_atr=3.0, rr=10.0, cooldown=2, h0=0, h1=24, htf="4h"),
                    "filter": {"eff_60_le": thr}, "exit": "trail 1R после +1R, до 5 дней", "max_hold_min": 7200}

g = bt.Gates()
rows = []
for k in range(1, 5):
    import itertools
    for combo in itertools.combinations(members, k):
        if "A_rsi2_h4_10" in combo and "A2_rsi2_h4_5" in combo: continue
        tr = pd.concat([members[c] for c in combo], ignore_index=True)
        m = C.portfolio_metrics(tr, A.trading_days, 50_000.0)
        y = tr.entry_time.dt.year; p = [pf(tr.pnl[y == yy]) for yy in YRS]
        ok = dict(wr=m["win_rate"] >= g.min_win_rate, dd=m["max_dd"] <= g.max_dd, pf_years=min(p) >= g.min_profit_factor,
                  n=m["trades"] >= g.min_trades)
        rows.append({"combo": " + ".join(combo), "n": m["trades"], "wr": m["win_rate"], "pf": m["profit_factor"],
                     "pf22": p[0], "pf23": p[1], "pf24": p[2], "dd": m["max_dd"], "days": m["day_coverage"],
                     "usd_day": m["avg_daily_usd"], "net": m["net"], **{f"ok_{a}": b for a, b in ok.items()},
                     "passed": all(ok.values())})
R = pd.DataFrame(rows).sort_values("pf", ascending=False)
R.to_csv(ROOT / f"reports/cycle3_final_risk{RISK}.csv", index=False)
pd.to_pickle(members, ROOT / f"reports/cycle3_final_members_risk{RISK}.pkl")
json.dump(spec, open(ROOT / "reports/cycle3_spec.json", "w"), ensure_ascii=False, indent=2, default=float)
pd.set_option("display.width", 250)
print(R.drop(columns=[c for c in R if c.startswith("ok_")]).round(3).to_string(index=False))
