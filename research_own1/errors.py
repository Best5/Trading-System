"""Разбор ошибок A2C на трёх периодах: MFE/MAE, сторона, режим, время."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src/data")
from discovery import load_discovery

m1, _ = load_discovery("OWN1 errors: разбор сделок A2C", with_micro=False)
mid_h = (m1.bid_high + m1.ask_high) / 2
mid_l = (m1.bid_low + m1.ask_low) / 2
mid_c = (m1.bid_close + m1.ask_close) / 2
d1 = mid_c.resample("1D").last().dropna()
sma200 = d1.rolling(200).mean().shift(1)

rows = []
for per, f in [("2019-21", "holdout_A2C_trades"), ("2022-24", "stageA_candidate_A2C_trades"), ("2025-26", "stageB_candidate_A2C_trades")]:
    t = pd.read_csv(f"reports/{f}.csv", parse_dates=["entry_time", "exit_time"])
    for _, r in t.iterrows():
        risk = abs(r.entry - r.sl) if r.reason != "TRAIL" else None
        # исходный риск: по r и pnl
        risk = abs(r.pnl / r.r) / (r.lots * 100) if r.r != 0 else np.nan
        sl_ = slice(r.entry_time, r.exit_time)
        if r.side == 1:
            mfe = (mid_h[sl_].max() - r.entry) / risk
            mae = (r.entry - mid_l[sl_].min()) / risk
        else:
            mfe = (r.entry - mid_l[sl_].min()) / risk
            mae = (mid_h[sl_].max() - r.entry) / risk
        day = r.entry_time.normalize()
        s = sma200.asof(day)
        px = d1.asof(day - pd.Timedelta(days=1))
        rows.append(dict(per=per, tag=r.tag, side=r.side, r=r.r, pnl=r.pnl, mfe=mfe, mae=mae,
                         hold_h=(r.exit_time - r.entry_time).total_seconds() / 3600,
                         hour=r.entry_time.hour, reason=r.reason,
                         bull=px > s if pd.notna(s) else np.nan))
d = pd.DataFrame(rows)
d.to_csv("reports/own1_a2c_error_analysis.csv", index=False)
pd.set_option("display.width", 200)
print("== по периодам и сторонам: сделок, WR, средний R, сумма $")
print(d.groupby(["per", "side"]).agg(n=("r", "size"), wr=("r", lambda x: (x > 0).mean()), avg_r=("r", "mean"), pnl=("pnl", "sum")).round(2))
print("\n== режим (цена выше SMA200 по дням) × сторона")
print(d.groupby(["per", "bull", "side"]).agg(n=("r", "size"), avg_r=("r", "mean"), pnl=("pnl", "sum")).round(2))
print("\n== проигрышные сделки: доля, которая сначала доходила до +0.5R / +1R / +2R")
lo = d[d.r < 0]
print(lo.groupby("per").agg(n=("r", "size"), reach05=("mfe", lambda x: (x >= .5).mean()), reach1=("mfe", lambda x: (x >= 1).mean()), reach2=("mfe", lambda x: (x >= 2).mean())).round(2))
print("\n== все сделки: медиана MFE и MAE (в R)")
print(d.groupby("per")[["mfe", "mae"]].median().round(2))
print("\n== выигрыши: доля с MAE ≥ 0.5R (глубоко против нас до прибыли)")
w = d[d.r > 0]
print(w.groupby("per").agg(n=("r", "size"), deep=("mae", lambda x: (x >= .5).mean())).round(2))
print("\n== по причине выхода")
print(d.groupby(["per", "reason"]).agg(n=("r", "size"), avg_r=("r", "mean")).round(2))
print("\n== по часу входа (UTC), все периоды")
print(d.groupby("hour").agg(n=("r", "size"), avg_r=("r", "mean")).round(2).T)
print("\n== удержание: <8ч, 8-24ч, 1-3д, >3д")
d["hold"] = pd.cut(d.hold_h, [0, 8, 24, 72, 1e9], labels=["<8ч", "8-24ч", "1-3д", ">3д"])
print(d.groupby(["per", "hold"], observed=True).agg(n=("r", "size"), avg_r=("r", "mean")).round(2))
