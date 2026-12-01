"""Фильтры микроструктуры для всех приличных swing-наборов (порог по 2022–2023)."""
import ast, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L
from micro import MicroFeatures
from scan_swing import EXITS, HOLDS
m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1); mf = MicroFeatures(m1)
L.MAX_SL = 200.0
pf = lambda x: x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else 99
d = pd.read_csv(ROOT / "reports/stageA_swing.csv")
d = d[(d.trades >= 60) & (d.min_year_pf >= 1.2)]
best = d.sort_values("min_year_pf", ascending=False).drop_duplicates("sid")
rows = []
for r in best.itertuples():
    kw = ast.literal_eval(r.params); fn = L.STRATEGIES[r.strategy]
    if "rr" in fn.__code__.co_varnames: kw["rr"] = 1.0
    s = fn(ctx, **kw)
    rr, xo = EXITS[r.exit]
    if kw.get("tp_mode", "rr") == "rr": s["tp"] = s.sl * rr
    cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, force_close=None, max_hold_min=HOLDS[r.hold], **xo)
    f = mf.build(pd.DatetimeIndex(pd.to_datetime(s.time, utc=True)), s.side.to_numpy())
    trm = (pd.to_datetime(s.time, utc=True).dt.year < 2024).to_numpy()
    for feat, how in (("imb_15", "le"), ("imb_15", "ge"), ("imb_60", "le"), ("imb_60", "ge"), ("eff_60", "ge"), ("eff_60", "le")):
        thr = np.quantile(f[feat][trm], 0.5)
        mask = (f[feat] <= thr) if how == "le" else (f[feat] >= thr)
        t = bt.run(A, s[mask.to_numpy()].reset_index(drop=True), cfg)["trades"]
        if len(t) < 30: continue
        y = t.entry_time.dt.year
        p = [pf(t.pnl[y == k]) for k in (2022, 2023, 2024)]
        rows.append({"strategy": r.strategy, "params": r.params, "exit": r.exit, "hold": r.hold, "filter": f"{feat} {how} med",
                     "n": len(t), "wr": (t.pnl > 0).mean(), "pf": pf(t.pnl), "pf22": p[0], "pf23": p[1], "pf24": p[2],
                     "min_pf": min(p), "base_min_pf": r.min_year_pf})
R = pd.DataFrame(rows); R.to_csv(ROOT / "reports/swing_micro.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("проверено:", len(R), " с min PF по годам >= 2:", (R.min_pf >= 2).sum())
print(R.sort_values("min_pf", ascending=False).drop_duplicates(["strategy", "filter"]).head(15).round(2).to_string(index=False))
