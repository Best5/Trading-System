"""Пары и тройки из лучших (по 2022–2023) настроек каждой стратегии."""
import ast, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L, combos as C

RISK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
scan = pd.read_csv(ROOT / "reports/stageA_scan.csv")
scan = scan[(scan.all_trades >= 100) & (scan.train_wr >= 0.55) & (scan.train_pf >= 1.0)]
top = scan.sort_values("train_pf", ascending=False).groupby("strategy").head(3)

m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1)
members, info = {}, []
for i, r in enumerate(top.itertuples()):
    kw = ast.literal_eval(r.params)
    if pd.notna(r.rr):
        kw["rr"] = r.rr
    sig = L.STRATEGIES[r.strategy](ctx, **kw)
    be = None if pd.isna(r.be_r) else r.be_r
    res = bt.run(A, sig, bt.Config(kill_switch=False, daily_loss_limit_pct=100, be_r=be, risk_pct=RISK))
    key = f"{r.strategy}#{i}"
    members[key] = res["trades"]
    info.append({"key": key, "strategy": r.strategy, "params": r.params, "rr": r.rr, "be_r": be,
                 "train_pf": r.train_pf, "valid_pf": r.valid_pf})
pd.DataFrame(info).to_csv(ROOT / "reports/combo_members.csv", index=False)
df = C.scan_combos(members, A.trading_days, 50_000.0)
df.to_csv(ROOT / "reports/stageA_combos.csv", index=False)
print("кандидатов:", len(members), "комбинаций:", len(df))
