"""Этап A для GDP: сетка 24 вариантов + диагностика без издержек. Сейф 2025–2026 не трогается."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from gdp import CFG, RULES, build_inputs, load_m1, metrics, run_grid, simulate

out = Path("reports/gdp"); out.mkdir(parents=True, exist_ok=True)
m1 = load_m1(sys.argv[1]); inp = build_inputs(m1, CFG)
grid, trades = run_grid(inp)
grid.to_csv(out / "stageA_grid.csv", index=False)

def passes(r):
    return r.win_rate >= 59 and r.max_dd_pct <= 8 and r.days_traded_pct >= 95 and all(v > 1 for v in r.pf_by_year.values())
grid["pass_project"] = grid.apply(passes, axis=1)
grid["pass_owner_1000"] = grid.avg_per_day >= 1000

# диагностика: без спреда и проскальзывания, вариант own|fixed
diag = []
for em, name in ((1, "ORB"), (2, "EMA"), (3, "ORB+EMA")):
    for lot in (0.5, 1.0):
        d = dict(inp)
        for a, b in (("ao", "bo"), ("ah", "bh"), ("al", "bl"), ("ac", "bc")):
            d[a] = d[b]
        res = simulate(d["bo"], d["bh"], d["bl"], d["bc"], d["ao"], d["ah"], d["al"], d["ac"], d["mod"], d["day"],
                       d["sldist"], d["orb_sig"], d["orb_sess"], d["ema_sig"], em, lot, False, False, slip=0.0, **RULES)
        m, _ = metrics(d, res, dict(variant=f"{name}|{lot}|own|fixed", costs="zero"))
        diag.append(m)
pd.DataFrame(diag).to_csv(out / "stageA_zero_cost.csv", index=False)

# помесячный капитал для графика
curves = {}
for vid, (tr, eq) in trades.items():
    s = pd.Series(eq, index=inp["idx"]).resample("ME").last().dropna()
    curves[vid] = {k.strftime("%Y-%m"): round(float(v), 0) for k, v in s.items()}
json.dump(curves, open(out / "stageA_monthly_equity.json", "w"), ensure_ascii=False, indent=0)

# по годам для лучшего варианта
best = grid.sort_values("net", ascending=False).iloc[0].variant
tr = trades[best][0]
yr = tr.groupby(tr.exit.dt.year).agg(trades=("pnl", "size"), net=("pnl", "sum"), wr=("pnl", lambda x: (x > 0).mean() * 100))
summary = dict(best_variant=best, best_by_year=yr.round(1).reset_index().to_dict("records"),
               passed_project=int(grid.pass_project.sum()), passed_owner_1000=int(grid.pass_owner_1000.sum()),
               vault_opened=False)
json.dump(summary, open(out / "stageA_summary.json", "w"), ensure_ascii=False, indent=1, default=str)
print(grid[["variant", "trades", "win_rate", "pf", "net", "avg_per_day", "days_ge_1000_pct", "days_loss_limit_pct", "max_dd_pct", "pass_project"]].to_string())
print(json.dumps(summary, ensure_ascii=False, default=str))
