"""Однократный прогон A2C и A2CT на сейфе-2 (2019–2021) — PREREGISTRATION_TEAM.md."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/research", "src/data"):
    sys.path.insert(0, str(ROOT / p))
import candidate as K, holdout

holdout.grant(ROOT / "reports/team_stageA_report.json", ["A2C", "A2CT"])
out = {}
for cid in ("A2C", "A2CT"):
    spec = K.load_spec(ROOT / f"configs/candidate_{cid}.json")
    m1, mi = holdout.load_holdout(cid)
    r = K.run_candidate(spec, m1, mi, use_team=True, start="2019-01-01")
    m, g = r["metrics"], K.gates(r["metrics"])
    t = r["trades"]; y = t.entry_time.dt.year
    m["win_rate_by_year"] = {int(k): float((t.pnl[y == k] > 0).mean()) for k in sorted(y.unique())}
    out[cid] = {"metrics": m, "gates": g,
                "vetoed": int((~r["decisions"].approved).sum()) if len(r["decisions"]) else 0}
    t.to_csv(ROOT / f"reports/holdout_{cid}_trades.csv", index=False)
    print(cid, json.dumps(g, ensure_ascii=False))
    print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()
                 if k in ("trades", "win_rate", "profit_factor", "max_dd", "net", "avg_daily_usd")})
    print("   PF по годам:", {k: round(v, 2) for k, v in m["pf_by_year"].items()},
          " WR по годам:", {k: round(v, 3) for k, v in m["win_rate_by_year"].items()}, " запретов:", out[cid]["vetoed"])
(ROOT / "reports/holdout_team_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
