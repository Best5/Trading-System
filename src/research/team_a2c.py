"""Активная команда для A2C (PREREGISTRATION_TEAM.md): подбор на 2022–2024."""
import copy, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/research"))
import candidate as K, data
from micro import load_micro

base = K.load_spec(ROOT / "configs/candidate_A2C.json")
m1, mi = data.load_m1("A"), load_micro()
rows = []
for thr in (-99.0, -1.0, -0.5, 0.0, 0.5, 1.0):
    for size in (False, True):
        spec = copy.deepcopy(base)
        spec["team"] = {"news_veto": True, "approve_threshold": thr, "size_by_conviction": size, "paper": True}
        r = K.run_candidate(spec, m1, mi, use_team=True, start="2022-01-01")
        m, g, d = r["metrics"], K.gates(r["metrics"]), r["decisions"]
        row = {"threshold": thr, "size_by_conviction": size, "trades": m["trades"], "win_rate": m["win_rate"],
               "pf": m["profit_factor"], **{f"pf_{k}": v for k, v in m["pf_by_year"].items()},
               "min_year_pf": min(m["pf_by_year"].values()), "max_dd": m["max_dd"], "net": m["net"],
               "vetoed": int((~d.approved).sum()) if len(d) else 0, "passed": g["ПРОЙДЕНО"]}
        rows.append(row)
        print(f"порог {thr:6.1f} лот по аргументам {str(size):5s}: n={row['trades']:3d} запретов {row['vetoed']:3d} "
              f"WR {row['win_rate']*100:4.1f}% PF {row['pf']:.2f} [{row['pf_2022']:.2f}/{row['pf_2023']:.2f}/{row['pf_2024']:.2f}] "
              f"DD {row['max_dd']*100:.1f}% ${row['net']:,.0f} {'ПРОЙДЕНО' if row['passed'] else ''}", flush=True)
R = pd.DataFrame(rows); R.to_csv(ROOT / "reports/team_a2c_stageA.csv", index=False)
ok = R[R.passed].sort_values(["min_year_pf", "pf"], ascending=False)
best = ok.iloc[0].to_dict() if len(ok) else None
print("\nВЫБРАН ПО ПРАВИЛУ:", best and {k: best[k] for k in ("threshold", "size_by_conviction", "pf", "min_year_pf")})
if best:
    spec = copy.deepcopy(base)
    spec["id"] = "A2CT"; spec["name"] = base["name"] + " + активная команда"
    spec["frozen_at"] = "2026-12-02"
    spec["team"] = {"news_veto": True, "approve_threshold": float(best["threshold"]),
                    "size_by_conviction": bool(best["size_by_conviction"]), "paper": True}
    (ROOT / "configs/candidate_A2CT.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
