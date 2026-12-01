"""Этап B: однократный прогон замороженного кандидата на январь 2025 – ноябрь 2026."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research", "src/data"):
    sys.path.insert(0, str(ROOT / p))
import candidate as K, data, vault
from micro import load_micro

CID = sys.argv[1] if len(sys.argv) > 1 else "A2C"
spec = K.load_spec(ROOT / f"configs/candidate_{CID}.json")
mB = vault.load_stage_b(CID)                      # сейф проверяет допуск и пишет журнал
mA = data.load_m1("A")
warm = mA[mA.index >= mA.index.max() - pd.Timedelta(days=150)]
m1 = pd.concat([warm, mB]).sort_index()
files = sorted((vault.VAULT_DIR / "micro").glob("XAUUSD_MICRO_*.parquet"))
microB = pd.concat([pd.read_parquet(f) for f in files])
micro = pd.concat([load_micro(), microB]).sort_index()
r = K.run_candidate(spec, m1, micro, use_team=True, start="2025-01-01")
m = r["metrics"]; g = K.gates(m)
rep = {"candidate": CID, "stage": "B", "period": "2025-01-01..2026-11-30", "metrics": m, "gates": g}
json.dump(rep, open(ROOT / f"reports/stageB_candidate_{CID}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
r["trades"].to_csv(ROOT / f"reports/stageB_candidate_{CID}_trades.csv", index=False)
print(json.dumps(g, ensure_ascii=False))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "pf_by_year"})
print("PF по годам:", {k: round(v, 2) for k, v in m["pf_by_year"].items()})
t = r["trades"]; y = t.entry_time.dt.year
print("WR по годам:", {int(k): round(float((t.pnl[y == k] > 0).mean()), 3) for k in sorted(y.unique())})
print("по стратегиям:", t.groupby("tag").pnl.agg(["size", "sum"]).round(0).to_dict())
