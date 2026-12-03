"""SCALP шаг 1: 4 входа × 17 вариантов управления на 2022–2024."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/data")); sys.path.insert(0, str(ROOT / "research_scalp"))
import vault, scalp as S

m1 = vault.load_stage_a()
D = S.Data(m1)
bpd = pd.Series(1, index=D.idx).groupby(D.idx.normalize()).size()
TD = {y: int((bpd[bpd.index.year == y] >= 600).sum()) for y in (2022, 2023, 2024)}
td_all = sum(TD.values())
rows = []
for code, fn in S.SIGNALS.items():
    t0 = time.time(); sig = fn(D)
    print(f"{code}: сигналов {len(sig)} ({time.time()-t0:.0f} c)", flush=True)
    for v in S.grid():
        t = S.run_variant(D, sig, v)
        e = S.equity(t)
        m = S.metrics(e, td_all)
        pfy = m.pop("pf_by_year", {})
        t1 = m["wr"] >= .59 and m["pf"] >= 2 and m["dd"] <= .08 and m["per_day"] >= 2
        t2 = len(pfy) == 3 and min(pfy.values()) >= 1.3 and m["t"] >= 3 and m["per_day"] >= 1
        rows.append({"entry": code, "variant": v["name"], **m, **{f"pf_{k}": x for k, x in pfy.items()},
                     "tier": "уровень 1" if t1 else ("уровень 2" if t2 else "—")})
        e.to_csv(ROOT / f"reports/scalp/A_{code}_{v['name'].replace(' ', '_')}.csv.gz", index=False)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports/scalp/stageA_grid.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 100)
print(df.drop(columns=["avg_adds"]).round(3).to_string())
