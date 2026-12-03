"""Однократная проверка OWN1-OD1 на сейфе-3 (2016-01…2018-06). Конфиг заморожен в коммите c817559."""
import json
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src/data"); sys.path.insert(0, "research_own1")
import holdout3
from common import Market
import overnight as od

holdout3.grant(Path("reports/own1/od1_noswap_discovery.json"), ["OWN1-OD1"])
m1, _ = holdout3.load_holdout("OWN1-OD1")
m1 = m1[~m1.index.duplicated()].sort_index()
m1.index = m1.index.as_unit("ns")
mk = Market(m1)
tr = od.trades(mk, "OD1", "F0", holdout3.EVAL_START, holdout3.EVAL_END)
res = {}
for label, swap in [("swap_free", 0.0), ("swap_-45.5", -45.5)]:
    od.SWAP_LONG = swap
    e = od.equity_sim(tr)
    e.to_csv(f"reports/own1/safe3_OD1_{label}_trades.csv", index=False)
    m = od.metrics(e, n_trials=(42, 11715))
    m["tier"] = od.tier(m, vault=True)
    res[label] = m
    print(f"== {label}")
    for k, v in m.items():
        print("  ", k, round(v, 4) if isinstance(v, float) else v)
Path("reports/own1/safe3_OD1_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
