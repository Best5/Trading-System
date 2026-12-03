"""Диагностика: те же события без издержек (bid=ask=mid, проскальзывание 0) — чтобы отделить эффект от спреда."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src/data"); sys.path.insert(0, "src/team"); sys.path.insert(0, "research_own1")
import common
from common import Market, summarize
import hyp
from discovery import load_discovery

m1, micro = load_discovery("OWN1 diag: эффекты без издержек")
for side in ("open", "high", "low", "close"):
    mid = (m1[f"bid_{side}"] + m1[f"ask_{side}"]) / 2
    m1[f"bid_{side}"] = mid; m1[f"ask_{side}"] = mid
common.SLIP = 0.0
import importlib
mk = Market(m1)
mk_cost = None
news_ns, news_df = hyp.news_times_ns()
res = []
a, b = hyp.h1_h2(mk, 0.0)
c = [hyp.h1_h2(mk, o) for o in (3.3, 6.7)]
for name, ev in [("H1", a), ("H2", b), ("H1_control", pd.concat([x[0] for x in c])), ("H2_control", pd.concat([x[1] for x in c])),
                 ("H3", hyp.h3(mk, news_ns)), ("H4", hyp.h4(mk, news_df)), ("H5a", hyp.timed(mk, 1, 0, 7, 0, +1)),
                 ("H5b", hyp.timed(mk, 13, 30, 20, 0, -1)), ("H6", hyp.h6(mk)), ("H8", hyp.h8(mk, micro))]:
    res.append(summarize(name + "_gross", ev))
df = pd.DataFrame(res)
df.to_csv("reports/own1/hypotheses_gross.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string())
