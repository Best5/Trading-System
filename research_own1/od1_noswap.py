import sys
import pandas as pd
sys.path.insert(0, "research_own1")
import overnight as od
tr = pd.read_csv("reports/own1/round2_OD1_F0_trades.csv", parse_dates=["entry_time", "exit_time"])
tr = tr[["entry_time", "exit_time", "entry", "dist", "R_px", "worst_R", "reason", "nights"]]
od.SWAP_LONG = 0.0
e = od.equity_sim(tr)
m = od.metrics(e, n_trials=(42, 11715))
m["tier"] = od.tier(m)
e.to_csv("reports/own1/round2_OD1_F0_noswap_trades.csv", index=False)
pd.Series(m).to_json("reports/own1/od1_noswap_discovery.json", force_ascii=False, indent=1)
for k, v in m.items():
    print(k, round(v, 4) if isinstance(v, float) else v)
