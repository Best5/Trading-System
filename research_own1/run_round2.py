"""Раунд 2: 6 вариантов «ночного дрейфа» на исследовании 2019-01…2026-11."""
import json
import sys
import pandas as pd
sys.path.insert(0, "src/data"); sys.path.insert(0, "research_own1")
from common import Market
from discovery import load_discovery, EVAL_START, EVAL_END
import overnight as od

m1, _ = load_discovery("OWN1 раунд 2: ночной дрейф, 6 вариантов", with_micro=False)
mk = Market(m1)
rows = []
for var in od.VARIANTS:
    for filt in ("F0", "F1"):
        tr = od.trades(mk, var, filt, EVAL_START, EVAL_END)
        e = od.equity_sim(tr)
        e.to_csv(f"reports/own1/round2_{var}_{filt}_trades.csv", index=False)
        m = od.metrics(e)
        m.update(variant=f"{var}_{filt}", tier=od.tier(m))
        rows.append(m)
        print(f"{var}_{filt}: n={m['n']} WR={m['wr']:.3f} payoff={m['payoff']:.2f} PF={m['pf']:.2f} net=${m['net_usd']:,.0f} "
              f"$/день={m['usd_per_day']:.1f} DD={m['dd']:.3f} t={m['t']:.2f} лет+={m['pos_years']}/{m['n_years']} "
              f"своп=${m['swap_usd']:,.0f} DSR41={m['dsr_41']:.3f} DSRall={m['dsr_all']:.3f} → {m['tier']}", flush=True)
df = pd.DataFrame(rows)
df.to_csv("reports/own1/round2_discovery.csv", index=False)
pd.set_option("display.width", 250)
cols = ["variant"] + [c for c in df.columns if c.startswith("pf_")]
print(df[cols].round(2).to_string())
