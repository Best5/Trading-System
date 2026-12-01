"""Перебор вариантов моделей ICT на этапе A (2022–2024), PF по каждому году."""
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import data  # noqa: E402
import library as L  # noqa: E402
import ict  # noqa: E402
from scan_exits import pf  # noqa: E402

GRID = dict(model=["silver_bullet", "sb_am", "model2022", "london_kz", "ny_kz"], tf=["3min", "5min"],
            disp_atr=[0.5, 1.0], entry=["edge", "mid", "ote"], target=["liq", "rr"],
            bias=["none", "h1", "h4"], midnight_filter=[False, True])
_G = {}


def _init():
    m1 = data.load_m1("A")
    _G["A"] = bt.M1Arrays(m1)
    _G["ctx"] = L.Context(m1)


def evaluate(params):
    s = ict.ict_model(_G["ctx"], **params)
    cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, entry_end_hour=21, force_close="20:55")
    out = {**params, "signals": len(s)}
    if s.empty:
        return out
    tr = bt.run(_G["A"], s, cfg)["trades"]
    out["trades"] = len(tr)
    if len(tr):
        y = tr.entry_time.dt.year
        out.update(win_rate=float((tr.pnl > 0).mean()), profit_factor=pf(tr.pnl), avg_r=float(tr.r.mean()),
                   **{f"pf_{k}": pf(tr.pnl[y == k]) for k in (2022, 2023, 2024)})
        out["min_year_pf"] = min(out[f"pf_{k}"] for k in (2022, 2023, 2024))
    return out


def main():
    keys = list(GRID)
    jobs = [dict(zip(keys, c)) for c in itertools.product(*GRID.values())]
    print("вариантов:", len(jobs), flush=True)
    t0, rows = time.time(), []
    with Pool(2, initializer=_init) as pool:
        for k, r in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=8), 1):
            rows.append(r)
            if k % 100 == 0:
                print(f"{k}/{len(jobs)} ({time.time()-t0:.0f} c)", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "reports/stageA_ict.csv", index=False)
    print(f"ГОТОВО за {time.time()-t0:.0f} c", flush=True)


if __name__ == "__main__":
    main()
