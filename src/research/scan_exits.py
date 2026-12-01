"""Цикл 2: входы (рынок/лимит) × шаблоны выхода поверх лучших сигналов цикла 1.

Отбор по 2022–2023, контроль 2024; плюс PF по каждому году отдельно — защита от случайных удач.
Результат: reports/stageA_exits.csv
"""
from __future__ import annotations

import ast
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import data  # noqa: E402
import library as L  # noqa: E402

ENTRIES = {
    "market": {},
    "lim0.15": {"entry_mode": "limit", "limit_off_r": 0.15, "limit_wait": 30},
    "lim0.3": {"entry_mode": "limit", "limit_off_r": 0.3, "limit_wait": 60},
    "lim0.5": {"entry_mode": "limit", "limit_off_r": 0.5, "limit_wait": 90},
}
EXITS = {
    "rr1": (1.0, {}),
    "rr1.5": (1.5, {}),
    "rr2": (2.0, {}),
    "rr3": (3.0, {}),
    "rr2_be1": (2.0, {"be_r": 1.0}),
    "rr3_be1": (3.0, {"be_r": 1.0}),
    "p0.5_rr2": (2.0, {"tp1_r": 0.5, "tp1_frac": 0.5}),
    "p1_rr3": (3.0, {"tp1_r": 1.0, "tp1_frac": 0.5}),
    "p1_trail": (6.0, {"tp1_r": 1.0, "tp1_frac": 0.5, "trail_start_r": 1.0, "trail_r": 1.0}),
    "trail1": (6.0, {"trail_start_r": 1.0, "trail_r": 1.0}),
    "trail1.5": (6.0, {"trail_start_r": 1.5, "trail_r": 0.7}),
    "p0.7_rr1.5": (1.5, {"tp1_r": 0.7, "tp1_frac": 0.5}),
    "rr0.7_be0.5": (0.7, {"be_r": 0.5}),
}
YEARS = (2022, 2023, 2024)
_G: dict = {}


def _init():
    m1 = data.load_m1("A")
    _G["A"] = bt.M1Arrays(m1)
    _G["ctx"] = L.Context(m1)
    _G["sig"] = {}


def pf(x: pd.Series) -> float:
    w = x > 0
    gl = -x[~w].sum()
    return float(x[w].sum() / gl) if gl > 0 else (99.0 if len(x) else 0.0)


def evaluate(job):
    sid, strategy, params, ent, ex = job
    if sid not in _G["sig"]:
        kw = ast.literal_eval(params)
        fn = L.STRATEGIES[strategy]
        if "tp_mode" in kw:
            kw["tp_mode"] = "rr"
        if "rr" in fn.__code__.co_varnames:
            kw["rr"] = 1.0
        _G["sig"][sid] = fn(_G["ctx"], **kw)
    s = _G["sig"][sid].copy()
    rr, xo = EXITS[ex]
    s["tp"] = s["sl"] * rr
    cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, **ENTRIES[ent], **xo)
    res = bt.run(_G["A"], s, cfg)
    tr = res["trades"]
    m = bt.metrics(res)
    out = {"sid": sid, "strategy": strategy, "params": params, "entry": ent, "exit": ex, **m}
    if len(tr):
        y = tr.entry_time.dt.year
        for yr in YEARS:
            out[f"pf_{yr}"] = pf(tr.pnl[y == yr])
            out[f"wr_{yr}"] = float((tr.pnl[y == yr] > 0).mean()) if (y == yr).any() else 0.0
            out[f"n_{yr}"] = int((y == yr).sum())
        out["train_pf"] = pf(tr.pnl[y < 2024])
        out["valid_pf"] = pf(tr.pnl[y == 2024])
        out["min_year_pf"] = min(out[f"pf_{yr}"] for yr in YEARS)
    return out


def main():
    scan = pd.read_csv(ROOT / "reports/stageA_scan.csv")
    scan = scan[scan.all_trades >= 150].copy()
    scan["stab"] = scan[["train_pf", "valid_pf"]].min(axis=1)
    # уникальные наборы сигналов: лучшие 6 по устойчивости в каждой стратегии
    sigsets = (scan.sort_values("stab", ascending=False)
               .drop_duplicates(["strategy", "params"]).groupby("strategy").head(6))
    jobs = []
    for i, r in enumerate(sigsets.itertuples()):
        for ent in ENTRIES:
            for ex in EXITS:
                jobs.append((i, r.strategy, r.params, ent, ex))
    jobs.sort(key=lambda j: j[0])
    print(f"наборов сигналов: {len(sigsets)}, прогонов: {len(jobs)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(2, initializer=_init) as pool:
        for k, r in enumerate(pool.imap(evaluate, jobs, chunksize=len(ENTRIES) * len(EXITS)), 1):
            rows.append(r)
            if k % 500 == 0:
                print(f"{k}/{len(jobs)} ({time.time()-t0:.0f} c)", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "reports/stageA_exits.csv", index=False)
    print(f"ГОТОВО за {time.time()-t0:.0f} c", flush=True)


if __name__ == "__main__":
    main()
