"""Перебор параметров стратегий на этапе A.

Отбор только по TRAIN (2022–2023); 2024 — контрольный год (VALID) внутри этапа A.
Результат: reports/stageA_scan.csv

Запуск: python src/research/scan.py [--team]
"""
from __future__ import annotations

import argparse
import itertools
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

TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC")

RR = [0.5, 0.7, 1.0, 1.5]
BE = [None, 0.5]

GRIDS = {
    "asian_breakout": dict(tf=["15min"], range_end=["06:00", "07:00", "08:00"], trade_until=["10:00", "12:00"],
                           buffer=[0.0, 0.5], sl_mode=["range", "atr"], with_trend=[False, True]),
    "asian_fakeout": dict(tf=["15min", "5min"], range_end=["07:00", "08:00"], trade_until=["11:00", "14:00"],
                          buffer=[0.0, 0.5], tp_mode=["rr", "mid", "opposite"]),
    "ny_orb": dict(tf=["5min"], or_minutes=[15, 30], trade_until=["11:00", "12:30"], buffer=[0.0, 0.3],
                   sl_mode=["range", "mid"], with_trend=[False, True]),
    "prev_day_sweep": dict(tf=["15min", "5min"], h0=[7, 12], h1=[12, 17], buffer=[0.0, 0.5], sl_pad=[0.3, 1.0]),
    "pivot_fade": dict(tf=["15min"], h0=[7], h1=[12, 17], sl_atr=[1.0, 2.0], tp_mode=["pp", "rr"]),
    "rsi2": dict(tf=["15min", "1h"], lo=[5, 10], hi=[90, 95], trend_len=[100, 200], sl_atr=[1.0, 2.0],
                 tp_mode=["rr", "sma5"], h0=[1, 7], h1=[19]),
    "bb_fade": dict(tf=["15min", "1h"], k=[2.0, 2.5], adx_max=[20, 25], sl_atr=[1.0, 2.0], tp_mode=["mid", "rr"],
                    h0=[1, 7]),
    "ema_pullback": dict(tf=["15min", "5min"], ema_n=[20, 50], sl_atr=[1.0, 2.0], h0=[7, 12], h1=[17]),
    "supertrend_flip": dict(tf=["15min", "5min"], mult=[2.0, 3.0], sl_atr=[1.0, 2.0], with_trend=[False, True]),
    "donchian_breakout": dict(tf=["1h", "15min"], n=[20, 55], sl_atr=[1.0, 2.0], h0=[7, 12]),
    "squeeze_breakout": dict(tf=["15min", "1h"], min_squeeze=[4, 8], sl_atr=[1.0, 2.0]),
    "macd_trend": dict(tf=["15min", "1h"], sl_atr=[1.0, 2.0], trend_len=[100, 200]),
}

# параметры, от которых зависит tp (rr используется только при tp_mode == "rr" или без tp_mode)
_G: dict = {}


def _init(use_team: bool):
    m1 = data.load_m1("A")
    _G["A"] = bt.M1Arrays(m1)
    _G["ctx"] = L.Context(m1)
    _G["team"] = None
    if use_team:
        from team import Team
        _G["team"] = Team(_G["ctx"])


def sub_metrics(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "exp_r": 0.0}
    w = tr.pnl > 0
    gl = -tr.pnl[~w].sum()
    return {"n": int(len(tr)), "wr": float(w.mean()),
            "pf": float(tr.pnl[w].sum() / gl) if gl > 0 else 99.0, "exp_r": float(tr.r.mean())}


def evaluate(job):
    name, params, rr, be = job
    fn = L.STRATEGIES[name]
    kw = dict(params)
    uses_rr = kw.get("tp_mode", "rr") == "rr"
    if "rr" in fn.__code__.co_varnames:
        kw["rr"] = rr
    try:
        sig = fn(_G["ctx"], **kw)
    except Exception as exc:
        return {"strategy": name, "params": repr(params), "error": str(exc)}
    cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, be_r=be)
    try:
        res = bt.run(_G["A"], sig, cfg, gatekeeper=_G["team"])
    except Exception as exc:
        return {"strategy": name, "params": repr(params), "rr": rr, "be_r": be, "error": repr(exc)}
    m = bt.metrics(res)
    tr = res["trades"]
    tr_tr = tr[tr.entry_time < TRAIN_END] if len(tr) else tr
    tr_va = tr[tr.entry_time >= TRAIN_END] if len(tr) else tr
    a, b = sub_metrics(tr_tr), sub_metrics(tr_va)
    return {"strategy": name, "params": repr(params), "rr": rr if uses_rr else None, "be_r": be,
            "team": _G["team"] is not None,
            **{f"all_{k}": v for k, v in m.items()},
            **{f"train_{k}": v for k, v in a.items()}, **{f"valid_{k}": v for k, v in b.items()}}


def jobs(names):
    for name in names:
        g = GRIDS[name]
        keys = list(g)
        for combo in itertools.product(*[g[k] for k in keys]):
            params = dict(zip(keys, combo))
            rrs = RR if params.get("tp_mode", "rr") == "rr" else [None]
            for rr in rrs:
                for be in BE:
                    yield (name, params, rr, be)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "reports" / "stageA_scan.csv"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    names = a.only or list(GRIDS)
    js = list(jobs(names))
    print(f"комбинаций: {len(js)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(a.team,)) as pool:
        for i, r in enumerate(pool.imap_unordered(evaluate, js, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0:
                print(f"{i}/{len(js)} ({time.time()-t0:.0f} c)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"ГОТОВО за {time.time()-t0:.0f} c → {a.out}", flush=True)


if __name__ == "__main__":
    main()
