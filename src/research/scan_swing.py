"""Цикл 3: swing-сделки с переносом через ночь (H1/H4/D1), свопы Exness консервативно.

Отбор по устойчивости: PF в каждом году 2022/2023/2024 отдельно.
Результат: reports/stageA_swing.csv
"""
from __future__ import annotations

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
from scan_exits import pf  # noqa: E402

DAY = dict(h0=0, h1=24)
GRIDS = {
    "donchian_breakout": dict(tf=["4h", "1D"], n=[20, 55], sl_atr=[1.5, 3.0], cooldown=[1], **{k: [v] for k, v in DAY.items()}),
    "ema_pullback": dict(tf=["1h", "4h"], ema_n=[20, 50], sl_atr=[1.5, 3.0], cooldown=[2], h0=[0], h1=[24], htf=["4h"]),
    "rsi2": dict(tf=["4h", "1D"], lo=[5, 10], hi=[90, 95], trend_len=[50, 100], sl_atr=[1.5, 3.0],
                 tp_mode=["rr", "sma5"], cooldown=[1], h0=[0], h1=[24]),
    "bb_fade": dict(tf=["4h"], k=[2.0, 2.5], adx_max=[20, 25], sl_atr=[1.5, 3.0], tp_mode=["rr", "mid"],
                    cooldown=[1], h0=[0]),
    "supertrend_flip": dict(tf=["1h", "4h"], mult=[3.0], sl_atr=[2.0, 3.0], with_trend=[False, True], h0=[0], h1=[24]),
    "macd_trend": dict(tf=["4h"], sl_atr=[2.0, 3.0], trend_len=[100, 200], h0=[0], h1=[24]),
    "squeeze_breakout": dict(tf=["4h"], min_squeeze=[4, 8], sl_atr=[2.0, 3.0], h0=[0], h1=[24]),
    "nr7_breakout": dict(n=[4, 7], sl_mode=["range", "mid"], with_trend=[False, True]),
}
EXITS = {
    "rr1": (1.0, {}),
    "rr2": (2.0, {}),
    "rr3": (3.0, {}),
    "rr2_be1": (2.0, {"be_r": 1.0}),
    "trail1": (10.0, {"trail_start_r": 1.0, "trail_r": 1.0}),
    "trail_wide": (10.0, {"trail_start_r": 1.0, "trail_r": 1.5}),
    "p1_trail": (10.0, {"tp1_r": 1.0, "tp1_frac": 0.5, "trail_start_r": 1.0, "trail_r": 1.5}),
}
HOLDS = {"3d": 4320, "5d": 7200}
YEARS = (2022, 2023, 2024)
_G: dict = {}


def _init():
    L.MAX_SL = 200.0
    m1 = data.load_m1("A")
    _G["A"] = bt.M1Arrays(m1)
    _G["ctx"] = L.Context(m1)
    _G["sig"] = {}


def evaluate(job):
    sid, name, params, ex, hold = job
    if sid not in _G["sig"]:
        kw = dict(params)
        fn = L.STRATEGIES[name]
        if "rr" in fn.__code__.co_varnames:
            kw["rr"] = 1.0
        _G["sig"][sid] = fn(_G["ctx"], **kw)
    s = _G["sig"][sid].copy()
    if s.empty:
        return {"sid": sid, "strategy": name, "params": repr(params), "exit": ex, "hold": hold, "trades": 0}
    rr, xo = EXITS[ex]
    if params.get("tp_mode", "rr") == "rr":
        s["tp"] = s["sl"] * rr
    cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, force_close=None,
                    max_hold_min=HOLDS[hold], **xo)
    res = bt.run(_G["A"], s, cfg)
    tr = res["trades"]
    m = bt.metrics(res)
    out = {"sid": sid, "strategy": name, "params": repr(params), "exit": ex, "hold": hold, **m}
    if len(tr):
        y = tr.entry_time.dt.year
        for yr in YEARS:
            out[f"pf_{yr}"] = pf(tr.pnl[y == yr])
            out[f"n_{yr}"] = int((y == yr).sum())
        out["min_year_pf"] = min(out[f"pf_{yr}"] for yr in YEARS)
    return out


def main():
    jobs, sid = [], 0
    for name, g in GRIDS.items():
        keys = list(g)
        for combo in itertools.product(*[g[k] for k in keys]):
            params = dict(zip(keys, combo))
            exits = EXITS if params.get("tp_mode", "rr") == "rr" else {"rr1": EXITS["rr1"]}
            for ex in exits:
                for hold in HOLDS:
                    jobs.append((sid, name, params, ex, hold))
            sid += 1
    print(f"наборов сигналов: {sid}, прогонов: {len(jobs)}", flush=True)
    t0 = time.time()
    rows = []
    with Pool(2, initializer=_init) as pool:
        for k, r in enumerate(pool.imap(evaluate, jobs, chunksize=14), 1):
            rows.append(r)
            if k % 300 == 0:
                print(f"{k}/{len(jobs)} ({time.time()-t0:.0f} c)", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "reports/stageA_swing.csv", index=False)
    print(f"ГОТОВО за {time.time()-t0:.0f} c", flush=True)


if __name__ == "__main__":
    main()
