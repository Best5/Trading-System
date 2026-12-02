"""Цикл RR 1:3 (PREREGISTRATION_RR3.md): все семейства стратегий проекта, выход стоп 1R / цель 3R.

Запуск: python src/research/catalog_rr3.py stageA       → reports/rr3_stageA.csv
Один и тот же код потом прогоняет отобранных кандидатов на сейфе-2 (run_spec).
"""
from __future__ import annotations

import hashlib
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research", "src/data"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import data  # noqa: E402
import library as L  # noqa: E402
import ict  # noqa: E402
import smc_tv as TV  # noqa: E402
import tv_popular as TP  # noqa: E402
from micro import load_micro, MicroFeatures  # noqa: E402

RR = 3.0
RISK = 1.0
STRIP = ("tp1_r", "tp1_frac", "be_after_tp1", "trail_start_r", "trail_r", "be_r")
YEARS_A = (2022, 2023, 2024)

BASE = dict(kill_switch=False, daily_loss_limit_pct=100, risk_pct=RISK)
CFG = {
    "intra": dict(BASE),
    "swing3": dict(BASE, force_close=None, max_hold_min=4320),
    "swing5": dict(BASE, force_close=None, max_hold_min=7200),
    "ict": dict(BASE, entry_end_hour=21, force_close="20:55"),
    "tv": dict(BASE, force_close=None, max_hold_min=30 * 1440, entry_end_hour=24, reentry_same_minute=True),
    "tvpop": dict(BASE, force_close=None, max_hold_min=10 * 1440, entry_end_hour=24, reentry_same_minute=True),
    "gold": dict(BASE, entry_start_hour=8, entry_end_hour=20, force_close="20:00"),
}


def _grid(g: dict):
    keys = list(g)
    for combo in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, combo))


def catalog() -> list[dict]:
    """Список наборов сигналов: family, strategy, params, cfg, max_sl."""
    from scan import GRIDS as LIB
    from scan_swing import GRIDS as SW
    from scan_ict import GRID as ICTG
    items = []
    for name, g in LIB.items():
        for p in _grid(g):
            items.append(dict(family="base", strategy=name, params=p, cfg="intra", max_sl=30.0))
    for name, g in SW.items():
        for p in _grid(g):
            for hold in ("swing3", "swing5"):
                items.append(dict(family="swing", strategy=name, params=p, cfg=hold, max_sl=200.0))
    g = {k: v for k, v in ICTG.items() if k != "target"}
    for p in _grid(g):
        items.append(dict(family="ict", strategy="ict_model", params=dict(p, target="rr", rr=RR), cfg="ict", max_sl=30.0))
    tv = []
    for tf in ["5min", "15min", "30min", "1h", "4h"]:
        for per in [10, 20, 40]:
            tv.append(("pivot_bos", dict(tf=tf, period=per)))
        for sw in [5, 7, 10]:
            tv.append(("liq_sweep_tracker", dict(tf=tf, swing_len=sw)))
    for tf in ["5min", "15min", "30min", "1h"]:
        for per, htf in [(7, "15min"), (20, "1h"), (35, "1D"), (20, "4h")]:
            tv.append(("trendsync", dict(tf=tf, period=per, htf=htf)))
    for tf in ["5min", "15min", "30min"]:
        tv.append(("silver_surfer", dict(tf=tf)))
    for tf in ["15min", "30min", "1h", "4h"]:
        for sw in [8, 20]:
            tv.append(("smc16", dict(tf=tf, swing=sw)))
    tv += [("as_1m", {}), ("smi_hays", {})]
    for fn, p in tv:
        items.append(dict(family="tv_smc", strategy=fn, params=p, cfg="tv", max_sl=200.0))
    items.append(dict(family="tv_smc", strategy="gold_prime", params={}, cfg="gold", max_sl=200.0))
    pop = [("barbed_wire", dict(tf="1h")), ("barbed_wire", dict(tf="1h", mode="wick")), ("barbed_wire", dict(tf="4h")),
           ("barbed_wire", dict(tf="15min")), ("vwap_exhaustion", dict(tf="15min", target="tp1")),
           ("vwap_exhaustion", dict(tf="5min", target="tp1")), ("hv_rejection", dict(tf="1h")),
           ("hv_rejection", dict(tf="15min")), ("ema_planner", dict(tf="1h")), ("ema_planner", dict(tf="4h")),
           ("kama_turn", dict(tf="1h")), ("kama_turn", dict(tf="4h")), ("renko_reversal", dict(tf="15min")),
           ("bayes_first_passage", dict(tf="15min")), ("bayes_first_passage", dict(tf="1h", horizon=24)),
           ("ghost_days", {}), ("ghost_days", dict(at_hour=9))]
    for fn, p in pop:
        items.append(dict(family="tv_popular", strategy=fn, params=p, cfg="tvpop", max_sl=200.0))
    for i, it in enumerate(items):
        it["sid"] = i
    return items


def make_signals(ctx, it: dict) -> pd.DataFrame:
    L.MAX_SL = it["max_sl"]
    fam, name, p = it["family"], it["strategy"], dict(it["params"])
    if fam in ("base", "swing"):
        fn = L.STRATEGIES[name]
        if "tp_mode" in p:
            p["tp_mode"] = "rr"
        if "rr" in fn.__code__.co_varnames:
            p["rr"] = 1.0
        s = fn(ctx, **p)
    elif fam == "ict":
        s = ict.ict_model(ctx, **p)
    elif fam == "tv_smc":
        s = TV.REGISTRY[name](ctx, **p)
    else:
        s = TP.REGISTRY[name](ctx, **p)
    if s is None or len(s) == 0:
        return pd.DataFrame()
    s = s.drop(columns=[c for c in STRIP if c in s.columns]).copy()
    s["tp"] = s["sl"] * RR
    return s.reset_index(drop=True)


def pf(x: pd.Series) -> float:
    w = x > 0
    gl = -x[~w].sum()
    return float(x[w].sum() / gl) if gl > 0 else (99.0 if len(x) else 0.0)


def evaluate_trades(tr: pd.DataFrame, res: dict, years) -> dict:
    m = bt.metrics(res)
    out = {"trades": m["trades"], "win_rate": m["win_rate"], "pf": m["profit_factor"], "max_dd": m["max_dd"],
           "net": m["net"], "avg_r": m.get("avg_r", 0.0)}
    y = tr.entry_time.dt.year if len(tr) else pd.Series(dtype=int)
    for k in years:
        out[f"pf_{k}"] = pf(tr.pnl[y == k]) if len(tr) else 0.0
        out[f"n_{k}"] = int((y == k).sum()) if len(tr) else 0
    out["min_year_pf"] = min(out[f"pf_{k}"] for k in years)
    return out


def gates(r: dict, years) -> bool:
    return (r["pf"] >= 2.0 and r["min_year_pf"] >= 1.5 and r["max_dd"] <= 0.08 and r["trades"] >= 100)


# ---------------------------------------------------------------------------- этап A
_G: dict = {}


def _init():
    m1 = data.load_m1("A")
    mi = load_micro()
    _G["A"] = bt.M1Arrays(m1)
    _G["ctx"] = L.Context(m1)
    _G["ctx"].micro = mi
    _G["mf"] = MicroFeatures(m1, mi)


def evaluate(it: dict) -> list[dict]:
    try:
        s = make_signals(_G["ctx"], it)
    except Exception as exc:
        return [{**_meta(it), "filter": "none", "error": repr(exc)}]
    rows = []
    if s.empty:
        return [{**_meta(it), "filter": "none", "trades": 0}]
    t = pd.DatetimeIndex(pd.to_datetime(s.time, utc=True))
    imb = _G["mf"].build(t, s.side.to_numpy())["imb_15"].to_numpy()
    tr_mask = t.year < 2024
    med = float(np.nanmedian(imb[tr_mask])) if tr_mask.any() else np.nan
    for fname, mask in (("none", np.ones(len(s), bool)), ("imb15_le", imb <= med), ("imb15_ge", imb >= med)):
        ss = s[mask].reset_index(drop=True)
        if len(ss) < 30:
            continue
        key = hashlib.md5(pd.util.hash_pandas_object(ss[["time", "side", "sl"]].round(4), index=False).values).hexdigest()
        res = bt.run(_G["A"], ss, bt.Config(**CFG[it["cfg"]]))
        tr = res["trades"]
        r = {**_meta(it), "filter": fname, "filter_thr": med, "sig_hash": key, **evaluate_trades(tr, res, YEARS_A)}
        r["pass_A"] = gates(r, YEARS_A)
        rows.append(r)
    return rows


def _meta(it):
    return {"sid": it["sid"], "family": it["family"], "strategy": it["strategy"], "params": repr(it["params"]),
            "cfg": it["cfg"]}


def stage_a():
    items = catalog()
    # тяжёлые генераторы — поровну между процессами
    print(f"наборов сигналов: {len(items)} (× 3 варианта фильтра)", flush=True)
    t0, rows = time.time(), []
    with Pool(2, initializer=_init) as pool:
        for k, rr in enumerate(pool.imap_unordered(evaluate, items, chunksize=6), 1):
            rows += rr
            if k % 200 == 0:
                print(f"{k}/{len(items)} ({time.time()-t0:.0f} c)", flush=True)
    df = pd.DataFrame(rows)
    df = df.sort_values("min_year_pf", ascending=False).drop_duplicates("sig_hash", keep="first")
    df.to_csv(ROOT / "reports/rr3_stageA.csv", index=False)
    print(f"ГОТОВО за {time.time()-t0:.0f} c; уникальных вариантов: {len(df)}; прошли A: {int(df.pass_A.sum())}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "stageA":
    stage_a()
