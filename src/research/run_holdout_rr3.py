"""Этап H (сейф-2, 2019–2021) и справочный этап B для кандидатов, автоматически отобранных по PREREGISTRATION_RR3.md.

1) select  — отбор по правилу предрегистрации из reports/rr3_stageA.csv → configs/rr3_candidates.json (коммитится)
2) run     — однократный прогон каждого кандидата на сейфе-2 (+ справочно на 2025–2026)
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research", "src/data"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import library as L  # noqa: E402
import catalog_rr3 as C  # noqa: E402
from micro import MicroFeatures  # noqa: E402

CAND = ROOT / "configs/rr3_candidates.json"


def select(max_n=5):
    df = pd.read_csv(ROOT / "reports/rr3_stageA.csv")
    ok = df[df.pass_A == True].sort_values("min_year_pf", ascending=False)  # noqa: E712
    ok = ok.drop_duplicates("strategy", keep="first").head(max_n)
    cands = []
    for i, r in enumerate(ok.itertuples()):
        cands.append({"id": f"RR3_{i+1}", "family": r.family, "strategy": r.strategy, "params": ast.literal_eval(r.params),
                      "cfg": r.cfg, "filter": r.filter, "filter_thr": None if pd.isna(r.filter_thr) else float(r.filter_thr),
                      "stageA": {k: float(getattr(r, k)) for k in ("trades", "pf", "pf_2022", "pf_2023", "pf_2024",
                                                                     "max_dd", "win_rate", "net")}})
    CAND.write_text(json.dumps({"rule": "PREREGISTRATION_RR3.md", "candidates": cands}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"прошли этап A: {len(df[df.pass_A == True])}; отобрано кандидатов: {len(cands)}")  # noqa: E712
    return cands


def run_one(c: dict, m1: pd.DataFrame, mi: pd.DataFrame, start: str, end: str):
    ctx = L.Context(m1)
    ctx.micro = mi
    it = {**c, "max_sl": 30.0 if c["family"] in ("base", "ict") else 200.0}
    s = C.make_signals(ctx, it)
    t = pd.DatetimeIndex(pd.to_datetime(s.time, utc=True))
    mask = (t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC"))
    if c["filter"] != "none":
        imb = MicroFeatures(m1, mi).build(t, s.side.to_numpy())["imb_15"].to_numpy()
        mask &= (imb <= c["filter_thr"]) if c["filter"] == "imb15_le" else (imb >= c["filter_thr"])
    A = bt.M1Arrays(m1)
    A.trading_days = A.trading_days[(A.trading_days >= pd.Timestamp(start, tz="UTC")) &
                                    (A.trading_days < pd.Timestamp(end, tz="UTC"))]
    res = bt.run(A, s[np.asarray(mask)].reset_index(drop=True), bt.Config(**C.CFG[c["cfg"]]))
    years = tuple(range(pd.Timestamp(start).year, pd.Timestamp(end).year + (0 if pd.Timestamp(end).month == 1 else 1)))
    r = C.evaluate_trades(res["trades"], res, years)
    r["pass"] = C.gates(r, years)
    return r, res["trades"]


def run():
    import holdout
    import vault
    cands = json.loads(CAND.read_text(encoding="utf-8"))["candidates"]
    out = []
    for c in cands:
        m1, mi = holdout.load_holdout(c["id"])
        rH, trH = run_one(c, m1, mi, "2019-01-01", "2022-01-01")
        trH.to_csv(ROOT / f"reports/rr3_holdout_{c['id']}_trades.csv", index=False)
        # справочно: 2025–2026 (данные уже видены проектом)
        mB = vault.load_stage_b(c["id"])
        mA = vault.load_stage_a()
        warm = mA[mA.index >= mA.index.max() - pd.Timedelta(days=200)]
        from micro import load_micro
        miB = pd.concat([load_micro()] + [pd.read_parquet(f) for f in sorted((vault.VAULT_DIR / "micro").glob("*.parquet"))])
        rB, _ = run_one(c, pd.concat([warm, mB]).sort_index(), miB.sort_index(), "2025-01-01", "2026-12-01")
        out.append({"id": c["id"], "strategy": c["strategy"], "params": c["params"], "filter": c["filter"],
                    "stageA": c["stageA"], "stageH": rH, "stageB_reference": rB})
        print(c["id"], c["strategy"], "H:", {k: round(v, 3) if isinstance(v, float) else v for k, v in rH.items()})
        print("   B (справочно):", {k: round(v, 3) if isinstance(v, float) else v for k, v in rB.items()})
    (ROOT / "reports/rr3_holdout_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                                           encoding="utf-8")


if __name__ == "__main__":
    {"select": select, "run": run}[sys.argv[1]]()
