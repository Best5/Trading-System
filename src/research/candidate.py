"""Кандидат с ЗАМОРОЖЕННЫМИ параметрами: один и тот же код для этапа A и этапа B.

configs/candidate_A2C.json хранит всё: стратегии, параметры, пороги фильтров (посчитаны по 2022–2023),
выходы, риск. На этапе B ничего не меняется — только данные.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import library as L  # noqa: E402
import combos as C  # noqa: E402
from micro import MicroFeatures  # noqa: E402
from team import Team, TeamParams  # noqa: E402
import tv_popular as TVP  # noqa: E402

PF = lambda x: float(x[x > 0].sum() / -x[x <= 0].sum()) if (x <= 0).any() else 99.0


def load_spec(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(spec: dict, m1: pd.DataFrame, micro_df: pd.DataFrame, use_team: bool = True,
            start: str | None = None):
    """Общая часть бэктеста и живого ассистента: массивы цен, отфильтрованные сигналы, настройки, команда."""
    L.MAX_SL = spec["max_sl"]
    A = bt.M1Arrays(m1)
    if start is not None:
        A.trading_days = A.trading_days[A.trading_days >= pd.Timestamp(start, tz="UTC")]
    ctx = L.Context(m1)
    mf = MicroFeatures(m1, micro_df)
    ctx.micro = micro_df
    env_cache = {}
    sigs, cfgs = {}, {}
    for key, mem in spec["members"].items():
        s = L.STRATEGIES[mem["strategy"]](ctx, **mem["params"])
        t_idx = pd.DatetimeIndex(pd.to_datetime(s.time, utc=True))
        f = mf.build(t_idx, s.side.to_numpy())
        # признаки популярных индикаторов TradingView (Trade Environment Filter, VWAP, KAMA): имя_ТФ, напр. vwap_z_4h
        for rule in mem["filter"]:
            feat = rule.rsplit("_", 1)[0]
            if feat in f.columns:
                continue
            col, tf = feat.rsplit("_", 1)
            if tf not in env_cache:
                env_cache[tf] = TVP.env_score(ctx, tf)
            v = ctx.asof(env_cache[tf][col], t_idx)
            f[feat] = v * s.side.to_numpy() if col in ("env_dir", "vwap_z") else v
        mask = np.ones(len(s), bool)
        if start is not None:
            mask &= (pd.to_datetime(s.time, utc=True) >= pd.Timestamp(start, tz="UTC")).to_numpy()
        for rule, thr in mem["filter"].items():
            feat, op = rule.rsplit("_", 1)
            mask &= (f[feat] <= thr).to_numpy() if op == "le" else (f[feat] >= thr).to_numpy()
        sigs[key] = s[mask].reset_index(drop=True)
        cfgs[key] = bt.Config(**spec["engine"], **mem["engine"])
    team = None
    if use_team:
        tp = dict(spec["team"])
        use_paper = tp.pop("paper", False)
        paper = None
        if use_paper:
            # «бумажные» результаты всех сигналов: риск-менеджеры видят только закрывшиеся к моменту решения
            pcs = []
            for key, s_ in sigs.items():
                pc = dict(spec["engine"], **spec["members"][key]["engine"], single_position=False,
                          kill_switch=False, daily_loss_limit_pct=100)
                pcs.append(bt.run(A, s_, bt.Config(**pc))["trades"])
            paper = pd.concat(pcs, ignore_index=True)
        team = Team(ctx, TeamParams(**tp), paper=paper)
    return A, sigs, cfgs, team, ctx


def run_candidate(spec: dict, m1: pd.DataFrame, micro_df: pd.DataFrame, use_team: bool = True,
                  start: str | None = None) -> dict:
    """start — учитывать сигналы только с этой даты (раньше — разогрев индикаторов)."""
    A, sigs, cfgs, team, _ = prepare(spec, m1, micro_df, use_team, start)
    out = {}
    for key, s_ in sigs.items():
        out[key] = bt.run(A, s_, cfgs[key], gatekeeper=team)
    trades = pd.concat([r["trades"] for r in out.values()], ignore_index=True)
    m = C.portfolio_metrics(trades, A.trading_days, spec["engine"]["initial_equity"])
    y = trades.entry_time.dt.year
    m["pf_by_year"] = {int(k): PF(trades.pnl[y == k]) for k in sorted(y.unique())}
    decisions = pd.concat([r["decisions"].assign(member=k) for k, r in out.items() if len(r["decisions"])],
                          ignore_index=True) if use_team else pd.DataFrame()
    return {"metrics": m, "trades": trades, "decisions": decisions, "members": out}


def gates(m: dict, g: bt.Gates = bt.Gates()) -> dict:
    ok = {
        "win_rate ≥ 59%": m["win_rate"] >= g.min_win_rate,
        "просадка ≤ 8%": m["max_dd"] <= g.max_dd,
        "PF ≥ 2 в каждом году": min(m["pf_by_year"].values()) >= g.min_profit_factor,
        "сделок ≥ 100": m["trades"] >= g.min_trades,
    }
    ok["ПРОЙДЕНО"] = all(ok.values())
    return ok
