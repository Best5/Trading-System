"""Эксперимент: ИИ-фильтр босса (meta-labeling) поверх кандидатов из перебора.

1. Бумажные сделки по всем сигналам каждого кандидата → метки «плюс/минус».
2. Признаки аналитика на момент сигнала.
3. Ежемесячно переобучаемая модель → вероятность выигрыша.
4. Порог вероятности выбирается ТОЛЬКО по 2022–2023, 2024 — контроль.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import data  # noqa: E402
import library as L  # noqa: E402
import combos as C  # noqa: E402
from features import FeatureBuilder  # noqa: E402
from boss_ml import walk_forward_proba  # noqa: E402

TRAIN_END = pd.Timestamp("2024-01-01", tz="UTC")


def load_members(ctx, A):
    info = pd.read_csv(ROOT / "reports/combo_members.csv")
    out, seen = {}, set()
    for r in info.itertuples():
        kw = ast.literal_eval(r.params)
        if pd.notna(r.rr):
            kw["rr"] = r.rr
        sig = L.STRATEGIES[r.strategy](ctx, **kw)
        be = None if pd.isna(r.be_r) else r.be_r
        sig_key = (r.strategy, len(sig), round(float(sig.sl.sum()), 2), round(float(sig.tp.sum()), 2), be)
        if sig_key in seen:
            continue
        seen.add(sig_key)
        out[r.key] = {"sig": sig, "be": be, "strategy": r.strategy, "params": r.params, "rr": r.rr}
    return out


def main():
    m1 = data.load_m1("A")
    A = bt.M1Arrays(m1)
    ctx = L.Context(m1)
    fb = FeatureBuilder(ctx)
    members = load_members(ctx, A)
    rows = []
    for key, mb in members.items():
        cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, be_r=mb["be"], single_position=False)
        paper = bt.run(A, mb["sig"], cfg)["trades"]
        if paper.empty:
            continue
        s = mb["sig"].iloc[paper.sig_k.to_numpy()].reset_index(drop=True)
        f = fb.build(s)
        f["member"] = key
        f["time"] = s.time.to_numpy()
        f["exit_time"] = paper.exit_time.to_numpy()
        f["win"] = (paper.pnl > 0).to_numpy()
        f["r"] = paper.r.to_numpy()
        f["sig_k"] = paper.sig_k.to_numpy()
        rows.append(f)
    P = pd.concat(rows, ignore_index=True)
    feat_cols = [c for c in P.columns if c not in ("member", "time", "exit_time", "win", "r", "sig_k")]
    P["p"] = walk_forward_proba(P[feat_cols], P["win"], P["time"], P["exit_time"], P["member"])
    P.to_parquet(ROOT / "reports/meta_paper.parquet")

    # качество модели на бумаге: средний R по корзинам вероятности
    t = pd.to_datetime(P.time, utc=True)
    P["period"] = np.where(t < TRAIN_END, "train", "valid")
    P["bucket"] = pd.cut(P.p, [0, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 1.0])
    print(P.dropna(subset=["p"]).groupby(["period", "bucket"], observed=True)
          .agg(n=("r", "size"), wr=("win", "mean"), exp_r=("r", "mean")).round(3).to_string())
    print("\nсигналов без прогноза (первые месяцы):", int(P.p.isna().sum()), "из", len(P))


if __name__ == "__main__":
    main()
