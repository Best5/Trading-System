"""Бэктест замороженных стратегий на заданном окне (по запросу пользователя).

Запуск: python3 research_own1/backtest_window.py 2026-01-01 2026-02-12
- Капитал $50 000 на начало окна, сделки, открытые в окне (закрываются по своим правилам).
- Разогрев индикаторов: данные с 2025-01-01.
- Для сравнения — тот же прогон за весь доступный 2026 год (по 30.11.2026).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src/research", "src/data", "research_own1"):
    sys.path.insert(0, str(ROOT / p))
import candidate as K  # noqa: E402
from common import Market  # noqa: E402
from discovery import load_discovery  # noqa: E402
import overnight as od  # noqa: E402

ET = "America/New_York"
EQ0 = 50_000.0


def window_metrics(t: pd.DataFrame, pnl_col="pnl") -> dict:
    if t.empty:
        return {"trades": 0}
    p = t[pnl_col].to_numpy()
    w, l = p[p > 0], p[p <= 0]
    eq = EQ0 + np.cumsum(p)
    peak = np.maximum.accumulate(np.concatenate([[EQ0], eq]))
    dd = ((peak[1:] - eq) / peak[1:]).max()
    return {"trades": len(p), "win_rate": len(w) / len(p), "pf": w.sum() / max(-l.sum(), 1e-9),
            "payoff": (w.mean() / -l.mean()) if len(w) and len(l) else float("nan"),
            "net_usd": float(p.sum()), "max_dd_closed": float(max(dd, 0)), "best": float(p.max()), "worst": float(p.min())}


def main(start: str, end: str):
    t0 = pd.Timestamp(start, tz=ET)
    t1 = pd.Timestamp(end, tz=ET) + pd.Timedelta(days=1)      # конец дня включительно (по Нью-Йорку)
    ytd_end = pd.Timestamp("2026-11-30", tz=ET)               # данные есть по 30.11.2026
    m1, micro = load_discovery(f"бэктест по запросу пользователя: окно {start}…{end} (OD1, A2C, A2CT), только отчёт", True)
    m1 = m1[m1.index >= pd.Timestamp("2025-01-01", tz="UTC")]
    micro = micro[micro.index >= pd.Timestamp("2025-01-01", tz="UTC")]
    out, trades_all = {}, {}

    # --- OD1 «ночной дрейф» (заморожен в configs/candidate_OWN1_OD1.json)
    mk = Market(m1)
    for label, swap in (("OD1 без свопа", 0.0), ("OD1 со свопом −45.5", -45.5)):
        for per, a, b in (("окно", t0, t1), ("2026 янв–ноя", t0, ytd_end)):
            tr = od.trades(mk, "OD1", "F0", a.tz_convert("UTC"), b.tz_convert("UTC"))
            od.SWAP_LONG = swap
            e = od.equity_sim(tr)
            e["strategy"] = label
            m = window_metrics(e)
            m["max_dd_intra"] = float(e.dd_intra.max()) if len(e) else 0.0
            out[(label, per)] = m
            trades_all[(label, per)] = e

    # --- A2C и A2CT (A2C + активная AI-команда)
    for cid, label in (("A2C", "A2C"), ("A2CT", "A2C + AI-команда")):
        spec = K.load_spec(ROOT / f"configs/candidate_{cid}.json")
        r = K.run_candidate(spec, m1, micro, use_team=True, start=start)
        t = r["trades"].sort_values("exit_time").reset_index(drop=True)
        vet = r["decisions"]
        for per, a, b in (("окно", t0, t1), ("2026 янв–ноя", t0, ytd_end)):
            tw = t[(t.entry_time >= a) & (t.entry_time < b)].copy()
            tw["strategy"] = label
            m = window_metrics(tw)
            if len(vet):
                dv = vet[(pd.to_datetime(vet.time, utc=True) >= a) & (pd.to_datetime(vet.time, utc=True) < b)] if "time" in vet else vet
                m["vetoes"] = int((~dv.approved).sum()) if "approved" in dv else None
            if len(tw):
                m["last_exit"] = str(tw.exit_time.max())
            out[(label, per)] = m
            trades_all[(label, per)] = tw

    rows = [{"стратегия": k[0], "период": k[1], **v} for k, v in out.items()]
    df = pd.DataFrame(rows)
    rep = ROOT / "reports/window_2026"
    rep.mkdir(parents=True, exist_ok=True)
    df.to_csv(rep / f"summary_{start}_{end}.csv", index=False)
    for (s, per), t in trades_all.items():
        if per == "окно":
            t.to_csv(rep / f"trades_{s.replace(' ', '_').replace('+', 'plus')}_{start}_{end}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())

    # рынок в окне (mid по данным Exness)
    w = m1[(m1.index >= t0.tz_convert("UTC")) & (m1.index < t1.tz_convert("UTC"))]
    mid = (w.bid_close + w.ask_close) / 2
    hi, lo = (w.bid_high + w.ask_high) / 2, (w.bid_low + w.ask_low) / 2
    d = mid.resample("1D").last().dropna()
    print("\nРЫНОК:", f"открытие {mid.iloc[0]:.2f} ({mid.index[0]}), закрытие {mid.iloc[-1]:.2f} ({mid.index[-1]}), "
          f"максимум {hi.max():.2f} ({hi.idxmax()}), минимум {lo.min():.2f} ({lo.idxmin()})")
    dr = d.pct_change().dropna()
    print("крупнейшие дневные движения:", {str(k.date()): round(v * 100, 2) for k, v in dr.reindex(dr.abs().sort_values(ascending=False).index[:4]).items()})
    print("медианный спред, $:", round(float(w.spread_mean.median()), 3), " средний дневной диапазон, $:",
          round(float((hi.resample('1D').max() - lo.resample('1D').min()).dropna().mean()), 2))

    # кривая P&L по дням (для графика)
    curves = {}
    days = pd.date_range(t0.date(), (t1 - pd.Timedelta(days=1)).date(), freq="D")
    for key in (("OD1 без свопа", "окно"), ("A2C", "окно"), ("A2C + AI-команда", "окно"), ("OD1 со свопом −45.5", "окно")):
        t = trades_all[key]
        if len(t):
            ex = pd.to_datetime(t.exit_time, utc=True).dt.tz_convert(ET).dt.normalize().dt.tz_localize(None)
            s = t.pnl.groupby(ex).sum().reindex(days, fill_value=0).cumsum()
        else:
            s = pd.Series(0.0, index=days)
        curves[key[0]] = [round(float(x), 0) for x in s.to_numpy()]
    (rep / f"curves_{start}_{end}.json").write_text(json.dumps({"days": [str(x.date()) for x in days], **curves}, ensure_ascii=False), encoding="utf-8")
    for k, t in trades_all.items():
        if k[1] == "окно" and len(t):
            cols = [c for c in ("entry_time", "exit_time", "side", "tag", "lots", "pnl", "reason") if c in t.columns]
            print(f"\n== {k[0]}: сделки окна")
            print(t[cols].round(2).to_string(max_rows=60))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
