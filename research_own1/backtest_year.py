"""Бэктест замороженных стратегий за весь 2026 год (по последние доступные данные).

Запуск: python3 research_own1/backtest_year.py
- Капитал $50 000 на 01.01.2026, риск как в конфигах (0.5%).
- OD1: сделки, у которых плановый выход (через 3 ч 10 мин) есть в данных.
- A2C / A2C + AI-команда: позиция, не закрытая к концу данных, оценивается по последней цене и помечается.
- Разогрев индикаторов: данные с 2025-01-01.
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
START = "2026-01-01"


def summary(t: pd.DataFrame, trading_days: int, dd: float) -> dict:
    p = t.pnl.to_numpy()
    w, l = p[p > 0], p[p <= 0]
    days_with = t.entry_time.dt.tz_convert(ET).dt.normalize().nunique()
    return {"сделок": len(p), "win_rate": len(w) / len(p), "profit_factor": w.sum() / max(-l.sum(), 1e-9),
            "средний выигрыш / проигрыш": w.mean() / -l.mean() if len(w) and len(l) else np.nan,
            "итог_usd": float(p.sum()), "доходность_%": float(p.sum() / EQ0 * 100), "макс_просадка_%": dd * 100,
            "usd_в_торговый_день": float(p.sum() / trading_days), "дней_со_сделками_%": days_with / trading_days * 100,
            "лучшая": float(p.max()), "худшая": float(p.min())}


def main():
    m1, micro = load_discovery("бэктест по запросу пользователя: весь 2026 (01.01–последние данные), OD1/A2C/A2CT, только отчёт")
    m1 = m1[m1.index >= pd.Timestamp("2025-01-01", tz="UTC")]
    micro = micro[micro.index >= pd.Timestamp("2025-01-01", tz="UTC")]
    last_ts = m1.index.max()
    t0 = pd.Timestamp(START, tz=ET)
    y26 = m1[m1.index >= t0.tz_convert("UTC")]
    bars_per_day = y26.groupby(y26.index.tz_convert(ET).normalize()).size()
    trading_days = int((bars_per_day >= 600).sum())
    print(f"Данные 2026: {y26.index.min()} → {last_ts}, торговых дней: {trading_days}")

    res, trades = {}, {}
    # --- OD1
    mk = Market(m1)
    base = od.trades(mk, "OD1", "F0", t0.tz_convert("UTC"), last_ts)
    base = base[base.entry_time + pd.Timedelta(minutes=190) <= last_ts].reset_index(drop=True)
    for label, swap in (("OD1 без свопа", 0.0), ("OD1 со свопом", -45.5)):
        od.SWAP_LONG = swap
        e = od.equity_sim(base)
        trades[label] = e
        res[label] = summary(e, trading_days, float(e.dd_intra.max()))
        res[label]["открыта_на_конец"] = 0

    # --- A2C и A2C + AI-команда
    for cid, label in (("A2C", "A2C"), ("A2CT", "A2C + AI-команда")):
        spec = K.load_spec(ROOT / f"configs/candidate_{cid}.json")
        r = K.run_candidate(spec, m1, micro, use_team=True, start=START)
        t = r["trades"].sort_values("entry_time").reset_index(drop=True)
        trades[label] = t
        m = r["metrics"]
        res[label] = summary(t, trading_days, float(m["max_dd"]))
        open_end = t[(t.exit_time >= last_ts - pd.Timedelta(minutes=1)) & t.reason.astype(str).str.contains("TIME")]
        res[label]["открыта_на_конец"] = int(len(open_end))
        d = r["decisions"]
        res[label]["запретов_команды"] = int((~d.approved).sum()) if len(d) and "approved" in d else 0
        res[label]["движок_просадка_%"] = float(m["max_dd"]) * 100
        if len(open_end):
            print(f"{label}: на конец данных открыта позиция:", open_end[["entry_time", "side", "tag", "pnl"]].to_dict("records"))

    df = pd.DataFrame(res).T
    rep = ROOT / "reports/year_2026"
    rep.mkdir(parents=True, exist_ok=True)
    df.to_csv(rep / "summary_2026.csv")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())

    # --- по месяцам (по дате закрытия, время Нью-Йорка)
    months = pd.period_range("2026-01", last_ts.tz_convert(ET).strftime("%Y-%m"), freq="M")
    mon = {}
    for label, t in trades.items():
        mm = pd.to_datetime(t.exit_time, utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.to_period("M")
        g = t.groupby(mm).pnl.agg(["sum", "size", lambda s: (s > 0).mean()]).reindex(months)
        g.columns = ["usd", "n", "wr"]
        mon[label] = g
        g.to_csv(rep / f"monthly_{label.replace(' ', '_').replace('+', 'plus')}.csv")
    tab = pd.DataFrame({k: v.usd.fillna(0).round(0) for k, v in mon.items()})
    tab["сделок OD1"] = mon["OD1 без свопа"].n.fillna(0).astype(int)
    tab["сделок A2C"] = mon["A2C"].n.fillna(0).astype(int)
    tab["сделок A2C+команда"] = mon["A2C + AI-команда"].n.fillna(0).astype(int)
    print("\nПО МЕСЯЦАМ, $:\n", tab.to_string())
    (rep / "monthly_2026.json").write_text(json.dumps({"months": [str(m) for m in months],
                                                         **{k: [float(x) for x in v.usd.fillna(0)] for k, v in mon.items()}},
                                                        ensure_ascii=False), encoding="utf-8")
    for label, t in trades.items():
        t.to_csv(rep / f"trades_{label.replace(' ', '_').replace('+', 'plus')}.csv", index=False)

    # --- по сторонам и частям A2C
    for label in ("A2C", "A2C + AI-команда"):
        t = trades[label]
        print(f"\n{label}: по частям", t.groupby("tag").pnl.agg(["size", "sum", lambda s: (s > 0).mean()]).round(2).to_dict("index"))
        print(f"{label}: по сторонам", t.groupby("side").pnl.agg(["size", "sum"]).round(0).to_dict("index"))

    # --- рынок за год
    mid = (y26.bid_close + y26.ask_close) / 2
    hi, lo = (y26.bid_high + y26.ask_high) / 2, (y26.bid_low + y26.ask_low) / 2
    print(f"\nРЫНОК 2026: {mid.iloc[0]:.2f} → {mid.iloc[-1]:.2f} ({(mid.iloc[-1] / mid.iloc[0] - 1) * 100:+.1f}%), "
          f"максимум {hi.max():.2f} ({hi.idxmax().date()}), минимум {lo.min():.2f} ({lo.idxmin().date()}), "
          f"медианный спред ${y26.spread_mean.median():.3f}")
    mclose = mid.resample("ME").last()
    print("закрытия месяцев:", {str(k.date())[:7]: round(float(v), 0) for k, v in mclose.items()})


if __name__ == "__main__":
    main()
