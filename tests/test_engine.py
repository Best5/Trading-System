"""Проверки движка на искусственных минутках с заранее известным исходом."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "engine"))
import backtest as bt  # noqa: E402
from data import resample  # noqa: E402

SPREAD = 0.2


def make_m1(path, start="2024-03-04 08:00"):
    """path: список bid-цен закрытия; high/low = ±0.1 от open/close."""
    idx = pd.date_range(start, periods=len(path), freq="1min", tz="UTC")
    c = np.array(path, dtype=float)
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) + 0.1
    lo = np.minimum(o, c) - 0.1
    df = pd.DataFrame({"bid_open": o, "bid_high": hi, "bid_low": lo, "bid_close": c}, index=idx)
    for k in ("open", "high", "low", "close"):
        df[f"ask_{k}"] = df[f"bid_{k}"] + SPREAD
    df["spread_mean"] = SPREAD
    df["spread_max"] = SPREAD
    df["ticks"] = 10
    return df


def sig(time, side, sl, tp, **kw):
    return pd.DataFrame([{"time": pd.Timestamp(time), "side": side, "sl": sl, "tp": tp, **kw}])


CFG = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0)


def test_long_tp():
    m1 = make_m1([2000] * 5 + list(np.linspace(2000, 2010, 20)) + [2010] * 5)
    res = bt.run(m1, sig("2024-03-04 08:05", 1, 5.0, 5.0), CFG)
    t = res["trades"].iloc[0]
    assert t.reason == "TP", t
    assert abs(t.entry - (2000 + SPREAD)) < 1e-9          # вход по ask
    assert abs(t.lots - 0.2) < 1e-9                       # 1% от 10 000 = $100 / ($5 × 100)
    assert abs(t.pnl - 100.0) < 1e-6


def test_long_sl_and_short_uses_ask():
    m1 = make_m1([2000] * 5 + list(np.linspace(2000, 1990, 20)) + [1990] * 5)
    t = bt.run(m1, sig("2024-03-04 08:05", 1, 5.0, 5.0), CFG)["trades"].iloc[0]
    assert t.reason == "SL" and abs(t.pnl + 100.0) < 1e-6
    t = bt.run(m1, sig("2024-03-04 08:05", -1, 5.0, 5.0), CFG)["trades"].iloc[0]
    assert t.reason == "TP" and abs(t.entry - 2000.0) < 1e-9  # продажа по bid
    # тейк короткой сделки проверяется по ask: ask_low <= 1995 значит bid <= 1994.8
    assert t.exit == 1995.0


def test_both_hit_same_minute_counts_stop():
    path = [2000] * 6 + [2000] * 3
    m1 = make_m1(path)
    m1.iloc[7, m1.columns.get_loc("bid_high")] = 2010
    m1.iloc[7, m1.columns.get_loc("bid_low")] = 1990
    m1.iloc[7, m1.columns.get_loc("ask_high")] = 2010 + SPREAD
    m1.iloc[7, m1.columns.get_loc("ask_low")] = 1990 + SPREAD
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 5.0), CFG)["trades"].iloc[0]
    assert t.reason == "SL"


def test_gap_through_stop_exits_at_open():
    path = [2000] * 6 + [2000, 2000]
    m1 = make_m1(path + [1980, 1980])
    m1.iloc[8, m1.columns.get_loc("bid_open")] = 1980
    m1.iloc[8, m1.columns.get_loc("bid_high")] = 1980.1
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 5.0), CFG)["trades"].iloc[0]
    assert t.reason == "SL" and t.exit == 1980.0


def test_force_close_and_no_late_entries():
    m1 = make_m1([2000] * 120, start="2024-03-04 20:00")
    assert bt.run(m1, sig("2024-03-04 20:10", 1, 5.0, 5.0), CFG)["trades"].empty  # после 20:00
    m1 = make_m1([2000] * 120, start="2024-03-04 19:30")
    t = bt.run(m1, sig("2024-03-04 19:40", 1, 5.0, 5.0), CFG)["trades"].iloc[0]
    assert t.reason == "TIME" and t.exit_time == pd.Timestamp("2024-03-04 20:45", tz="UTC")


def test_resample_has_no_lookahead():
    m1 = make_m1(list(np.arange(30, dtype=float) + 2000))
    h = resample(m1, "15min")
    # бар с меткой 08:15 содержит минуты 08:00–08:14, его close = цена минуты 08:14
    assert h.loc[pd.Timestamp("2024-03-04 08:15", tz="UTC"), "close"] == 2014.0


def test_one_position_at_a_time():
    m1 = make_m1([2000] * 60)
    s = pd.concat([sig("2024-03-04 08:05", 1, 5.0, 5.0, max_min=30),
                   sig("2024-03-04 08:10", 1, 5.0, 5.0, max_min=30)])
    assert len(bt.run(m1, s, CFG)["trades"]) == 1


def test_drawdown_counts_open_trade_low():
    path = [2000] * 5 + list(np.linspace(2000, 1996, 10)) + list(np.linspace(1996, 2010, 20))
    m1 = make_m1(path)
    res = bt.run(m1, sig("2024-03-04 08:05", 1, 5.0, 10.0), CFG)
    m = bt.metrics(res)
    assert m["win_rate"] == 1.0 and m["max_dd"] > 0.007  # было −$84 по ходу сделки


def test_breakeven():
    # цена +4 (триггер 0.5R при стопе 5 = +2.5), затем падает ниже входа
    path = [2000] * 6 + list(np.linspace(2000, 2004, 8)) + list(np.linspace(2004, 1990, 15))
    m1 = make_m1(path)
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0, be_r=0.5, be_offset=0.1)
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 10.0), cfg)["trades"].iloc[0]
    assert t.reason == "BE" and abs(t.exit - (t.entry + 0.1)) < 1e-9 and t.pnl > 0
    # без безубытка та же сделка закрывается по стопу
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 10.0), CFG)["trades"].iloc[0]
    assert t.reason == "SL"


def test_partial_then_breakeven():
    # +6 (tp1 = 1R при стопе 5), затем возврат ниже входа: половина +5, половина ≈ 0
    path = [2000] * 6 + list(np.linspace(2000, 2006, 8)) + list(np.linspace(2006, 1990, 20))
    m1 = make_m1(path)
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0, tp1_r=1.0, tp1_frac=0.5,
                    be_offset=0.1)
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 15.0), cfg)["trades"].iloc[0]
    assert t.reason == "TP1+BE", t.reason
    entry = 2000 + SPREAD
    expect = 0.5 * 5.0 + 0.5 * 0.1
    assert abs((t.exit - entry) - expect) < 1e-9


def test_trailing_stop():
    # рост на +10, затем откат на 4: трейлинг 1R (=$3) от максимума, включается после +1R
    path = [2000] * 6 + list(np.linspace(2000, 2010, 11)) + list(np.linspace(2010, 2000, 11))
    m1 = make_m1(path)
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0, trail_start_r=1.0, trail_r=1.0)
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 3.0, 50.0), cfg)["trades"].iloc[0]
    assert t.reason == "TRAIL" and t.pnl > 0
    # стоп = максимум закрытых минут (2010.1) − 3 = 2007.1
    assert abs(t.exit - 2007.1) < 1e-6, t.exit


def test_limit_entry_fill_and_miss():
    # лимит на 0.2R = $1 ниже ask: цена опускается на 2 — исполнение по лимиту
    path = [2000] * 6 + [1999, 1998, 1998] + list(np.linspace(1998, 2010, 12))
    m1 = make_m1(path)
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.05, entry_mode="limit",
                    limit_off_r=0.2, limit_wait=10)
    t = bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 5.0), cfg)["trades"].iloc[0]
    assert abs(t.entry - (2000 + SPREAD - 1.0)) < 1e-9 and t.reason == "TP"
    # цена не опускается — лимит не исполнен, сделки нет
    m1 = make_m1([2000] * 6 + list(np.linspace(2000, 2010, 15)))
    assert bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 5.0), cfg)["trades"].empty


def test_rollovers_and_swing_swap():
    T = lambda s: pd.Timestamp(s, tz="UTC")
    assert bt._rollovers(T("2024-03-04 10:00"), T("2024-03-04 20:00"), 21) == 0  # внутри дня
    assert bt._rollovers(T("2024-03-04 10:00"), T("2024-03-05 10:00"), 21) == 1  # пн→вт
    assert bt._rollovers(T("2024-03-06 10:00"), T("2024-03-07 10:00"), 21) == 3  # среда ×3
    # swing: позиция переживает 20:45 и платит своп за ночь
    m1 = make_m1([2000] * 6 + [2000] * 900, start="2024-03-04 19:30")
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0, force_close=None,
                    max_hold_min=600, swap_long_usd=-50.0)
    t = bt.run(m1, sig("2024-03-04 19:36", 1, 5.0, 5.0), cfg)["trades"].iloc[0]
    assert t.reason == "TIME" and t.exit_time > pd.Timestamp("2024-03-04 21:00", tz="UTC")
    assert abs(t.pnl - (-SPREAD * 100 * t.lots - 50.0 * t.lots)) < 1e-6


def test_absolute_limit_and_cancel_on_target():
    # лимит на покупку 1997 (ask), стоп 5 и цель 6 от цены ордера
    path = [2000] * 6 + list(np.linspace(2000, 1996, 5)) + list(np.linspace(1996, 2005, 10))
    m1 = make_m1(path)
    cfg = bt.Config(initial_equity=10_000, risk_pct=1.0, slippage=0.0)
    s = sig("2024-03-04 08:06", 1, 5.0, 6.0, limit_price=1997.0, limit_wait=30)
    t = bt.run(m1, s, cfg)["trades"].iloc[0]
    assert t.entry == 1997.0 and t.reason == "TP" and abs(t.exit - 2003.0) < 1e-9
    # цена сразу уходит к цели, не коснувшись лимита — ордер отменяется
    m1 = make_m1([2000] * 6 + list(np.linspace(2000, 2010, 15)))
    assert bt.run(m1, sig("2024-03-04 08:06", 1, 5.0, 6.0, limit_price=1997.0, limit_wait=30), cfg)["trades"].empty


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("OK ", f.__name__)
    print(f"Все {len(fns)} тестов пройдены")
