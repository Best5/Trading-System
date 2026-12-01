"""Движок бэктеста на минутных барах bid/ask.

Сигналы приходят таблицей (pandas.DataFrame) с колонками:
    time      — момент, когда сигнал известен (время закрытия бара старшего ТФ), UTC
    side      — +1 покупка, -1 продажа
    sl        — расстояние до стоп-лосса в $ за унцию (> 0)
    tp        — расстояние до тейк-профита в $ за унцию (> 0)
    max_min   — (необязательно) максимум минут в сделке
    tag       — (необязательно) имя стратегии
Любые другие колонки передаются «команде» (gatekeeper) как признаки.

Правила исполнения (консервативные):
- вход на открытии первой минуты не раньше времени сигнала: покупка по ask, продажа по bid,
  плюс проскальзывание;
- стоп и тейк проверяются по bid (длинные) / ask (короткие) внутри каждой минуты;
  если в одной минуте задеты оба — засчитывается СТОП;
- если цена открылась за стопом (гэп) — выход по цене открытия;
- торговля внутри дня: новые входы с 00:00 до 20:00 UTC, принудительное закрытие в 20:45 UTC;
- одна позиция одновременно.
Размер позиции: риск % от текущего капитала / (стоп × 100 унций), шаг лота 0.01.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
import pandas as pd

CONTRACT_OZ = 100.0


@dataclass
class Config:
    initial_equity: float = 50_000.0
    risk_pct: float = 0.5            # % капитала на сделку
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 50.0
    slippage: float = 0.05           # $ за унцию на входе по рынку и на стопе
    commission_per_lot: float = 0.0  # счёт Pro: без комиссии (спред уже в bid/ask)
    entry_start_hour: int = 0        # UTC
    entry_end_hour: int = 20         # UTC, входы до этого часа
    force_close: str = "20:45"       # UTC
    max_stale_min: int = 5           # сигнал «протух», если первая доступная минута позже
    daily_loss_limit_pct: float = 2.0   # стоп торговли на день
    dd_halve_risk_pct: float = 5.0      # при такой просадке риск уменьшается вдвое
    dd_stop_pct: float = 7.5            # аварийная остановка торговли
    kill_switch: bool = True            # False — для исследования: торговля не останавливается
    be_r: float | None = None           # перенос стопа в безубыток после хода на be_r × стоп
    be_offset: float = 0.10             # новый стоп = вход ± be_offset ($/унцию)
    single_position: bool = True        # False — «бумажный» режим: каждый сигнал отдельно


@dataclass
class Gates:
    min_win_rate: float = 0.59
    max_dd: float = 0.08
    min_profit_factor: float = 1.2
    min_trades: int = 150
    min_day_coverage: float = 0.90   # «ежедневно»: сделки в ≥ 90% торговых дней
    min_avg_daily_usd: float = 100.0


class M1Arrays:
    """Минутные бары в виде массивов numpy для быстрого поиска."""

    def __init__(self, m1: pd.DataFrame):
        self.index = m1.index
        self.t = m1.index.as_unit("ns").asi8
        for c in ("bid_open", "bid_high", "bid_low", "ask_open", "ask_high", "ask_low"):
            setattr(self, c, m1[c].to_numpy(dtype=np.float64))
        dates = m1.index.normalize()
        wd = dates.weekday
        self.trading_days = pd.DatetimeIndex(dates[wd < 5].unique())


def _first_true(mask: np.ndarray) -> int:
    if mask.size == 0:
        return -1
    i = int(np.argmax(mask))
    return i if mask[i] else -1


def run(
    m1: pd.DataFrame | M1Arrays,
    signals: pd.DataFrame,
    cfg: Config = Config(),
    gatekeeper: Optional[Callable[[pd.Series, dict], tuple]] = None,
) -> dict:
    a = m1 if isinstance(m1, M1Arrays) else M1Arrays(m1)
    sig = signals.sort_values("time").reset_index(drop=True)
    fc_h, fc_m = map(int, cfg.force_close.split(":"))

    equity = cfg.initial_equity
    peak = equity
    busy_until = -1
    day_key, day_pnl, day_start_eq = None, 0.0, equity
    stopped = False
    trades = []
    decisions = []
    NS_MIN = 60_000_000_000

    sig_t = pd.DatetimeIndex(pd.to_datetime(sig["time"], utc=True)).as_unit("ns").asi8
    entry_idx_all = np.searchsorted(a.t, sig_t, side="left")

    for k in range(len(sig)):
        row = sig.iloc[k]
        i = int(entry_idx_all[k])
        if i >= len(a.t) or stopped:
            continue
        if a.t[i] - sig_t[k] > cfg.max_stale_min * NS_MIN:
            continue
        if cfg.single_position and i <= busy_until:
            continue
        ts = a.index[i]
        if not (cfg.entry_start_hour <= ts.hour < cfg.entry_end_hour) or ts.weekday() >= 5:
            continue

        # новый день — сброс дневного лимита
        dk = ts.date()
        if dk != day_key:
            day_key, day_pnl, day_start_eq = dk, 0.0, equity
        if day_pnl <= -cfg.daily_loss_limit_pct / 100 * day_start_eq:
            continue

        dd_now = (peak - equity) / peak
        if cfg.kill_switch and dd_now * 100 >= cfg.dd_stop_pct:
            stopped = True
            decisions.append({"time": ts, "tag": row.get("tag", ""), "approved": False,
                              "reason": f"аварийная остановка: просадка {dd_now:.1%}"})
            continue

        risk_mult = 1.0
        if gatekeeper is not None:
            ctx = {"equity": equity, "peak": peak, "dd": dd_now, "day_pnl": day_pnl,
                   "open_trades": 0, "time": ts, "trades": trades}
            approved, risk_mult, reason = gatekeeper(row, ctx)
            decisions.append({"time": ts, "tag": row.get("tag", ""), "approved": approved,
                              "risk_mult": risk_mult, "reason": reason})
            if not approved:
                continue
        if dd_now * 100 >= cfg.dd_halve_risk_pct:
            risk_mult *= 0.5

        side = int(row["side"])
        sl_d, tp_d = float(row["sl"]), float(row["tp"])
        if not (sl_d > 0 and tp_d > 0):
            continue
        risk_usd = equity * cfg.risk_pct / 100 * risk_mult
        lots = np.floor(risk_usd / (sl_d * CONTRACT_OZ) / cfg.lot_step) * cfg.lot_step
        lots = float(min(cfg.max_lot, lots))
        if lots < cfg.min_lot:
            continue

        if side > 0:
            entry = a.ask_open[i] + cfg.slippage
            sl_p, tp_p = entry - sl_d, entry + tp_d
        else:
            entry = a.bid_open[i] - cfg.slippage
            sl_p, tp_p = entry + sl_d, entry - tp_d

        # окно сделки: до принудительного закрытия или max_min
        fc = ts.normalize() + pd.Timedelta(hours=fc_h, minutes=fc_m)
        end_t = fc.as_unit("ns").value
        if "max_min" in row and pd.notna(row.get("max_min")):
            end_t = min(end_t, a.t[i] + int(row["max_min"]) * NS_MIN)
        j_end = int(np.searchsorted(a.t, end_t, side="left"))
        j_end = max(j_end, i + 1)
        w = slice(i, min(j_end, len(a.t)))

        if side > 0:
            sl_hits = a.bid_low[w] <= sl_p
            hit_tp = _first_true(a.bid_high[w] >= tp_p)
        else:
            sl_hits = a.ask_high[w] >= sl_p
            hit_tp = _first_true(a.ask_low[w] <= tp_p)
        hit_sl = _first_true(sl_hits)
        be_r = row.get("be_r", cfg.be_r) if "be_r" in row else cfg.be_r
        moved_to_be = False
        if be_r is not None and pd.notna(be_r):
            trig = entry + side * be_r * sl_d
            fav = (a.bid_high[w] >= trig) if side > 0 else (a.ask_low[w] <= trig)
            hb = _first_true(fav)
            # перенос действует только если триггер наступил до стопа и до тейка
            if hb >= 0 and (hit_sl < 0 or hb < hit_sl) and (hit_tp < 0 or hb < hit_tp):
                be_p = entry + side * cfg.be_offset
                rest = slice(w.start + hb + 1, w.stop)
                if side > 0:
                    h2 = _first_true(a.bid_low[rest] <= be_p)
                else:
                    h2 = _first_true(a.ask_high[rest] >= be_p)
                if h2 >= 0:
                    h2 += hb + 1
                if h2 >= 0 and (hit_tp < 0 or h2 < hit_tp):
                    hit_sl, sl_p, moved_to_be = h2, be_p, True
                else:
                    hit_sl = -1  # исходный стоп уже недостижим раньше тейка

        n = w.stop - w.start
        cand = [(hit_sl, 0), (hit_tp, 1)]
        cand = [(h, p) for h, p in cand if h >= 0]
        if cand:
            h, prio = min(cand)  # при равенстве — стоп (prio 0)
            xi = i + h
            if prio == 0:
                reason = "BE" if moved_to_be else "SL"
                if side > 0:
                    px_open = a.bid_open[xi] if h > 0 else sl_p
                    exit_p = min(sl_p, px_open) - cfg.slippage
                else:
                    px_open = a.ask_open[xi] if h > 0 else sl_p
                    exit_p = max(sl_p, px_open) + cfg.slippage
            else:
                reason = "TP"
                exit_p = tp_p
        else:
            xi = min(j_end, len(a.t) - 1)
            reason = "TIME"
            exit_p = a.bid_open[xi] if side > 0 else a.ask_open[xi]
            n = xi - i

        span = slice(i, max(xi, i) + 1)
        if side > 0:
            worst = min(a.bid_low[span].min(), exit_p)
            mae = (worst - entry) * CONTRACT_OZ * lots
        else:
            worst = max(a.ask_high[span].max(), exit_p)
            mae = (entry - worst) * CONTRACT_OZ * lots

        pnl = side * (exit_p - entry) * CONTRACT_OZ * lots - cfg.commission_per_lot * lots
        eq_before = equity
        equity += pnl
        day_pnl += pnl
        trades.append({
            "entry_time": ts, "exit_time": a.index[min(xi, len(a.t) - 1)], "side": side,
            "entry": entry, "exit": exit_p, "sl": sl_p, "tp": tp_p, "lots": lots, "pnl": pnl,
            "r": pnl / (sl_d * CONTRACT_OZ * lots), "mae": min(mae, 0.0), "reason": reason,
            "tag": row.get("tag", ""), "eq_before": eq_before, "eq_after": equity,
            "peak_before": peak, "sig_k": k,
        })
        peak = max(peak, equity)
        busy_until = xi

    tr = pd.DataFrame(trades)
    return {"trades": tr, "decisions": pd.DataFrame(decisions), "cfg": asdict(cfg),
            "trading_days": a.trading_days}


def metrics(res: dict, cfg: Config | None = None) -> dict:
    tr = res["trades"]
    days = res["trading_days"]
    init = res["cfg"]["initial_equity"]
    if tr.empty:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net": 0.0, "max_dd": 0.0,
                "day_coverage": 0.0, "avg_daily_usd": 0.0, "return_pct": 0.0}
    wins = tr.pnl > 0
    gp, gl = tr.pnl[wins].sum(), -tr.pnl[~wins].sum()
    # просадка: пик до сделки против худшей точки внутри сделки и после неё
    peak = np.maximum.accumulate(np.r_[init, tr.eq_after.to_numpy()])[:-1]
    low_in = tr.eq_before.to_numpy() + tr.mae.to_numpy()
    low = np.minimum(low_in, tr.eq_after.to_numpy())
    dd = float(np.max((peak - low) / peak))
    traded_days = tr.entry_time.dt.normalize().unique()
    coverage = len(traded_days) / max(1, len(days))
    net = float(tr.pnl.sum())
    return {
        "trades": int(len(tr)),
        "win_rate": float(wins.mean()),
        "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
        "net": net,
        "return_pct": net / init * 100,
        "max_dd": dd,
        "day_coverage": coverage,
        "avg_daily_usd": net / max(1, len(days)),
        "avg_r": float(tr.r.mean()),
        "trades_per_day": len(tr) / max(1, len(days)),
    }


def check_gates(m: dict, g: Gates = Gates()) -> dict:
    checks = {
        "win_rate": m["win_rate"] >= g.min_win_rate,
        "max_dd": m["max_dd"] <= g.max_dd,
        "profit_factor": m["profit_factor"] >= g.min_profit_factor,
        "min_trades": m["trades"] >= g.min_trades,
        "activity_or_income": (m["day_coverage"] >= g.min_day_coverage)
        or (m["avg_daily_usd"] >= g.min_avg_daily_usd),
    }
    checks["passed"] = all(checks.values())
    return checks
