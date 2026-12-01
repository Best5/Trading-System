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
    force_close: str | None = "20:45"   # UTC; None — перенос через ночь (swing)
    max_hold_min: int = 7200            # swing: максимум минут в сделке (5 суток)
    swap_long_usd: float = -45.5        # $ за лот за ночь (консервативно; 0 — счёт без свопов)
    swap_short_usd: float = -12.2
    rollover_hour: int = 21             # UTC; ночь среды считается трижды
    max_stale_min: int = 5           # сигнал «протух», если первая доступная минута позже
    daily_loss_limit_pct: float = 2.0   # стоп торговли на день
    dd_halve_risk_pct: float = 5.0      # при такой просадке риск уменьшается вдвое
    dd_stop_pct: float = 7.5            # аварийная остановка торговли
    kill_switch: bool = True            # False — для исследования: торговля не останавливается
    be_r: float | None = None           # перенос стопа в безубыток после хода на be_r × стоп
    be_offset: float = 0.10             # новый стоп = вход ± be_offset ($/унцию)
    single_position: bool = True        # False — «бумажный» режим: каждый сигнал отдельно
    reentry_same_minute: bool = False   # True — переворот: новый вход на минуте закрытия прошлой сделки
    # управление выходом (можно переопределить колонками сигнала с теми же именами)
    tp1_r: float | None = None          # частичная фиксация на tp1_r × стоп
    tp1_frac: float = 0.5               # доля позиции, закрываемая на tp1
    be_after_tp1: bool = True           # после tp1 стоп остатка — в безубыток
    trail_start_r: float | None = None  # трейлинг включается после хода на trail_start_r × стоп
    trail_r: float = 1.0                # дистанция трейлинга в долях стопа
    # вход
    entry_mode: str = "market"          # "market" или "limit"
    limit_off_r: float = 0.2            # лимит на limit_off_r × стоп лучше цены сигнала
    limit_wait: int = 30                # минут ждать исполнения лимита


EXIT_KEYS = ("be_r", "be_offset", "tp1_r", "tp1_frac", "be_after_tp1", "trail_start_r", "trail_r",
             "entry_mode", "limit_off_r", "limit_wait")


@dataclass
class Gates:
    # планки после решения 01.12.2026: PF ≥ 2 (в каждом году), меньше сделок вместо ежедневности
    min_win_rate: float = 0.59
    max_dd: float = 0.08
    min_profit_factor: float = 2.0
    min_trades: int = 100
    require_activity: bool = False   # условие «ежедневно или $100–500/день» снято владельцем
    min_day_coverage: float = 0.90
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


def _rollovers(t0: pd.Timestamp, t1: pd.Timestamp, hour: int) -> int:
    """Число переносов через ночь между t0 и t1 (среда считается за три)."""
    if t1 <= t0:
        return 0
    first = t0.normalize() + pd.Timedelta(hours=hour)
    if first <= t0:
        first += pd.Timedelta(days=1)
    if first > t1:
        return 0
    days = pd.date_range(first, t1, freq="D")
    days = days[days.weekday < 5]
    return int(len(days) + 2 * (days.weekday == 2).sum())


def _first_true_from(mask: np.ndarray, start: int) -> int:
    h = _first_true(mask[start:])
    return h + start if h >= 0 else -1


def _simulate(a: M1Arrays, i: int, j_end: int, side: int, sl_d: float, tp_d: float, opt: dict, cfg):
    """Исполнение одной сделки. Всё считается в «длинных» координатах x = side × цена:
    для продажи берутся цены ask со знаком минус, так одна логика обслуживает обе стороны.

    Линия стопа на минуте t зависит только от максимума ЗАКРЫТЫХ минут до t (без заглядывания):
    исходный стоп → безубыток (be_r) → трейлинг (trail_start_r, trail_r) → безубыток после tp1.
    Если стоп и цель задеты в одной минуте — засчитывается стоп.
    Возвращает (fill_i, entry, exit_avg, exit_i, reason, worst_x, pnl_per_oz) или None.
    """
    slip = cfg.slippage
    N = len(a.t)
    sgn = 1.0 if side > 0 else -1.0

    def ex_side(lo, hi):
        """Окно цен стороны выхода [lo, hi) в «длинных» координатах."""
        if side > 0:
            return a.bid_high[lo:hi], a.bid_low[lo:hi], a.bid_open[lo:hi]
        return -a.ask_low[lo:hi], -a.ask_high[lo:hi], -a.ask_open[lo:hi]

    def open_at(t):
        t = min(t, N - 1)
        return a.bid_open[t] if side > 0 else -a.ask_open[t]

    # --- вход (сторона входа: ask для покупки, bid для продажи)
    eo_i = a.ask_open[i] if side > 0 else -a.bid_open[i]
    if opt.get("limit_price") is not None:
        # лимит на абсолютной цене (ICT: граница FVG, OTE); отмена, если цель достигнута раньше
        lim = sgn * float(opt["limit_price"])
        stop_t = min(j_end, i + int(opt["limit_wait"]))
        el = a.ask_low[i:stop_t] if side > 0 else -a.bid_high[i:stop_t]
        k = _first_true(el <= lim)
        if opt.get("cancel_on_target", True):
            hx, _, _ = ex_side(i, stop_t)
            kt = _first_true(hx >= lim + tp_d)
            if kt >= 0 and (k < 0 or kt < k):
                return None
        if k < 0:
            return None
        s = i + k
        eo_s = a.ask_open[s] if side > 0 else -a.bid_open[s]
        entry = min(lim, eo_s)
        ref = lim
    elif opt["entry_mode"] == "limit":
        lim = eo_i - opt["limit_off_r"] * sl_d
        stop_t = min(j_end, i + int(opt["limit_wait"]))
        el = a.ask_low[i:stop_t] if side > 0 else -a.bid_high[i:stop_t]
        k = _first_true(el <= lim)
        if k < 0:
            return None
        s = i + k
        eo_s = a.ask_open[s] if side > 0 else -a.bid_open[s]
        entry = min(lim, eo_s)
        ref = entry
    else:
        s = i
        entry = eo_i + slip
        ref = entry
    e = min(max(j_end, s + 1), N)
    Hs, Ls, Os = ex_side(s, e)
    n = len(Hs)

    sl0 = ref - sl_d   # уровни считаются от цены ордера (для абсолютного лимита) или от входа
    runmax = np.maximum.accumulate(np.r_[entry, Hs[:-1]])  # максимум закрытых минут до t
    stop = np.full(n, sl0)
    be_r = opt["be_r"]
    if be_r is not None:
        stop = np.where(runmax >= entry + be_r * sl_d, np.maximum(stop, entry + opt["be_offset"]), stop)
    if opt["trail_start_r"] is not None:
        tr = runmax - opt["trail_r"] * sl_d
        stop = np.where(runmax >= entry + opt["trail_start_r"] * sl_d, np.maximum(stop, tr), stop)

    def stop_exit(t):
        lvl = stop[t]
        px = lvl if t == 0 else min(lvl, Os[t])
        return px - slip

    def reason_of(t):
        if stop[t] <= sl0 + 1e-9:
            return "SL"
        return "BE" if stop[t] <= entry + opt["be_offset"] + 1e-9 else "TRAIL"

    t_s = _first_true(Ls <= stop)
    tp1_r = opt["tp1_r"]
    tpf = ref + tp_d

    if tp1_r is not None and tp1_r * sl_d < tp_d:
        tp1 = entry + tp1_r * sl_d
        t1 = _first_true(Hs >= tp1)
        if t1 >= 0 and (t_s < 0 or t1 < t_s):
            f = float(opt["tp1_frac"])
            if opt["be_after_tp1"]:
                stop[t1 + 1:] = np.maximum(stop[t1 + 1:], entry + opt["be_offset"])
            t_s2 = _first_true_from(Ls <= stop, t1 + 1)
            t_tp = _first_true_from(Hs >= tpf, t1 + 1)
            if t_s2 >= 0 and (t_tp < 0 or t_s2 <= t_tp):
                x2, xt, rsn = stop_exit(t_s2), t_s2, "TP1+" + reason_of(t_s2)
            elif t_tp >= 0:
                x2, xt, rsn = tpf, t_tp, "TP1+TP"
            else:
                xt, rsn = n, "TP1+TIME"
                x2 = open_at(e)
            pnl = f * (tp1 - entry) + (1 - f) * (x2 - entry)
            worst = min(Ls[: xt + 1].min(), x2) - entry
            exit_avg = entry + pnl
            return s, sgn * entry, sgn * exit_avg, s + xt, rsn, worst, pnl

    t_tp = _first_true(Hs >= tpf)
    if t_s >= 0 and (t_tp < 0 or t_s <= t_tp):
        xt, x, rsn = t_s, stop_exit(t_s), reason_of(t_s)
    elif t_tp >= 0:
        xt, x, rsn = t_tp, tpf, "TP"
    else:
        xt, rsn = n, "TIME"
        x = open_at(e)
    worst = min(Ls[: xt + 1].min(), x) - entry
    return s, sgn * entry, sgn * x, s + xt, rsn, worst, x - entry


def run(
    m1: pd.DataFrame | M1Arrays,
    signals: pd.DataFrame,
    cfg: Config = Config(),
    gatekeeper: Optional[Callable[[pd.Series, dict], tuple]] = None,
) -> dict:
    a = m1 if isinstance(m1, M1Arrays) else M1Arrays(m1)
    sig = signals.sort_values("time").reset_index(drop=True)
    if cfg.force_close:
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
        if cfg.single_position and (i < busy_until or (i == busy_until and not cfg.reentry_same_minute)):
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

        # окно сделки: до принудительного закрытия или max_min
        if cfg.force_close:
            fc = ts.normalize() + pd.Timedelta(hours=fc_h, minutes=fc_m)
            end_t = fc.as_unit("ns").value
        else:
            end_t = a.t[i] + cfg.max_hold_min * NS_MIN
        if "max_min" in row and pd.notna(row.get("max_min")):
            end_t = min(end_t, a.t[i] + int(row["max_min"]) * NS_MIN)
        j_end = min(max(int(np.searchsorted(a.t, end_t, side="left")), i + 1), len(a.t) - 1)

        opt = {k: (row[k] if k in row and pd.notna(row[k]) else getattr(cfg, k)) for k in EXIT_KEYS}
        opt["limit_price"] = row["limit_price"] if "limit_price" in row and pd.notna(row["limit_price"]) else None
        if "limit_wait" in row and pd.notna(row["limit_wait"]):
            opt["limit_wait"] = row["limit_wait"]
        sim = _simulate(a, i, j_end, side, sl_d, tp_d, opt, cfg)
        if sim is None:
            continue  # лимитный ордер не исполнился
        fill_i, entry, exit_p, xi, reason, worst_x, pnl_oz = sim
        ts = a.index[fill_i]
        sl_p, tp_p = entry - side * sl_d, entry + side * tp_d
        mae = min(worst_x, 0.0) * CONTRACT_OZ * lots
        pnl = pnl_oz * CONTRACT_OZ * lots - cfg.commission_per_lot * lots
        swap = 0.0
        if not cfg.force_close:
            nights = _rollovers(a.index[fill_i], a.index[min(xi, len(a.t) - 1)], cfg.rollover_hour)
            swap = nights * lots * (cfg.swap_long_usd if side > 0 else cfg.swap_short_usd)
            pnl += swap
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
        "activity_or_income": (not g.require_activity) or (m["day_coverage"] >= g.min_day_coverage)
        or (m["avg_daily_usd"] >= g.min_avg_daily_usd),
    }
    checks["passed"] = all(checks.values())
    return checks
