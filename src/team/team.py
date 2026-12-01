"""«Команда» принятия решений по каждой сделке.

Порядок: Аналитик → Менеджер новостей → Трейдер (сигнал стратегии с SL/TP) →
Менеджер капитала (лимиты в движке) → дебаты Риск-менеджеров A и B → Главный босс.

Все роли детерминированы и используют только информацию, известную на момент сигнала.
Решение и аргументы каждой стороны записываются в журнал (decisions в результате движка).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from news_calendar import NewsManager

MEAN_REVERSION = {"asian_fakeout", "prev_day_sweep", "pivot_fade", "rsi2", "bb_fade"}


@dataclass
class TeamParams:
    news_veto: bool = True
    news_scale: float = 1.0
    approve_threshold: float = 0.0     # босс одобряет, если (B − A) ≥ порога
    vol_hi_pct: float = 0.90           # «слишком высокая» волатильность (перцентиль ATR H1)
    vol_lo_pct: float = 0.10           # «мёртвый» рынок
    spread_max: float = 0.40           # $ за унцию
    streak_limit: int = 3              # серия убытков стратегии
    rolling_n: int = 30                # окно оценки стратегии по последним сделкам
    size_by_conviction: bool = True    # босс меняет риск 0.5×–1.5× по силе аргументов


class Analyst:
    """Режим рынка: тренд H1, ADX, перцентиль волатильности, спред."""

    def __init__(self, ctx):
        import indicators as ind
        h = ctx.tf("1h")
        self.ctx = ctx
        self.trend = ctx.htf_trend("1h")
        self.adx = ind.adx(h)
        atr = h["atr14"]
        self.vol_pct = atr.rolling(500, min_periods=100).rank(pct=True)
        m1 = ctx.m1
        self.spread = m1["spread_mean"]

    def view(self, t: pd.Timestamp) -> dict:
        idx = pd.DatetimeIndex([t])
        a = self.ctx.asof
        sp_i = self.spread.index.searchsorted(t, side="left") - 1
        return {
            "trend": float(a(self.trend, idx)[0]),
            "adx": float(a(self.adx, idx)[0]),
            "vol_pct": float(a(self.vol_pct, idx)[0]),
            "spread": float(self.spread.iloc[max(sp_i, 0)]),
        }


class Team:
    def __init__(self, ctx, params: TeamParams = TeamParams(), paper: pd.DataFrame | None = None):
        """paper — «бумажные» результаты всех сигналов (движок с single_position=False).
        Риск-менеджеры видят только те, что закрылись до момента решения."""
        self.p = params
        self.analyst = Analyst(ctx)
        self.news = NewsManager(params.news_scale)
        self._paper = {}
        if paper is not None and len(paper):
            for tag, g in paper.sort_values("exit_time").groupby("tag"):
                self._paper[tag] = (g.exit_time.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"),
                                    g.r.to_numpy(), (g.pnl > 0).to_numpy())

    def history(self, tag: str, t: pd.Timestamp, ctx_eng: dict, n: int):
        """Последние n закрытых сделок стратегии к моменту t: (r, win)."""
        if tag in self._paper:
            ex, r, w = self._paper[tag]
            k = np.searchsorted(ex, t.tz_convert("UTC").tz_localize(None).to_datetime64(), side="left")
            return r[max(0, k - n):k], w[max(0, k - n):k]
        mine = [x for x in ctx_eng["trades"] if x["tag"] == tag][-n:]
        return np.array([x["r"] for x in mine]), np.array([x["pnl"] > 0 for x in mine])

    # --- риск-менеджер A: аргументы против
    def risk_a(self, sig, view, ctx_eng) -> tuple[float, list[str]]:
        p, pts, why = self.p, 0.0, []
        mr = sig.get("tag", "") in MEAN_REVERSION
        if not mr and view["trend"] and np.sign(view["trend"]) != sig["side"]:
            pts += 1; why.append("против тренда H1")
        if view["vol_pct"] == view["vol_pct"] and view["vol_pct"] > p.vol_hi_pct:
            pts += 1; why.append(f"волатильность {view['vol_pct']:.0%}")
        if view["spread"] > p.spread_max:
            pts += 1; why.append(f"спред {view['spread']:.2f}")
        if self.news.minutes_to_next(ctx_eng["time"]) < 120:
            pts += 0.5; why.append("новости в ближайшие 2 ч")
        r, w = self.history(sig.get("tag", ""), ctx_eng["time"], ctx_eng, p.rolling_n)
        streak = 0
        for x in w[::-1]:
            if x:
                break
            streak += 1
        if streak >= p.streak_limit:
            pts += 1; why.append(f"серия убытков {streak}")
        if ctx_eng["dd"] > 0.04:
            pts += 1; why.append(f"просадка {ctx_eng['dd']:.1%}")
        if len(w) >= 10 and w.mean() < 0.5:
            pts += 1; why.append(f"стратегия слабеет (WR {w.mean():.0%})")
        return pts, why

    # --- риск-менеджер B: аргументы за
    def risk_b(self, sig, view, ctx_eng) -> tuple[float, list[str]]:
        p, pts, why = self.p, 0.0, []
        mr = sig.get("tag", "") in MEAN_REVERSION
        if view["trend"] and np.sign(view["trend"]) == sig["side"]:
            pts += 1; why.append("по тренду H1")
        if mr and view["adx"] == view["adx"] and view["adx"] < 20:
            pts += 0.5; why.append("флэт подходит для возврата")
        vp = view["vol_pct"]
        if vp == vp and p.vol_lo_pct <= vp <= 0.8:
            pts += 0.5; why.append("волатильность в норме")
        r, _ = self.history(sig.get("tag", ""), ctx_eng["time"], ctx_eng, p.rolling_n)
        if len(r) >= 10:
            exp = float(np.mean(r))
            if exp > 0:
                pts += 1; why.append(f"стратегия в плюсе ({exp:+.2f}R)")
        if sig["tp"] >= sig["sl"]:
            pts += 0.5; why.append("прибыль ≥ риска")
        return pts, why

    # --- главный босс
    def __call__(self, sig: pd.Series, ctx_eng: dict):
        t = ctx_eng["time"]
        if self.p.news_veto:
            ev = self.news.blackout(t)
            if ev:
                return False, 0.0, f"НОВОСТИ: окно {ev} — запрет"
        view = self.analyst.view(t)
        a, wa = self.risk_a(sig, view, ctx_eng)
        b, wb = self.risk_b(sig, view, ctx_eng)
        score = b - a
        approved = score >= self.p.approve_threshold
        mult = float(np.clip(1 + 0.25 * score, 0.5, 1.5)) if self.p.size_by_conviction else 1.0
        verdict = "ОДОБРЕНО" if approved else "ЗАПРЕТ"
        reason = f"{verdict} (за {b:.1f} / против {a:.1f}); за: {', '.join(wb) or '—'}; против: {', '.join(wa) or '—'}"
        return approved, mult, reason
