"""Ядро ассистента: модель A2C + AI-команда (configs/candidate_A2CT.json) на живых данных.

Сигналы, фильтры, решения команды и правила выхода — тот же код, что в бэктестах
(src/research/candidate.prepare + src/engine/backtest.run). Ассистент только советует.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in ("src/research", "src/engine", "src/team", "src/strategies"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt  # noqa: E402
import candidate as K  # noqa: E402

TAG_RU = {"rsi2": "RSI(2) H4: откат против короткого рывка по тренду",
          "ema_pullback": "откат к EMA20 H4 по тренду"}
SIDE_RU = {1: "ПОКУПКА", -1: "ПРОДАЖА"}
H4 = pd.Timedelta(hours=4)
MIN = pd.Timedelta(minutes=1)


def _local(ts: pd.Timestamp) -> str:
    loc = ts.tz_convert(datetime.now().astimezone().tzinfo)
    return f"{ts.strftime('%d.%m %H:%M')} UTC ({loc.strftime('%H:%M')} у вас)"


def _fmt(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace(",", " ")


@dataclass
class Advice:
    lines: list = field(default_factory=list)        # (цвет, текст): G зелёный, R красный, Y жёлтый, W белый, B голубой
    state: dict = field(default_factory=dict)        # для индикатора MT5
    new_signals: list = field(default_factory=list)  # для журнала и звукового сигнала

    def add(self, color: str, text: str):
        self.lines.append((color, text))


class Advisor:
    def __init__(self, spec_path: Path, model_start: str = "2026-01-01", risk_pct: float | None = None):
        self.spec = K.load_spec(spec_path)
        self.model_start = model_start
        self.risk_pct = risk_pct if risk_pct is not None else self.spec["engine"]["risk_pct"]
        self.ev = None

    # ------------------------------------------------------------ полный пересчёт (раз в 4 часа)
    def evaluate(self, m1: pd.DataFrame, micro: pd.DataFrame):
        A, sigs, cfgs, team, ctx = K.prepare(self.spec, m1, micro, True, self.model_start)
        res = {k: bt.run(A, s, cfgs[k], gatekeeper=team) for k, s in sigs.items()}
        self.ev = {"A": A, "sigs": sigs, "cfgs": cfgs, "team": team, "res": res, "m1": m1,
                   "last": m1.index.max()}
        return self.ev

    # ------------------------------------------------------------ вспомогательное
    def _member_equity(self, k):
        tr = self.ev["res"][k]["trades"]
        eq0 = self.spec["engine"]["initial_equity"]
        if tr.empty:
            return eq0, eq0
        closed = tr[tr.exit_time < self.ev["last"]]
        eq = float(closed.eq_after.iloc[-1]) if len(closed) else eq0
        peak = max(eq0, float(closed.eq_after.max())) if len(closed) else eq0
        return eq, peak

    def _open_model_positions(self):
        out = []
        last = self.ev["last"]
        for k, r in self.ev["res"].items():
            tr = r["trades"]
            if tr.empty:
                continue
            t = tr.iloc[-1]
            hold = pd.Timedelta(minutes=self.ev["cfgs"][k].max_hold_min)
            if t.exit_time >= last and str(t.reason) == "TIME" and t.entry_time + hold > last + MIN:
                out.append((k, t, hold))
        return out

    def _trail_stop(self, m1, entry_time, side, entry, sl, cfg):
        R = abs(entry - sl)
        w = m1[m1.index >= entry_time]
        if w.empty or R <= 0:
            return sl, 0.0
        peak = w.bid_high.max() if side == 1 else w.ask_low.min()
        fav = side * (peak - entry) / R
        stop = sl
        if cfg.trail_start_r and fav >= cfg.trail_start_r:
            ts = peak - side * cfg.trail_r * R
            stop = max(sl, ts) if side == 1 else min(sl, ts)
        return stop, fav

    def _stats(self, tag):
        team = self.ev["team"]
        if tag not in team._paper:
            return None
        ex, r, w = team._paper[tag]
        k = np.searchsorted(ex, self.ev["last"].tz_convert(None).to_datetime64(), side="right")
        r, w = r[:k], w[:k]
        if len(r) == 0:
            return None
        r30, w30 = r[-30:], w[-30:]
        return {"n": len(r), "wr": float(w.mean()), "avg_r": float(r.mean()), "win_r": float(r[r > 0].mean()) if (r > 0).any() else 0.0,
                "n30": len(r30), "wr30": float(w30.mean()), "avg_r30": float(r30.mean())}

    def _news(self, now):
        ev = self.ev["team"].news.ev
        up = ev[(ev.end >= now) & (ev.time <= now + pd.Timedelta(hours=72))]
        return up

    # ------------------------------------------------------------ совет на текущий момент
    def advise(self, link, now: pd.Timestamp, m1: pd.DataFrame) -> Advice:
        ad = Advice()
        ev = self.ev
        bid, ask = link.tick()
        bal, cur = link.balance()
        si = link.symbol_info()
        last_bar = m1.index.max()
        now_min = last_bar + MIN
        ad.add("W", f"A2C + AI-команда · XAUUSD · {_local(now)}")
        ad.add("W", f"Цена: bid {_fmt(bid)} / ask {_fmt(ask)} · спред {ask - bid:.2f} · баланс {_fmt(bal, 0)} {cur}")
        st = {"updated": now.strftime("%Y.%m.%d %H:%M"), "bid": bid, "ask": ask, "side": 0}

        # --- новость сейчас?
        team = ev["team"]
        black = team.news.blackout(now)
        nws = self._news(now)

        # --- сигналы последнего закрытия H4
        any_sig = False
        for k, s in ev["sigs"].items():
            if s.empty:
                continue
            stime = pd.to_datetime(s.time, utc=True)
            rec = s[(stime > now_min - H4) & (stime <= now_min)]
            for _, row in rec.iterrows():
                any_sig = True
                self._signal_block(ad, st, k, row, link, now, now_min, bid, ask, bal, si)

        if not any_sig:
            nxt = (now.floor("4h") + H4)
            while nxt.hour == 20 or nxt.weekday() >= 5:
                nxt += H4
            ad.add("B", "Сейчас сигнала нет. Сигналы бывают только в 00, 04, 08, 12, 16 UTC (закрытие свечи H4), в среднем ~1 в неделю.")
            ad.add("B", f"Следующая проверка: {_local(nxt)}")

        # --- позиции модели
        for k, t, hold in self._open_model_positions():
            cfg = ev["cfgs"][k]
            stop, fav = self._trail_stop(m1, t.entry_time, int(t.side), float(t.entry), float(t.sl), cfg)
            R = abs(t.entry - t.sl)
            px = bid if t.side == 1 else ask
            r_now = t.side * (px - t.entry) / R
            ad.add("Y", f"Модель в позиции: {SIDE_RU[int(t.side)]} ({TAG_RU.get(t.tag, t.tag)}) с {_local(t.entry_time)} по {_fmt(t.entry)}")
            mode = "трейлинг: 1R за лучшей ценой" if stop != t.sl else f"трейлинг включится после +1R ({_fmt(t.entry + t.side * R)})"
            ad.add("Y", f"  стоп сейчас {_fmt(stop)} ({mode}) · сейчас {r_now:+.2f}R · закрыть не позже {_local(t.entry_time + hold)}")
            st.update({"model_side": int(t.side), "model_entry": float(t.entry), "model_stop": float(stop)})

        sides = {int(t.side) for _, t, _ in self._open_model_positions()}
        if len(sides) == 2:
            ad.add("Y", "  Две стратегии модели независимы и сейчас смотрят в разные стороны — суммарно направления нет.")

        # --- ваши позиции
        for p in link.positions():
            self._user_position(ad, p, m1, bid, ask)

        # --- рынок и новости
        v = team.analyst.view(now_min)
        trend = {1: "вверх", -1: "вниз"}.get(int(np.sign(v["trend"])) if v["trend"] == v["trend"] else 0, "нет")
        ad.add("W", f"Рынок: тренд H1 {trend} · ADX {v['adx']:.0f} · волатильность {v['vol_pct']:.0%} от года · спред {v['spread']:.2f}")
        if black:
            ad.add("R", f"НОВОСТИ: сейчас окно запрета ({black}) — команда не открывает сделки")
        for _, e in nws.head(3).iterrows():
            ad.add("W", f"Новость: {e.event} {_local(e.time)} · запрет входа {e.start.strftime('%H:%M')}–{e.end.strftime('%H:%M')} UTC")
        if team.news.ev.time.max() < now + pd.Timedelta(days=30):
            ad.add("R", "Календарь новостей заканчивается — обновите даты в src/team/news_calendar.py")

        # --- итог модели и предупреждение
        tot = pd.concat([r["trades"] for r in ev["res"].values()])
        closed = tot[tot.exit_time < ev["last"]] if len(tot) else tot
        if len(closed):
            ad.add("W", f"Модель с {self.model_start}: {len(closed)} сделок, WR {(closed.pnl > 0).mean():.0%}, итог {_fmt(closed.pnl.sum(), 0)} $ (на $50 000, риск 0.5%)")
        ad.add("R", "Экспериментальная модель: на 2019–2021 была убыточна. Решение и риск — ваши. Сначала демо.")
        st["lines"] = ad.lines
        ad.state = st
        return ad

    def _signal_block(self, ad, st, k, row, link, now, now_min, bid, ask, bal, si):
        ev = self.ev
        A, team, cfg = ev["A"], ev["team"], ev["cfgs"][k]
        side = int(row.side)
        stime = pd.Timestamp(row.time).tz_convert("UTC") if pd.Timestamp(row.time).tzinfo else pd.Timestamp(row.time, tz="UTC")
        i = int(np.searchsorted(A.t, stime.as_unit("ns").value, side="left"))
        entry_ts = A.index[i] if i < len(A.t) else now_min
        dec = ev["res"][k]["decisions"]
        d = dec[(dec.time == entry_ts) & (dec.tag == row.tag)] if len(dec) else dec
        note = ""
        if len(d):
            approved, reason = bool(d.approved.iloc[-1]), str(d.reason.iloc[-1])
            rm = d["risk_mult"].iloc[-1] if "risk_mult" in d.columns else np.nan
            mult = float(rm) if pd.notna(rm) else 0.0
        else:
            eq, peak = self._member_equity(k)
            approved, mult, reason = team(row, {"equity": eq, "peak": peak, "dd": (peak - eq) / peak, "day_pnl": 0.0,
                                               "open_trades": 0, "time": entry_ts, "trades": []})
            busy = any(kk == k for kk, _, _ in self._open_model_positions())
            note = "модель уже в позиции по этой стратегии" if busy else (
                "вне часов входа модели (после 20:00 UTC или выходной)" if (entry_ts.hour >= cfg.entry_end_hour or entry_ts.weekday() >= 5) else "")
        deadline = stime + pd.Timedelta(minutes=cfg.max_stale_min)
        stale = now > deadline
        sl_d = float(row.sl)
        px = ask if side == 1 else bid
        stop = px - side * sl_d
        eq, peak = self._member_equity(k)
        halve = 0.5 if (peak - eq) / peak * 100 >= cfg.dd_halve_risk_pct else 1.0   # правило движка: просадка ≥ 5% → риск ×0.5
        risk_usd = bal * self.risk_pct / 100 * (mult if approved else 1.0) * halve
        lots = math.floor(risk_usd / (sl_d * si.contract) / si.vol_step) * si.vol_step
        lots = max(si.vol_min, min(si.vol_max, lots))
        real_risk = lots * sl_d * si.contract
        r1, r2, r3 = (px + side * n * sl_d for n in (1, 2, 3))
        hold_until = stime + pd.Timedelta(minutes=cfg.max_hold_min)
        st_ = self._stats(row.tag)
        sid = f"{stime.strftime('%Y%m%d%H%M')}_{row.tag}"
        verdict = "ОДОБРИЛА" if approved else "ЗАПРЕТИЛА"
        col = "G" if approved and not stale else ("R" if not approved else "Y")
        ad.add(col, f"СИГНАЛ {_local(stime)}: {SIDE_RU[side]} — {TAG_RU.get(row.tag, row.tag)} — команда {verdict}")
        if note:
            ad.add("Y", f"  ({note})")
        if stale:
            ad.add("Y", f"  Вход по модели был до {_local(deadline)} — сигнал устарел, цена ушла; новый вход — на ваше усмотрение")
        elif approved:
            ad.add("G", f"  Вход по рынку до {_local(deadline)}: {SIDE_RU[side]} ~{_fmt(px)}")
        if approved:
            ad.add(col, f"  Стоп {_fmt(stop)} ({sl_d:.2f} $) · лот {lots:.2f} · риск {_fmt(real_risk, 0)} $"
                        f" ({self.risk_pct:g}% × уверенность команды {mult:.2f})")
        else:
            ad.add(col, f"  Модель НЕ входит. Если входить самому: стоп {_fmt(stop)} ({sl_d:.2f} $) · лот {lots:.2f}"
                        f" · риск {_fmt(real_risk, 0)} $ (базовые {self.risk_pct:g}%)")
        ad.add(col, f"  Цели: +1R {_fmt(r1)} → стоп в безубыток и трейлинг 1R · +2R {_fmt(r2)} (+{_fmt(2 * real_risk, 0)} $) · +3R {_fmt(r3)} (+{_fmt(3 * real_risk, 0)} $)")
        ad.add("W", f"  Держать не дольше {_local(hold_until)} (5 суток), тейк-профит модели 10R — выход обычно по трейлингу")
        for part in reason.split("; ")[1:]:
            ad.add("G" if part.startswith("за:") else "R", "  " + part)
        if st_:
            ad.add("W", f"  История стратегии: {st_['n']} сигналов, WR {st_['wr']:.0%}, средний {st_['avg_r']:+.2f}R, средний выигрыш {st_['win_r']:.1f}R; "
                        f"последние {st_['n30']}: WR {st_['wr30']:.0%}, {st_['avg_r30']:+.2f}R")
        if approved and not stale:
            st.update({"side": side, "entry": px, "sl": stop, "r1": r1, "r2": r2, "r3": r3, "lots": lots, "signal_id": sid})
        ad.new_signals.append({"id": sid, "time": stime, "tag": row.tag, "side": side, "approved": approved, "mult": mult,
                               "price": px, "stop": stop, "lots": lots, "risk_usd": real_risk, "reason": reason, "stale": stale})

    def _user_position(self, ad, p, m1, bid, ask):
        side, op, sl = p["side"], p["open"], p["sl"]
        px = bid if side == 1 else ask
        head = f"Ваша позиция #{p['ticket']}: {SIDE_RU[side]} {p['volume']:.2f} по {_fmt(op)}, прибыль {_fmt(p['profit'], 2)} $"
        if not sl:
            ad.add("R", head + " — СТОП НЕ ВЫСТАВЛЕН! Поставьте стоп сразу.")
            return
        R = abs(op - sl) if side * (op - sl) > 0 else None
        if R is None:
            ad.add("G", head + f" · стоп {_fmt(sl)} уже в прибыли")
            w = m1[m1.index >= p["time"]]
            if len(w):
                peak = w.bid_high.max() if side == 1 else w.ask_low.min()
                ad.add("W", f"  лучшая цена с открытия {_fmt(peak)}")
            return
        w = m1[m1.index >= p["time"]]
        peak = (w.bid_high.max() if side == 1 else w.ask_low.min()) if len(w) else px
        fav = side * (peak - op) / R
        r_now = side * (px - op) / R
        if fav >= 1:
            tr = peak - side * R
            better = (tr > sl) if side == 1 else (tr < sl)
            if better:
                ad.add("G", head + f" · {r_now:+.2f}R. Правило модели: перенесите стоп на {_fmt(tr)} (1R за лучшей ценой {_fmt(peak)})")
                return
        ad.add("W", head + f" · {r_now:+.2f}R · стоп {_fmt(sl)}; безубыток/трейлинг после +1R = {_fmt(op + side * R)}")
