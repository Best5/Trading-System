"""Модели ICT (Inner Circle Trader, Michael J. Huddleston) в строгих правилах.

Последовательность (2022 Mentorship / Silver Bullet / Judas Swing):
  1. Пулы ликвидности на момент начала окна: максимум/минимум прошлого торгового дня (PDH/PDL),
     Азия 20:00–00:00 NY, Лондон 02:00–05:00 NY, прошлый час, последний подтверждённый свинг.
     Пул участвует, только если до окна его ещё никто не снял.
  2. В окне — снятие пула (sweep): минимум бара ниже минимума пула (для покупки) или максимум выше (для продажи).
  3. Сдвиг структуры (MSS): закрытие за последним подтверждённым противоположным свингом.
  4. Смещение (displacement): FVG в направлении сделки после снятия; тело среднего бара ≥ disp_atr × ATR,
     разрыв ≥ fvg_min_atr × ATR.
  5. Вход — лимит: граница FVG («edge»), середина FVG («mid») или OTE 70.5% отката ногой («ote»).
  6. Стоп — за экстремумом снятия; цель — ближайший нетронутый пул с другой стороны (не ближе min_rr) или rr.
Свинг (фрактал n) считается известным только через n баров после него — без заглядывания вперёд.
Все времена — Нью-Йорк (с переходом на летнее время).

Источники: https://www.luxalgo.com/library/concept/model-2022.md ,
https://ru.tradingview.com/script/teL2dDvS-Silver-Bullet-GBB/ , https://www.tradingview.com/ideas/ictsilverbullet ,
пересказы 2022 ICT Mentorship (videohighlight.com, эпизоды 19 и 41).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NY = "America/New_York"

WINDOWS = {
    "silver_bullet": [("03:00", "04:00"), ("10:00", "11:00"), ("14:00", "15:00")],
    "sb_am": [("10:00", "11:00")],
    "model2022": [("02:00", "05:00"), ("08:30", "11:00")],
    "london_kz": [("02:00", "05:00")],
    "ny_kz": [("08:30", "11:00")],
}


def _m(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def _swings(h: np.ndarray, l: np.ndarray, n: int):
    """Уровни последнего ПОДТВЕРЖДЁННОГО свинга на каждом баре (подтверждение через n баров)."""
    N = len(h)
    sh = np.full(N, np.nan)
    sl = np.full(N, np.nan)
    for k in range(n, N - n):
        if h[k] == h[k - n:k + n + 1].max() and h[k] > h[k - n:k].max():
            sh[k + n] = h[k]
        if l[k] == l[k - n:k + n + 1].min() and l[k] < l[k - n:k].min():
            sl[k + n] = l[k]
    return pd.Series(sh).ffill().to_numpy(), pd.Series(sl).ffill().to_numpy()


def ict_model(ctx, model="silver_bullet", tf="5min", swing_n=3, disp_atr=1.0, fvg_min_atr=0.1,
              entry="edge", stop_buf=0.1, target="liq", rr=2.0, min_rr=1.5, wait_extra=0,
              hold_after_window=60, bias="none", midnight_filter=False, pools=("pd", "asia", "london", "hour", "swing"),
              max_sl=30.0, min_sl=1.0):
    f = ctx.tf(tf)
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = f["atr14"].to_numpy()
    idx = f.index
    loc = idx.tz_convert(NY)
    shifted = loc + pd.Timedelta(hours=6)          # торговый день 18:00→17:00 NY
    key = shifted.normalize()
    smin = ((shifted - key) / pd.Timedelta(minutes=1)).to_numpy().astype(int)  # минуты от 18:00 NY
    sh_lvl, sl_lvl = _swings(h, l, swing_n)
    htf = ctx.asof(ctx.htf_trend("1h"), idx) if bias == "h1" else (
        ctx.asof(ctx.htf_trend("4h"), idx) if bias == "h4" else None)

    keys = key.to_numpy()
    day_starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    day_ends = np.r_[day_starts[1:], len(idx)]
    out = []
    prev_hi = prev_lo = None
    wins = [(_m(a) + 360, _m(b) + 360) for a, b in WINDOWS[model]]  # в минутах от 18:00
    for d0, d1 in zip(day_starts, day_ends):
        dm = smin[d0:d1]
        if prev_hi is not None:
            day_pools_hi = []
            day_pools_lo = []

            def rng(a, b):
                m = (dm > a) & (dm <= b)
                if not m.any():
                    return None
                ii = np.flatnonzero(m) + d0
                return h[ii].max(), l[ii].min(), ii[-1]

            asia = rng(120, 360)           # 20:00–00:00 NY
            london = rng(480, 660)         # 02:00–05:00 NY
            mid_i = np.flatnonzero(dm > 360)
            midnight_open = o[mid_i[0] + d0] if len(mid_i) else np.nan
            for ws, we in wins:
                in_w = np.flatnonzero((dm > ws) & (dm <= we)) + d0
                if len(in_w) < 4:
                    continue
                w0 = in_w[0]
                # пулы, известные к началу окна
                cand = []
                if "pd" in pools:
                    cand.append(("PDH", prev_hi, d0))
                    cand.append(("PDL", prev_lo, d0))
                if "asia" in pools and asia and ws >= 360:
                    cand += [("AsiaH", asia[0], asia[2] + 1), ("AsiaL", asia[1], asia[2] + 1)]
                if "london" in pools and london and ws >= 660:
                    cand += [("LonH", london[0], london[2] + 1), ("LonL", london[1], london[2] + 1)]
                if "hour" in pools:
                    hr = rng(ws - 60, ws)
                    if hr:
                        cand += [("HourH", hr[0], w0), ("HourL", hr[1], w0)]
                if "swing" in pools and not np.isnan(sh_lvl[w0 - 1]):
                    cand += [("SwH", sh_lvl[w0 - 1], w0), ("SwL", sl_lvl[w0 - 1], w0)]
                his, los = [], []
                for name, lvl, since in cand:
                    if lvl is None or np.isnan(lvl):
                        continue
                    seg = slice(since, w0)
                    if name.endswith("H"):
                        if since >= w0 or h[seg].max(initial=-np.inf) <= lvl:
                            his.append(lvl)
                    else:
                        if since >= w0 or l[seg].min(initial=np.inf) >= lvl:
                            los.append(lvl)
                if not his and not los:
                    continue
                sig = _scan_window(in_w, h, l, o, c, atr, sh_lvl, sl_lvl, his, los, disp_atr, fvg_min_atr,
                                   entry, stop_buf, target, rr, min_rr, min_sl, max_sl)
                if sig is None:
                    continue
                side, bar, lim, sl_d, tp_d = sig
                if htf is not None and htf[bar] != side:
                    continue
                if midnight_filter and not np.isnan(midnight_open):
                    if (side > 0 and lim >= midnight_open) or (side < 0 and lim <= midnight_open):
                        continue
                t_sig = idx[bar]
                w_end_t = idx[in_w[-1]]
                wait = int((w_end_t - t_sig) / pd.Timedelta(minutes=1)) + wait_extra
                out.append({"time": t_sig, "side": side, "sl": sl_d, "tp": tp_d, "limit_price": lim,
                            "limit_wait": max(wait, 1),
                            "max_min": int((w_end_t - t_sig) / pd.Timedelta(minutes=1)) + hold_after_window,
                            "tag": f"ict_{model}"})
        ii = np.arange(d0, d1)
        prev_hi, prev_lo = h[ii].max(), l[ii].min()
    df = pd.DataFrame(out)
    if df.empty:
        return pd.DataFrame(columns=["time", "side", "sl", "tp", "tag"])
    return df.reset_index(drop=True)


def _scan_window(in_w, h, l, o, c, atr, sh_lvl, sl_lvl, his, los, disp_atr, fvg_min_atr, entry, stop_buf,
                 target, rr, min_rr, min_sl, max_sl):
    """Первый полный сетап в окне: снятие → MSS → FVG. Возвращает (side, бар сигнала, лимит, стоп, цель)."""
    lo_pool = max(los) if los else None   # ближайший пул снизу (самый высокий из минимумов)
    hi_pool = min(his) if his else None
    sweep = {1: None, -1: None}
    ext = {1: np.inf, -1: -np.inf}
    ref = {1: None, -1: None}
    last = in_w[-1]
    for b in in_w:
        for side in (1, -1):
            if sweep[side] is None:
                if side > 0 and lo_pool is not None and any(l[b] < p for p in los):
                    sweep[side] = b; ext[side] = l[b]; ref[side] = sh_lvl[b - 1]
                elif side < 0 and hi_pool is not None and any(h[b] > p for p in his):
                    sweep[side] = b; ext[side] = h[b]; ref[side] = sl_lvl[b - 1]
                continue
            sb = sweep[side]
            if side > 0:
                ext[side] = min(ext[side], l[b])
                mss = ref[side] is not None and not np.isnan(ref[side]) and c[b] > ref[side]
            else:
                ext[side] = max(ext[side], h[b])
                mss = ref[side] is not None and not np.isnan(ref[side]) and c[b] < ref[side]
            if not mss:
                continue
            # FVG в ноге после снятия: бары (j-2, j-1, j), j-2 ≥ бар снятия, j ≤ b
            fvg = None
            for j in range(b, sb + 1, -1):
                if j - 2 < sb:
                    break
                a_ = atr[j - 1]
                if not np.isfinite(a_) or a_ <= 0:
                    continue
                body = abs(c[j - 1] - o[j - 1])
                if side > 0:
                    gap = l[j] - h[j - 2]
                    ok = gap >= fvg_min_atr * a_ and body >= disp_atr * a_ and c[j - 1] > o[j - 1]
                    if ok:
                        fvg = (h[j - 2], l[j]); break
                else:
                    gap = l[j - 2] - h[j]
                    ok = gap >= fvg_min_atr * a_ and body >= disp_atr * a_ and c[j - 1] < o[j - 1]
                    if ok:
                        fvg = (h[j], l[j - 2]); break
            if fvg is None:
                continue  # MSS без смещения — продолжение шума, ждём дальше
            bot, top = fvg
            leg = slice(sb, b + 1)
            if side > 0:
                leg_hi = h[leg].max()
                lim = top if entry == "edge" else ((top + bot) / 2 if entry == "mid" else leg_hi - 0.705 * (leg_hi - ext[side]))
                stop = ext[side] - stop_buf
                sl_d = lim - stop
            else:
                leg_lo = l[leg].min()
                lim = bot if entry == "edge" else ((top + bot) / 2 if entry == "mid" else leg_lo + 0.705 * (ext[side] - leg_lo))
                stop = ext[side] + stop_buf
                sl_d = stop - lim
            if not (min_sl <= sl_d <= max_sl):
                return None
            tp_d = rr * sl_d
            if target == "liq":
                if side > 0:
                    cands = [p - lim for p in his if p - lim >= min_rr * sl_d]
                else:
                    cands = [lim - p for p in los if lim - p >= min_rr * sl_d]
                if cands:
                    tp_d = min(cands)
            return side, b, float(lim), float(sl_d), float(tp_d)
    return None
