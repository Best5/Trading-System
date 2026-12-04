"""Бэктест правил дневного бота GoldDayPyramid (PREREGISTRATION_GDP.md).

Повторяет логику mt5/GoldDayPyramid.mq5 на минутных барах bid/ask Exness (UTC).
Внутри минутного бара: стопы и лимит убытка дня проверяются раньше,
чем достижение +$500 и цели дня (консервативный порядок).
"""
from __future__ import annotations

import glob
import sys

import numba as nb
import numpy as np
import pandas as pd

CONTRACT = 100.0        # унций в 1 лоте XAUUSD
SLIP = 0.05             # проскальзывание, $ за унцию
START_EQUITY = 50_000.0


# ---------------------------------------------------------------- данные
def load_m1(folder: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{folder}/XAUUSD_M1_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files])
    df = df[~df.index.duplicated()].sort_index()
    df.index = df.index.as_unit("ns")
    return df


def resample_bid(m1: pd.DataFrame, rule: str) -> pd.DataFrame:
    b = pd.DataFrame({"o": m1.bid_open, "h": m1.bid_high, "l": m1.bid_low, "c": m1.bid_close})
    r = b.resample(rule, label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
    return r


def asof_close(idx: pd.DatetimeIndex, s: pd.Series, bar: pd.Timedelta) -> np.ndarray:
    """Значение последнего бара, закрывшегося не позже момента idx (бар с меткой t закрыт в t+bar)."""
    close_t = (s.index + bar).as_unit("ns").asi8
    pos = np.searchsorted(close_t, idx.asi8, side="right") - 1
    out = np.full(len(idx), np.nan)
    ok = pos >= 0
    out[ok] = s.to_numpy(np.float64)[pos[ok]]
    return out


def build_inputs(m1: pd.DataFrame, cfg: dict) -> dict:
    idx = m1.index
    n = len(idx)
    mod = (idx.hour * 60 + idx.minute).to_numpy(np.int64)
    day = (idx.asi8 // (86400 * 10**9)).astype(np.int64)

    # ATR(14) M15 по bid, как iATR в MT5 (простое среднее TR)
    m15 = resample_bid(m1, "15min")
    tr = pd.concat([m15.h - m15.l, (m15.h - m15.c.shift()).abs(), (m15.l - m15.c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(cfg["atr_period"]).mean()
    atr_row = asof_close(idx, atr, pd.Timedelta("15min"))
    sldist = np.clip(atr_row * cfg["sl_atr"], cfg["min_sl"], cfg["max_sl"])

    # бары M5: сигнал на закрытии бара -> вход в первой минуте после закрытия
    m5 = resample_bid(m1, "5min")
    close_time = m5.index + pd.Timedelta("5min")
    row = np.searchsorted(idx.asi8, close_time.as_unit("ns").asi8, side="left")

    # --- ORB
    orb_sig = np.zeros(n, np.int64)
    orb_sess = np.full(n, -1, np.int64)
    bid_h = m1.bid_high
    bid_l = m1.bid_low
    dkey = idx.normalize()
    sessions = cfg["orb_sessions"]          # [(номер, минута открытия UTC)]
    m5_close_mod = (close_time.hour * 60 + close_time.minute).to_numpy()
    m5_day = close_time.normalize()
    m5c = m5.c.to_numpy()
    for s_id, open_min in sessions:
        in_rng = (mod >= open_min) & (mod < open_min + cfg["orb_minutes"])
        g = pd.DataFrame({"h": bid_h[in_rng], "l": bid_l[in_rng], "d": dkey[in_rng]}).groupby("d")
        rh, rl, cnt = g.h.max(), g.l.min(), g.h.size()
        rh = rh[cnt >= cfg["orb_minutes"] // 2]
        rl = rl[cnt >= cfg["orb_minutes"] // 2]
        re = open_min + cfg["orb_minutes"]
        win = (m5_close_mod >= re) & (m5_close_mod <= re + cfg["orb_valid"])
        hi = pd.Series(m5_day).map(rh).to_numpy(np.float64)
        lo = pd.Series(m5_day).map(rl).to_numpy(np.float64)
        up = win & (m5c > hi)
        dn = win & (m5c < lo)
        for mask, d in ((up, 1), (dn, -1)):
            r = row[mask]
            r = r[r < n]
            # только если строка входа — тот же день
            orb_sig[r] = d
            orb_sess[r] = s_id

    # --- откат к EMA21 на M5 с фильтром EMA50 H1
    ef = m5.c.ewm(span=cfg["ema_fast"], adjust=False).mean()
    em = m5.c.ewm(span=cfg["ema_mid"], adjust=False).mean()
    es = m5.c.ewm(span=cfg["ema_slow"], adjust=False).mean()
    h1 = resample_bid(m1, "1h")
    eh = h1.c.ewm(span=cfg["h1_ema"], adjust=False).mean()
    h1c_at = asof_close(close_time, h1.c, pd.Timedelta("1h"))
    eh_at = asof_close(close_time, eh, pd.Timedelta("1h"))
    o, c, hi5, lo5 = m5.o.to_numpy(), m5.c.to_numpy(), m5.h.to_numpy(), m5.l.to_numpy()
    f, m, s = ef.to_numpy(), em.to_numpy(), es.to_numpy()
    buy = (f > m) & (m > s) & (h1c_at > eh_at) & (lo5 <= m) & (c > m) & (c > o)
    sell = (f < m) & (m < s) & (h1c_at < eh_at) & (hi5 >= m) & (c < m) & (c < o)
    ema_sig = np.zeros(n, np.int64)
    for mask, d in ((buy, 1), (sell, -1)):
        r = row[mask]
        r = r[r < n]
        ema_sig[r] = d

    g = lambda k: m1[k].to_numpy(np.float64)
    return dict(bo=g("bid_open"), bh=g("bid_high"), bl=g("bid_low"), bc=g("bid_close"),
                ao=g("ask_open"), ah=g("ask_high"), al=g("ask_low"), ac=g("ask_close"),
                mod=mod, day=day, sldist=np.nan_to_num(sldist, nan=-1.0),
                orb_sig=orb_sig, orb_sess=orb_sess, ema_sig=ema_sig, idx=idx)


# ---------------------------------------------------------------- симулятор
MAXP = 8


@nb.njit(cache=True)
def simulate(bo, bh, bl, bc, ao, ah, al, ac, mod, day, sldist, orb_sig, orb_sess, ema_sig,
             entry_mode, lot, add_basket, step_lock,
             add_trigger, lock_usd, max_adds, max_trades, target, max_loss,
             close_min, no_new_min, max_spread, min_sl, comm_rt, slip=SLIP):
    n = len(bo)
    # позиции
    act = np.zeros(MAXP, np.bool_)
    pdir = np.zeros(MAXP, np.int64)
    pvol = np.zeros(MAXP)
    pent = np.zeros(MAXP)
    psl = np.zeros(MAXP)
    padded = np.zeros(MAXP, np.bool_)
    prow = np.zeros(MAXP, np.int64)
    pisadd = np.zeros(MAXP, np.bool_)
    psrc = np.zeros(MAXP, np.int64)
    # журнал сделок
    cap = 200000
    t_row = np.zeros(cap, np.int64)
    t_exit = np.zeros(cap, np.int64)
    t_dir = np.zeros(cap, np.int64)
    t_vol = np.zeros(cap)
    t_pnl = np.zeros(cap)
    t_add = np.zeros(cap, np.bool_)
    t_src = np.zeros(cap, np.int64)
    t_reason = np.zeros(cap, np.int64)   # 0 стоп, 1 конец дня, 2 цель дня, 3 лимит убытка
    nt = 0
    eq_close = np.zeros(n)

    realized_total = 0.0
    cur_day = -1
    day_real = 0.0
    trades = 0
    stopped = False
    adds = 0
    sess_done = np.zeros(3, np.bool_)

    for i in range(n):
        if day[i] != cur_day:
            cur_day = day[i]
            day_real = 0.0
            trades = 0
            stopped = False
            sess_done[:] = False

        # --- конец дня: закрыть по цене открытия первой минуты после 20:45
        if mod[i] >= close_min:
            for k in range(MAXP):
                if act[k]:
                    if pdir[k] > 0:
                        px = bo[i] - slip
                        pnl = (px - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                    else:
                        px = ao[i] + slip
                        pnl = (pent[k] - px) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                    day_real += pnl
                    realized_total += pnl
                    t_row[nt] = prow[k]; t_exit[nt] = i; t_dir[nt] = pdir[k]; t_vol[nt] = pvol[k]
                    t_pnl[nt] = pnl; t_add[nt] = pisadd[k]; t_src[nt] = psrc[k]; t_reason[nt] = 1
                    nt += 1
                    act[k] = False
            stopped = True

        nopen = 0
        for k in range(MAXP):
            if act[k]:
                nopen += 1

        # --- вход на открытии минуты
        allowed = (not stopped) and (mod[i] < close_min - no_new_min)
        if allowed and nopen == 0 and trades < max_trades and sldist[i] > 0 and (ao[i] - bo[i]) <= max_spread:
            sig = 0
            src = -1
            if (entry_mode == 1 or entry_mode == 3) and orb_sig[i] != 0:
                s = orb_sess[i]
                if s >= 0 and not sess_done[s]:
                    sig = orb_sig[i]
                    src = s
            if sig == 0 and (entry_mode == 2 or entry_mode == 3) and ema_sig[i] != 0:
                sig = ema_sig[i]
                src = 3
            if sig != 0:
                k = 0
                while act[k]:
                    k += 1
                act[k] = True
                pdir[k] = sig
                pvol[k] = lot
                if sig > 0:
                    pent[k] = ao[i] + slip
                    psl[k] = ao[i] - sldist[i]
                else:
                    pent[k] = bo[i] - slip
                    psl[k] = bo[i] + sldist[i]
                padded[k] = False
                prow[k] = i
                pisadd[k] = False
                psrc[k] = src
                trades += 1
                adds = 0
                if src >= 0 and src < 3:
                    sess_done[src] = True

        # --- стопы (неблагоприятная сторона бара — первой)
        for k in range(MAXP):
            if not act[k]:
                continue
            hit = False
            if pdir[k] > 0 and bl[i] <= psl[k]:
                px = min(psl[k], bo[i]) - slip
                pnl = (px - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                hit = True
            elif pdir[k] < 0 and ah[i] >= psl[k]:
                px = max(psl[k], ao[i]) + slip
                pnl = (pent[k] - px) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                hit = True
            if hit:
                day_real += pnl
                realized_total += pnl
                t_row[nt] = prow[k]; t_exit[nt] = i; t_dir[nt] = pdir[k]; t_vol[nt] = pvol[k]
                t_pnl[nt] = pnl; t_add[nt] = pisadd[k]; t_src[nt] = psrc[k]; t_reason[nt] = 0
                nt += 1
                act[k] = False

        # --- лимит убытка дня на неблагоприятной стороне бара
        if max_loss > 0 and not stopped:
            sv = 0.0
            sve = 0.0
            d = 0
            for k in range(MAXP):
                if act[k]:
                    sv += pvol[k]
                    sve += pvol[k] * pent[k]
                    d = pdir[k]
            if sv > 0:
                if d > 0:
                    worst = day_real + (bl[i] * sv - sve) * CONTRACT - comm_rt * sv
                else:
                    worst = day_real + (sve - ah[i] * sv) * CONTRACT - comm_rt * sv
            else:
                worst = day_real
            if worst <= -max_loss:
                if sv > 0:
                    if d > 0:
                        p_lim = (-max_loss - day_real + comm_rt * sv + sve * CONTRACT) / (sv * CONTRACT)
                        p_lim = min(p_lim, bo[i])
                    else:
                        p_lim = (sve * CONTRACT - (-max_loss - day_real + comm_rt * sv)) / (sv * CONTRACT)
                        p_lim = max(p_lim, ao[i])
                    for k in range(MAXP):
                        if act[k]:
                            if pdir[k] > 0:
                                px = p_lim - slip
                                pnl = (px - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                            else:
                                px = p_lim + slip
                                pnl = (pent[k] - px) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                            day_real += pnl
                            realized_total += pnl
                            t_row[nt] = prow[k]; t_exit[nt] = i; t_dir[nt] = pdir[k]; t_vol[nt] = pvol[k]
                            t_pnl[nt] = pnl; t_add[nt] = pisadd[k]; t_src[nt] = psrc[k]; t_reason[nt] = 3
                            nt += 1
                            act[k] = False
                stopped = True

        # --- +$500: перенос стопа и добор (благоприятная сторона бара)
        allowed = (not stopped) and (mod[i] < close_min - no_new_min)
        for k in range(MAXP):
            if not act[k] or prow[k] == i and pisadd[k]:
                continue
            if pdir[k] > 0:
                best = (bh[i] - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
            else:
                best = (pent[k] - al[i]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
            if best < add_trigger:
                continue
            lk = lock_usd
            if step_lock:
                lk = lock_usd + add_trigger * np.floor((best - add_trigger) / add_trigger + 1e-9)
            dist = (lk + comm_rt * pvol[k]) / (pvol[k] * CONTRACT)
            if pdir[k] > 0:
                nsl = pent[k] + dist
                if nsl > psl[k]:
                    psl[k] = nsl
            else:
                nsl = pent[k] - dist
                if nsl < psl[k]:
                    psl[k] = nsl
            if padded[k]:
                continue
            padded[k] = True
            if not allowed or adds >= max_adds or trades >= max_trades:
                continue
            spr = 0.5 * ((ao[i] - bo[i]) + (ac[i] - bc[i]))
            if spr > max_spread or sldist[i] <= 0:
                continue
            # цена в момент +$500
            trig = add_trigger + comm_rt * pvol[k]
            if pdir[k] > 0:
                pbid = pent[k] + trig / (pvol[k] * CONTRACT)
                p = pbid + spr          # покупаем по ask
            else:
                pask = pent[k] - trig / (pvol[k] * CONTRACT)
                p = pask - spr          # продаём по bid
            j = 0
            while j < MAXP and act[j]:
                j += 1
            if j == MAXP:
                continue
            if add_basket:
                sV = lot
                sOV = p * lot
                sC = comm_rt * lot
                for q in range(MAXP):
                    if act[q]:
                        sV += pvol[q]
                        sOV += pent[q] * pvol[q]
                        sC += comm_rt * pvol[q]
                if pdir[k] > 0:
                    S = (lock_usd + sC + CONTRACT * sOV) / (CONTRACT * sV)
                    dd = p - S
                else:
                    S = (CONTRACT * sOV - lock_usd - sC) / (CONTRACT * sV)
                    dd = S - p
                if dd < min_sl:
                    continue
                new_sl = S
            else:
                new_sl = p - sldist[i] if pdir[k] > 0 else p + sldist[i]
            act[j] = True
            pdir[j] = pdir[k]
            pvol[j] = lot
            pent[j] = p + slip if pdir[k] > 0 else p - slip
            psl[j] = new_sl
            padded[j] = False
            prow[j] = i
            pisadd[j] = True
            psrc[j] = psrc[k]
            trades += 1
            adds += 1
            if add_basket:
                for q in range(MAXP):
                    if act[q]:
                        if pdir[q] > 0 and new_sl > psl[q]:
                            psl[q] = new_sl
                        elif pdir[q] < 0 and new_sl < psl[q]:
                            psl[q] = new_sl

        # --- цель дня на благоприятной стороне бара
        if not stopped:
            sv = 0.0
            sve = 0.0
            d = 0
            for k in range(MAXP):
                if act[k]:
                    sv += pvol[k]
                    sve += pvol[k] * pent[k]
                    d = pdir[k]
            if sv > 0:
                if d > 0:
                    best = day_real + (bh[i] * sv - sve) * CONTRACT - comm_rt * sv
                else:
                    best = day_real + (sve - al[i] * sv) * CONTRACT - comm_rt * sv
                if best >= target:
                    if d > 0:
                        p_t = (target - day_real + comm_rt * sv + sve * CONTRACT) / (sv * CONTRACT)
                        p_t = max(p_t, bo[i])
                    else:
                        p_t = (sve * CONTRACT - (target - day_real + comm_rt * sv)) / (sv * CONTRACT)
                        p_t = min(p_t, ao[i])
                    for k in range(MAXP):
                        if act[k]:
                            if pdir[k] > 0:
                                px = p_t - slip
                                pnl = (px - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                            else:
                                px = p_t + slip
                                pnl = (pent[k] - px) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                            day_real += pnl
                            realized_total += pnl
                            t_row[nt] = prow[k]; t_exit[nt] = i; t_dir[nt] = pdir[k]; t_vol[nt] = pvol[k]
                            t_pnl[nt] = pnl; t_add[nt] = pisadd[k]; t_src[nt] = psrc[k]; t_reason[nt] = 2
                            nt += 1
                            act[k] = False
                    stopped = True

        # --- после переноса стопа: бар закрылся за стопом -> выход по стопу
        for k in range(MAXP):
            if not act[k]:
                continue
            hit = False
            if pdir[k] > 0 and bc[i] <= psl[k]:
                px = psl[k] - slip
                pnl = (px - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                hit = True
            elif pdir[k] < 0 and ac[i] >= psl[k]:
                px = psl[k] + slip
                pnl = (pent[k] - px) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                hit = True
            if hit:
                day_real += pnl
                realized_total += pnl
                t_row[nt] = prow[k]; t_exit[nt] = i; t_dir[nt] = pdir[k]; t_vol[nt] = pvol[k]
                t_pnl[nt] = pnl; t_add[nt] = pisadd[k]; t_src[nt] = psrc[k]; t_reason[nt] = 0
                nt += 1
                act[k] = False

        # --- эквити на закрытии минуты
        fl = 0.0
        for k in range(MAXP):
            if act[k]:
                if pdir[k] > 0:
                    fl += (bc[i] - pent[k]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
                else:
                    fl += (pent[k] - ac[i]) * pvol[k] * CONTRACT - comm_rt * pvol[k]
        eq_close[i] = START_EQUITY + realized_total + fl

    return (t_row[:nt], t_exit[:nt], t_dir[:nt], t_vol[:nt], t_pnl[:nt], t_add[:nt], t_src[:nt],
            t_reason[:nt], eq_close)


# ---------------------------------------------------------------- метрики
def metrics(inp: dict, res, label: dict) -> tuple[dict, pd.DataFrame]:
    t_row, t_exit, t_dir, t_vol, t_pnl, t_add, t_src, t_reason, eq = res
    idx = inp["idx"]
    tr = pd.DataFrame({"time": idx[t_row], "exit": idx[t_exit], "dir": t_dir, "vol": t_vol,
                       "pnl": t_pnl, "is_add": t_add, "src": t_src, "reason": t_reason})
    eqs = pd.Series(eq, index=idx)
    peak = eqs.cummax()
    dd = ((peak - eqs) / peak).max()
    all_days = pd.Index(idx.normalize().unique())
    # торговые дни: будни, где есть котировки
    all_days = all_days[all_days.dayofweek < 5]
    daily = tr.groupby(tr.exit.dt.normalize()).pnl.sum().reindex(all_days, fill_value=0.0)
    traded_days = tr.time.dt.normalize().nunique()
    wins = tr.pnl[tr.pnl > 0].sum()
    losses = -tr.pnl[tr.pnl < 0].sum()
    yearly_pf = {}
    for y, g in tr.groupby(tr.exit.dt.year):
        w, l = g.pnl[g.pnl > 0].sum(), -g.pnl[g.pnl < 0].sum()
        yearly_pf[int(y)] = round(float(w / l), 2) if l > 0 else float("inf")
    m = dict(label)
    m.update(
        trades=int(len(tr)),
        adds=int(tr.is_add.sum()),
        win_rate=round(float((tr.pnl > 0).mean() * 100), 1) if len(tr) else 0.0,
        pf=round(float(wins / losses), 2) if losses > 0 else float("inf"),
        pf_by_year=yearly_pf,
        net=round(float(tr.pnl.sum()), 0),
        avg_per_day=round(float(daily.mean()), 1),
        days=int(len(all_days)),
        days_traded_pct=round(100 * traded_days / len(all_days), 1),
        days_ge_1000_pct=round(float((daily >= 990).mean() * 100), 1),
        days_loss_limit_pct=round(float((daily <= -990).mean() * 100), 1),
        best_day=round(float(daily.max()), 0),
        worst_day=round(float(daily.min()), 0),
        max_dd_pct=round(float(dd * 100), 2),
    )
    return m, tr


CFG = dict(atr_period=14, sl_atr=1.5, min_sl=2.0, max_sl=15.0,
           orb_minutes=30, orb_valid=120, orb_sessions=[(0, 0), (1, 420), (2, 810)],
           ema_fast=9, ema_mid=21, ema_slow=50, h1_ema=50)

RULES = dict(add_trigger=500.0, lock_usd=100.0, max_adds=2, max_trades=5, target=1000.0, max_loss=1000.0,
             close_min=20 * 60 + 45, no_new_min=30, max_spread=0.40, min_sl=2.0, comm_rt=0.0)


def run_grid(inp: dict):
    rows, trades = [], {}
    names = {1: "ORB", 2: "EMA", 3: "ORB+EMA"}
    for em in (1, 2, 3):
        for lot in (0.5, 1.0):
            for basket in (False, True):
                for step in (False, True):
                    res = simulate(inp["bo"], inp["bh"], inp["bl"], inp["bc"], inp["ao"], inp["ah"], inp["al"],
                                   inp["ac"], inp["mod"], inp["day"], inp["sldist"], inp["orb_sig"],
                                   inp["orb_sess"], inp["ema_sig"], em, lot, basket, step, **RULES)
                    vid = f"{names[em]}|{lot}|{'basket' if basket else 'own'}|{'step' if step else 'fixed'}"
                    m, tr = metrics(inp, res, dict(variant=vid, entry=names[em], lot=lot,
                                                   add_sl="basket" if basket else "own",
                                                   lock="step" if step else "fixed"))
                    rows.append(m)
                    trades[vid] = (tr, res[-1])
    return pd.DataFrame(rows), trades


if __name__ == "__main__":
    folder = sys.argv[1]
    m1 = load_m1(folder)
    inp = build_inputs(m1, CFG)
    df, _ = run_grid(inp)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["pf_by_year"]).to_string())
