"""Фильтры микроструктуры: порог берётся ТОЛЬКО по 2022–2023, проверка по каждому году."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
for p in ("src/engine", "src/strategies", "src/team", "src/research"):
    sys.path.insert(0, str(ROOT / p))
import backtest as bt, data, library as L
from micro import MicroFeatures

m1 = data.load_m1("A"); A = bt.M1Arrays(m1); ctx = L.Context(m1); mf = MicroFeatures(m1)
L.MAX_SL = 200.0
pf = lambda x: x[x > 0].sum() / -x[x <= 0].sum() if (x <= 0).any() else 99

def show(name, s, cfg, mask=None):
    s = s if mask is None else s[mask].reset_index(drop=True)
    r = bt.run(A, s, cfg); t = r["trades"]; m = bt.metrics(r)
    y = t.entry_time.dt.year
    print(f"{name:52s} n={len(t):3d} WR {m['win_rate']*100:4.1f}% PF {m['profit_factor']:.2f} "
          f"[{' / '.join(f'{pf(t.pnl[y==k]):.2f}' for k in (2022,2023,2024))}] DD {m['max_dd']*100:.1f}%")
    return t

def feats(s):
    return mf.build(pd.DatetimeIndex(pd.to_datetime(s.time, utc=True)), s.side.to_numpy())

train = lambda s: (pd.to_datetime(s.time, utc=True).dt.year < 2024).to_numpy()

print("— RSI(2) H4 swing")
for lo in (5, 10):
    s = L.rsi2(ctx, tf="4h", lo=lo, hi=100 - lo, trend_len=50, sl_atr=3.0, tp_mode="rr", rr=1.0, cooldown=1, h0=0, h1=24)
    f = feats(s)
    for ex, (rr, xo) in {"rr2": (2.0, {}), "rr3": (3.0, {}), "trail1": (10.0, dict(trail_start_r=1.0, trail_r=1.0))}.items():
        s2 = s.copy(); s2["tp"] = s2.sl * rr
        cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, force_close=None, max_hold_min=4320, **xo)
        show(f"rsi2 lo{lo} {ex} без фильтра", s2, cfg)
        for q in (0.33, 0.5):
            thr = np.quantile(f.imb_15[train(s)], q)
            show(f"rsi2 lo{lo} {ex} imb_15 ≤ {thr:+.3f} (квантиль {q} по 22–23)", s2, cfg, (f.imb_15 <= thr).to_numpy())

print("\n— Пробой NY 30 мин по тренду")
s = L.ny_orb(ctx, tf="5min", or_minutes=30, trade_until="12:30", buffer=0.3, sl_mode="range", with_trend=True, rr=1.5)
f = feats(s)
from features import FeatureBuilder
vol = FeatureBuilder(ctx).build(s).volpct_h1
cfg = bt.Config(kill_switch=False, daily_loss_limit_pct=100, entry_mode="limit", limit_off_r=0.3, limit_wait=60, tp1_r=0.7, tp1_frac=0.5)
show("ny_orb без фильтра", s, cfg)
show("ny_orb div_60 ≤ 0 (поток не против цены)", s, cfg, (f.div_60 <= 0).to_numpy())
show("ny_orb div_60 ≤ 0 + волатильность > 50%", s, cfg, ((f.div_60 <= 0) & (vol > 0.5)).to_numpy())
