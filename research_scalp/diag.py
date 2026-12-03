"""Диагностика SCALP (ничего не отбирает): 1) те же входы без издержек на 2022–2024; 2) лучший по 2022–2024 вариант каждого входа на 2025–2026."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/data")); sys.path.insert(0, str(ROOT / "research_scalp"))
import vault, scalp as S
from discovery import load_discovery

grid = pd.read_csv(ROOT / "reports/scalp/stageA_grid.csv")
best = grid.loc[grid.groupby("entry").pf.idxmax(), ["entry", "variant", "pf"]]
V = {v["name"]: v for v in S.grid()}

def tdays(D):
    b = pd.Series(1, index=D.idx).groupby(D.idx.normalize()).size()
    return int((b >= 600).sum())

# 1) без издержек
m1 = vault.load_stage_a()
z = m1.copy()
for k in ("open", "high", "low", "close"):
    mid = (z[f"bid_{k}"] + z[f"ask_{k}"]) / 2; z[f"bid_{k}"] = mid; z[f"ask_{k}"] = mid
S.SLIP = 0.0
Dz = S.Data(z)
rows = []
for code, fn in S.SIGNALS.items():
    sig = fn(Dz)
    for name in ("base TP2R", best[best.entry == code].variant.iloc[0]):
        t = S.run_variant(Dz, sig, V[name]); m = S.metrics(S.equity(t), tdays(Dz)); m.pop("pf_by_year")
        rows.append({"набор": "2022–24 БЕЗ издержек", "entry": code, "variant": name, **m})
S.SLIP = 0.05
# 2) 2025–2026, лучший вариант каждого входа
m2, _ = load_discovery("SCALP диагностика: лучший по 2022–24 вариант каждого входа на 2025–2026 (не отбор)", with_micro=False)
m2 = m2[m2.index >= pd.Timestamp("2024-11-01", tz="UTC")]
D2 = S.Data(m2)
for code, fn in S.SIGNALS.items():
    sig = fn(D2)
    sig = sig[sig.t >= pd.Timestamp("2025-01-01", tz="UTC")]
    name = best[best.entry == code].variant.iloc[0]
    t = S.run_variant(D2, sig, V[name]); e = S.equity(t)
    b = pd.Series(1, index=D2.idx[D2.idx >= pd.Timestamp("2025-01-01", tz="UTC")]); td = int((b.groupby(b.index.normalize()).size() >= 600).sum())
    m = S.metrics(e, td); pfy = m.pop("pf_by_year")
    rows.append({"набор": "2025–02.12.2026 с издержками", "entry": code, "variant": name, **m, **{f"pf_{k}": v for k, v in pfy.items()}})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports/scalp/diagnostics.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string())
