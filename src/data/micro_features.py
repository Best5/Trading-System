"""Поминутная микроструктура из тиков Exness — ТОЛЬКО этап A (2022–2024).

Для каждой минуты:
    up / down        — число тиков, где mid вырос / упал (дисбаланс потока ордеров)
    imb              — (up − down) / (up + down)
    path             — сумма |Δmid| за минуту (пройденный путь, «шум»)
    spread_last      — спред на последнем тике минуты
Сейф не затрагивается: год ≥ 2025 отклоняется.

Запуск: python -I src/data/micro_features.py --raw-dir DIR --out-dir DIR
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exness_downloader import BASE_URL, download, month_range  # noqa: E402


def micro(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as fh:
        df = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"), usecols=[2, 3, 4],
                         names=["ts", "bid", "ask"], header=0)
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S.%fZ", utc=True)
    return ticks_frame_to_micro(df)


def ticks_frame_to_micro(df: pd.DataFrame) -> pd.DataFrame:
    """Тики (ts UTC, bid, ask) → поминутная микроструктура. Одна логика для архива Exness и тиков MT5."""
    df = df.dropna().sort_values("ts", kind="stable")
    mid = (df.bid + df.ask) / 2
    d = mid.diff().fillna(0.0)
    df["up"] = (d > 0).astype("int32")
    df["down"] = (d < 0).astype("int32")
    df["absd"] = d.abs()
    df["spr"] = df.ask - df.bid
    g = df.groupby(df.ts.dt.floor("min"))
    out = pd.DataFrame({"up": g.up.sum(), "down": g.down.sum(), "path": g.absd.sum(),
                        "spread_last": g.spr.last()})
    tot = (out.up + out.down).replace(0, np.nan)
    out["imb"] = ((out.up - out.down) / tot).fillna(0.0)
    out.index.name = "time"
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--start", default="2022-01")
    p.add_argument("--end", default="2024-12")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    raw, out = Path(a.raw_dir), Path(a.out_dir)
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    import vault
    for y, m in month_range(a.start, a.end):
        if y >= 2025:
            if not vault.ACCESS_FILE.exists():
                raise SystemExit("Этап B закрыт: нет допуска (ACCESS_GRANTED.json)")
            if vault.VAULT_DIR not in out.resolve().parents and out.resolve() != vault.VAULT_DIR:
                raise SystemExit("Данные этапа B пишутся только в сейф")
        f = out / f"{a.symbol}_MICRO_{y}_{m:02d}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        z = raw / f"Exness_{a.symbol}_{y}_{m:02d}.zip"
        download(BASE_URL.format(sym=a.symbol, y=y, m=m), z)
        micro(z).to_parquet(f)
        z.unlink()
        print(f"{y}-{m:02d} ({time.time()-t0:.0f} c)", flush=True)
    print("ГОТОВО", flush=True)


if __name__ == "__main__":
    main()
