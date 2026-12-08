"""Загрузка тиковой истории XAUUSD из открытого архива Exness и сборка минутных баров.

Источник: https://www.exness.com/tick-history/ (архив ticks.ex2archive.com).
Формат тиков: "Exness","Symbol","Timestamp"(UTC),"Bid","Ask".

Каждый месяц превращается в M1-бары:
    bid_open/high/low/close, ask_open/high/low/close, spread_mean, spread_max, ticks
Время баров — UTC, метка = начало минуты.

Месяцы с 2025 года пишутся сразу в «сейф» (vault) и нигде не анализируются,
пока этап A не пройден (см. src/data/vault.py).

Запуск:
    python -I src/data/exness_downloader.py --symbol XAUUSD --start 2022-01 --end 2026-11 \
        --raw-dir /home/claude/market_data/raw --stage-a-dir /home/claude/market_data/stage_a \
        --vault-dir /home/claude/market_data/vault
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE_URL = "https://ticks.ex2archive.com/ticks/{sym}/{y}/{m:02d}/Exness_{sym}_{y}_{m:02d}.zip"
STAGE_B_START_YEAR = 2025


def month_range(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            y, m = y + 1, 1


def download(url: str, dest: Path, retries: int = 4) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return dest
        except Exception as exc:  # сеть может оборваться — повторяем
            if attempt == retries:
                raise
            print(f"  повтор {attempt} после ошибки: {exc}", flush=True)
            time.sleep(5 * attempt)
    return dest


def ticks_to_m1(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            df = pd.read_csv(
                io.TextIOWrapper(fh, encoding="utf-8"),
                usecols=[2, 3, 4],
                names=["ts", "bid", "ask"],
                header=0,
                dtype={"bid": "float64", "ask": "float64"},
            )
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S.%fZ", utc=True)
    return ticks_frame_to_m1(df)


def ticks_frame_to_m1(df: pd.DataFrame) -> pd.DataFrame:
    """Тики (ts UTC, bid, ask) → минутные бары bid/ask. Одна логика для архива Exness и тиков MT5."""
    df = df.dropna().sort_values("ts", kind="stable")
    df["spread"] = df["ask"] - df["bid"]
    g = df.groupby(df["ts"].dt.floor("min"))
    bars = pd.DataFrame(
        {
            "bid_open": g["bid"].first(),
            "bid_high": g["bid"].max(),
            "bid_low": g["bid"].min(),
            "bid_close": g["bid"].last(),
            "ask_open": g["ask"].first(),
            "ask_high": g["ask"].max(),
            "ask_low": g["ask"].min(),
            "ask_close": g["ask"].last(),
            "spread_mean": g["spread"].mean(),
            "spread_max": g["spread"].max(),
            "ticks": g["bid"].size().astype("int32"),
        }
    )
    bars.index.name = "time"
    return bars


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--start", default="2022-01")
    p.add_argument("--end", default="2026-11")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--stage-a-dir", required=True)
    p.add_argument("--vault-dir", required=True)
    p.add_argument("--keep-zip", action="store_true")
    a = p.parse_args(argv)

    raw, sa, vault = Path(a.raw_dir), Path(a.stage_a_dir), Path(a.vault_dir)
    for d in (raw, sa / "months", vault / "months"):
        d.mkdir(parents=True, exist_ok=True)

    for y, m in month_range(a.start, a.end):
        is_vault = y >= STAGE_B_START_YEAR
        out_dir = (vault if is_vault else sa) / "months"
        out = out_dir / f"{a.symbol}_M1_{y}_{m:02d}.parquet"
        if out.exists():
            print(f"{y}-{m:02d}: уже есть", flush=True)
            continue
        url = BASE_URL.format(sym=a.symbol, y=y, m=m)
        zpath = raw / f"Exness_{a.symbol}_{y}_{m:02d}.zip"
        t0 = time.time()
        download(url, zpath)
        bars = ticks_to_m1(zpath)
        bars.to_parquet(out)
        if not a.keep_zip:
            zpath.unlink()
        # Для «сейфа» печатаем только служебное — без цен и статистики.
        if is_vault:
            print(f"{y}-{m:02d}: в сейф ({time.time()-t0:.0f} c)", flush=True)
        else:
            print(f"{y}-{m:02d}: {len(bars)} баров ({time.time()-t0:.0f} c)", flush=True)
    print("ГОТОВО", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
