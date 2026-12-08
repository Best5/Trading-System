"""История цен для ассистента: месяцы из открытого архива тиков Exness + свежие тики из MT5.

Тики → минутки и микроструктура строятся теми же функциями, что и в бэктестах
(src/data/exness_downloader.ticks_frame_to_m1, src/data/micro_features.ticks_frame_to_micro).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src/data"))
import exness_downloader as EX  # noqa: E402
import micro_features as MF  # noqa: E402


def _months(start: pd.Timestamp, end: pd.Timestamp):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


class ArchiveStore:
    """Кэш месяцев архива Exness в data_dir (parquet). Текущий и прошлый месяц обновляются раз в refresh_hours."""

    def __init__(self, data_dir: Path, symbol: str = "XAUUSD", history_start: str = "2025-07-01", refresh_hours: float = 6):
        self.dir = Path(data_dir)
        (self.dir / "m1").mkdir(parents=True, exist_ok=True)
        (self.dir / "micro").mkdir(parents=True, exist_ok=True)
        (self.dir / "tmp").mkdir(parents=True, exist_ok=True)
        self.symbol = symbol
        self.start = pd.Timestamp(history_start, tz="UTC")
        self.refresh = refresh_hours * 3600

    def _paths(self, y, m):
        return (self.dir / "m1" / f"{self.symbol}_M1_{y}_{m:02d}.parquet",
                self.dir / "micro" / f"{self.symbol}_MICRO_{y}_{m:02d}.parquet")

    def ensure(self, now: pd.Timestamp, log=print):
        months = list(_months(self.start, now))
        recent = set(months[-2:])
        for y, m in months:
            p1, p2 = self._paths(y, m)
            fresh = p1.exists() and p2.exists()
            if fresh and (y, m) in recent and time.time() - p1.stat().st_mtime > self.refresh:
                fresh = False
            if fresh:
                continue
            url = EX.BASE_URL.format(sym=self.symbol, y=y, m=m)
            z = self.dir / "tmp" / f"{self.symbol}_{y}_{m:02d}.zip"
            log(f"Загружаю архив Exness {y}-{m:02d} …")
            try:
                EX.download(url, z)
            except Exception as e:  # месяц ещё не опубликован / нет сети
                log(f"  не удалось ({e}); пропускаю")
                continue
            EX.ticks_to_m1(z).to_parquet(p1)
            MF.micro(z).to_parquet(p2)
            z.unlink(missing_ok=True)

    def load(self):
        f1 = sorted((self.dir / "m1").glob(f"{self.symbol}_M1_*.parquet"))
        f2 = sorted((self.dir / "micro").glob(f"{self.symbol}_MICRO_*.parquet"))
        m1 = pd.concat([pd.read_parquet(f) for f in f1]).sort_index()
        mi = pd.concat([pd.read_parquet(f) for f in f2]).sort_index()
        for d in (m1, mi):
            d.index = d.index.as_unit("ns")
        return m1[~m1.index.duplicated()], mi[~mi.index.duplicated()]


class LocalStore:
    """Для проверки без MT5: данные из локальных папок проекта (market_data)."""

    def __init__(self, root: Path, start: str = "2025-07-01"):
        self.root = Path(root)
        self.start = pd.Timestamp(start, tz="UTC")

    def ensure(self, now, log=print):
        pass

    def load(self):
        out = []
        for sub, pat in (("months", "*_M1_*.parquet"), ("micro", "*_MICRO_*.parquet")):
            files = []
            for d in ("stage_a", "vault"):
                files += sorted((self.root / d / sub).glob(pat))
            df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
            df.index = df.index.as_unit("ns")
            df = df[~df.index.duplicated()]
            out.append(df[df.index >= self.start])
        return out[0], out[1]


def ticks_to_bars(ticks: pd.DataFrame):
    """ticks: колонки ts (UTC), bid, ask → (m1, micro) по логике бэктеста."""
    if ticks is None or ticks.empty:
        return None, None
    t = ticks[["ts", "bid", "ask"]].copy()
    t["ts"] = pd.to_datetime(t["ts"], utc=True)
    t["bid"] = t["bid"].astype("float64")
    t["ask"] = t["ask"].astype("float64")
    return EX.ticks_frame_to_m1(t.copy()), MF.ticks_frame_to_micro(t.copy())


def merge(base_m1, base_mi, gap_m1, gap_mi, now: pd.Timestamp):
    """Архив + свежие бары MT5; только закрытые минуты (< начала текущей минуты)."""
    m1, mi = base_m1, base_mi
    if gap_m1 is not None and len(gap_m1):
        g1 = gap_m1[gap_m1.index > base_m1.index.max()]
        g2 = gap_mi[gap_mi.index > base_mi.index.max()]
        g1.index = g1.index.as_unit("ns")
        g2.index = g2.index.as_unit("ns")
        m1 = pd.concat([base_m1, g1])
        mi = pd.concat([base_mi, g2])
    cut = now.floor("min")
    return m1[m1.index < cut], mi[mi.index < cut]


def utcnow() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))
