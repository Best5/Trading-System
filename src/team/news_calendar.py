"""Календарь важных событий США для менеджера новостей.

Источники (официальные):
- FOMC: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm — решение в 14:00 ET
- CPI: https://www.bls.gov/bls/news-release/cpi.htm — 08:30 ET
- NFP (Employment Situation): https://www.bls.gov/bls/news-release/empsit.htm — 08:30 ET
В октябре 2025 CPI и NFP не публиковались (приостановка работы правительства США).

Только расписание, никаких цен — поэтому даты 2025–2026 не нарушают «сейф».
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")

FOMC = """
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28
"""

CPI = """
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10
2022-09-13 2022-10-13 2022-11-10 2022-12-13 2023-01-12 2023-02-14 2023-03-14 2023-04-12
2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14
2024-09-11 2024-10-10 2024-11-13 2024-12-11 2025-01-15 2025-02-12 2025-03-12 2025-04-10
2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18 2026-01-13
2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11
2026-10-14 2026-11-10
"""

NFP = """
2022-01-07 2022-02-04 2022-03-04 2022-04-01 2022-05-06 2022-06-03 2022-07-08 2022-08-05
2022-09-02 2022-10-07 2022-11-04 2022-12-02 2023-01-06 2023-02-03 2023-03-10 2023-04-07
2023-05-05 2023-06-02 2023-07-07 2023-08-04 2023-09-01 2023-10-06 2023-11-03 2023-12-08
2024-01-05 2024-02-02 2024-03-08 2024-04-05 2024-05-03 2024-06-07 2024-07-05 2024-08-02
2024-09-06 2024-10-04 2024-11-01 2024-12-06 2025-01-10 2025-02-07 2025-03-07 2025-04-04
2025-05-02 2025-06-06 2025-07-03 2025-08-01 2025-09-05 2025-11-20 2025-12-16 2026-01-09
2026-02-11 2026-03-06 2026-04-03 2026-05-08 2026-06-05 2026-07-02 2026-08-07 2026-09-04
2026-10-02 2026-11-06
"""

# окно запрета: (минут до, минут после)
BLACKOUT = {"FOMC": (60, 120), "CPI": (30, 60), "NFP": (30, 60)}
TIME_ET = {"FOMC": (14, 0), "CPI": (8, 30), "NFP": (8, 30)}


def events() -> pd.DataFrame:
    rows = []
    for name, block in (("FOMC", FOMC), ("CPI", CPI), ("NFP", NFP)):
        h, m = TIME_ET[name]
        for d in block.split():
            local = pd.Timestamp(f"{d} {h:02d}:{m:02d}").tz_localize(ET)
            rows.append({"event": name, "time": local.tz_convert("UTC")})
    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    b = df["event"].map(BLACKOUT)
    df["start"] = df["time"] - pd.to_timedelta([x[0] for x in b], unit="min")
    df["end"] = df["time"] + pd.to_timedelta([x[1] for x in b], unit="min")
    return df


class NewsManager:
    def __init__(self, scale: float = 1.0):
        ev = events()
        if scale != 1.0:
            ev["start"] = ev["time"] - (ev["time"] - ev["start"]) * scale
            ev["end"] = ev["time"] + (ev["end"] - ev["time"]) * scale
        self.ev = ev
        self._start = ev["start"].values
        self._end = ev["end"].values
        self.event_days = set(ev["time"].dt.date)

    def blackout(self, t: pd.Timestamp) -> str | None:
        """Название события, если время t в окне запрета, иначе None."""
        tv = t.tz_convert("UTC").to_datetime64()
        mask = (self._start <= tv) & (tv <= self._end)
        if mask.any():
            return str(self.ev["event"][mask.argmax()])
        return None

    def minutes_to_next(self, t: pd.Timestamp) -> float:
        tv = t.tz_convert("UTC").to_datetime64()
        fut = self.ev["time"].values[self.ev["time"].values > tv]
        return float((fut[0] - tv) / pd.Timedelta(minutes=1)) if len(fut) else 1e9

    def is_event_day(self, t: pd.Timestamp) -> bool:
        return t.tz_convert("UTC").date() in self.event_days
