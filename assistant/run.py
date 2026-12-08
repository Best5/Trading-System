"""Запуск ассистента A2C + AI-команда.

    python assistant/run.py                 — живой режим (MT5 должен быть открыт)
    python assistant/run.py --replay 2026-12-01T16:02 --local-data /home/claude/market_data   — проверка на истории
"""
from __future__ import annotations

import argparse
import configparser
import csv
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from advisor import Advisor  # noqa: E402
import store as S  # noqa: E402
from mt5_link import MT5Link, ReplayLink  # noqa: E402


def write_state(ad, folder: Path):
    """Файл для индикатора MT5 (UTF-16, key=value). Пишем атомарно, чтобы индикатор не прочитал половину."""
    folder.mkdir(parents=True, exist_ok=True)
    st = ad.state
    rows = [f"{k}={v}" for k, v in st.items() if k != "lines"]
    for i, (c, t) in enumerate(st.get("lines", []), 1):
        rows.append(f"line{i}={c}|{t}")
    rows.append(f"lines={len(st.get('lines', []))}")
    tmp = folder / "A2CT_state.tmp"
    tmp.write_text("\n".join(rows) + "\n", encoding="utf-16")
    os.replace(tmp, folder / "A2CT_state.txt")


def journal(ad, path: Path, seen: set):
    new = [s for s in ad.new_signals if s["id"] not in seen]
    if not new:
        return []
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(new[0].keys()))
        if not exists:
            w.writeheader()
        for s in new:
            w.writerow(s)
            seen.add(s["id"])
    return new


def show(ad):
    os.system("cls" if os.name == "nt" else "clear")
    for c, t in ad.lines:
        print(t)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.ini"))
    ap.add_argument("--replay", help="момент времени UTC для проверки на истории, напр. 2026-12-01T16:02")
    ap.add_argument("--local-data", help="папка market_data проекта (для --replay)")
    ap.add_argument("--once", action="store_true", help="один расчёт и выход")
    a = ap.parse_args(argv)
    cfg = configparser.ConfigParser()
    cfg.read(a.config, encoding="utf-8")
    c = cfg["assistant"]
    data_dir = Path(c.get("data_dir", str(HERE / "data")))
    adv = Advisor(ROOT / c.get("candidate", "configs/candidate_A2CT.json"), c.get("model_start", "2026-01-01"),
                  c.getfloat("risk_pct", 0.5))
    seen = set()

    if a.replay:
        now = pd.Timestamp(a.replay, tz="UTC")
        st = S.LocalStore(Path(a.local_data), c.get("history_start", "2025-07-01"))
        m1, mi = st.load()
        m1, mi = m1[m1.index < now.floor("min")], mi[mi.index < now.floor("min")]
        link = ReplayLink(m1, now, data_dir / "replay_out")
        t0 = time.time()
        adv.evaluate(m1, mi)
        ad = adv.advise(link, now, m1)
        print(f"(расчёт {time.time() - t0:.0f} c)")
        write_state(ad, link.common_files())
        journal(ad, data_dir / "replay_out" / "journal.csv", seen)
        for col, t in ad.lines:
            print(f"[{col}] {t}")
        return 0

    link = MT5Link(c.get("symbol", "XAUUSD"), c.get("terminal_path", ""), c.getfloat("server_offset_hours", 0.0))
    store = S.ArchiveStore(data_dir, c.get("archive_symbol", "XAUUSD"), c.get("history_start", "2025-07-01"))
    print("Готовлю историю (первый запуск: загрузка архива Exness, 10–30 минут)…")
    store.ensure(S.utcnow())
    base_m1, base_mi = store.load()
    last_reload = time.time()
    gap_ticks = pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "bid": pd.Series(dtype="float64"),
                              "ask": pd.Series(dtype="float64")})
    eval_mark = None
    files = link.common_files()
    interval = c.getint("refresh_seconds", 20)
    while True:
        now = S.utcnow()
        if time.time() - last_reload > 6 * 3600:
            store.ensure(now)
            base_m1, base_mi = store.load()
            gap_ticks = gap_ticks[gap_ticks.ts > base_m1.index.max()]
            last_reload = time.time()
        t_from = gap_ticks.ts.max() if len(gap_ticks) else base_m1.index.max() + pd.Timedelta(minutes=1)
        new = link.ticks(pd.Timestamp(t_from), now)
        if len(new):
            new = new.assign(ts=pd.to_datetime(new.ts, utc=True))
            new = new[new.ts > t_from]
            gap_ticks = pd.concat([gap_ticks, new], ignore_index=True) if len(gap_ticks) else new.reset_index(drop=True)
        g1, g2 = S.ticks_to_bars(gap_ticks[gap_ticks.ts >= base_m1.index.max() + pd.Timedelta(minutes=1)])
        m1, mi = S.merge(base_m1, base_mi, g1, g2, now)
        # полный пересчёт модели и команды раз в минуту (занимает доли секунды)
        if eval_mark is None or now.floor("min") > eval_mark:
            adv.evaluate(m1, mi)
            eval_mark = now.floor("min")
        ad = adv.advise(link, now, m1)
        write_state(ad, files)
        fresh = journal(ad, data_dir / "journal.csv", seen)
        show(ad)
        if fresh and os.name == "nt":
            import winsound
            winsound.MessageBeep()
        if a.once:
            return 0
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
