"""«Сейф-3»: закрытый период 2016-01…2018-06 (разогрев с 2015-08) — см. PREREGISTRATION_OWN1.md.

Скачивание: python -I src/data/holdout3.py download   (печатает только ход загрузки, без цен и статистики)
Чтение: load_holdout(candidate_id) — только при наличии допуска holdout/ACCESS_GRANTED.json, каждое чтение в журнал.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exness_downloader import BASE_URL, download, month_range, ticks_to_m1  # noqa: E402
from micro_features import micro  # noqa: E402

ROOT = Path("/home/claude/market_data/holdout3")
ACCESS = ROOT / "ACCESS_GRANTED.json"
LOG = ROOT / "access_log.jsonl"
START, END = "2015-08", "2018-06"
EVAL_START = pd.Timestamp("2016-01-01", tz="UTC")
EVAL_END = pd.Timestamp("2018-07-01", tz="UTC")


class HoldoutLocked(PermissionError):
    pass


def _log(ev: dict):
    ev["at"] = datetime.now(timezone.utc).isoformat()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def download_all():
    (ROOT / "months").mkdir(parents=True, exist_ok=True)
    (ROOT / "micro").mkdir(parents=True, exist_ok=True)
    raw = ROOT / "raw"
    raw.mkdir(exist_ok=True)
    for y, m in month_range(START, END):
        out_m = ROOT / "months" / f"XAUUSD_M1_{y}_{m:02d}.parquet"
        out_u = ROOT / "micro" / f"XAUUSD_MICRO_{y}_{m:02d}.parquet"
        if out_m.exists() and out_u.exists():
            continue
        t0 = time.time()
        z = raw / f"Exness_XAUUSD_{y}_{m:02d}.zip"
        download(BASE_URL.format(sym="XAUUSD", y=y, m=m), z)
        ticks_to_m1(z).to_parquet(out_m)
        micro(z).to_parquet(out_u)
        z.unlink()
        print(f"{y}-{m:02d}: сохранено ({time.time()-t0:.0f} c)", flush=True)
    print("ГОТОВО", flush=True)


def grant(report: Path, candidates: list[str]):
    if not candidates:
        raise ValueError("Нет кандидатов, прошедших исследование")
    p = {"granted_at": datetime.now(timezone.utc).isoformat(), "report": str(report),
         "report_sha256": hashlib.sha256(Path(report).read_bytes()).hexdigest(), "candidates": candidates}
    ACCESS.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    _log({"event": "grant", **p})


def load_holdout(candidate_id: str):
    """Возвращает (m1, micro) за 2015-08…2018-06; учитывать сделки только с EVAL_START."""
    if not ACCESS.exists():
        _log({"event": "denied", "candidate": candidate_id})
        raise HoldoutLocked("Сейф-3 закрыт: кандидат не прошёл исследование")
    g = json.loads(ACCESS.read_text(encoding="utf-8"))
    if candidate_id not in g["candidates"]:
        _log({"event": "denied", "candidate": candidate_id})
        raise HoldoutLocked(f"{candidate_id} не допущен к сейфу-3")
    prev = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []
    _log({"event": "read", "candidate": candidate_id,
          "repeat": any(e.get("event") == "read" and e.get("candidate") == candidate_id for e in prev)})
    m1 = pd.concat([pd.read_parquet(f) for f in sorted((ROOT / "months").glob("*.parquet"))]).sort_index()
    mi = pd.concat([pd.read_parquet(f) for f in sorted((ROOT / "micro").glob("*.parquet"))]).sort_index()
    return m1, mi


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "download":
    download_all()
