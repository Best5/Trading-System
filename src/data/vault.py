"""«Сейф» для данных этапа B (январь 2025 – ноябрь 2026).

Правила:
- Данные этапа A (2022–2024) доступны всегда через load_stage_a().
- Данные этапа B выдаются load_stage_b() только если в сейфе лежит файл допуска
  ACCESS_GRANTED.json, созданный grant_access() по отчёту, который прошёл все планки
  этапа A. Каждая выдача пишется в журнал vault/access_log.jsonl.
- Каждый кандидат запускается на этапе B один раз; повторный запуск того же
  кандидата фиксируется и помечается в журнале.

Это программный замок: он защищает от случайного «подглядывания» кода в будущее.
Решение об открытии принимает исследователь (Claude) по факту прохождения этапа A.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("/home/claude/market_data")
STAGE_A_DIR = DATA_ROOT / "stage_a"
VAULT_DIR = DATA_ROOT / "vault"
ACCESS_FILE = VAULT_DIR / "ACCESS_GRANTED.json"
ACCESS_LOG = VAULT_DIR / "access_log.jsonl"

STAGE_A_START = pd.Timestamp("2022-01-01", tz="UTC")
STAGE_A_END = pd.Timestamp("2025-01-01", tz="UTC")  # не включительно


class VaultLocked(PermissionError):
    pass


def _load_months(folder: Path, symbol: str) -> pd.DataFrame:
    files = sorted(folder.glob(f"{symbol}_M1_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Нет данных в {folder}")
    return pd.concat([pd.read_parquet(f) for f in files]).sort_index()


def load_stage_a(symbol: str = "XAUUSD") -> pd.DataFrame:
    df = _load_months(STAGE_A_DIR / "months", symbol)
    # Жёсткая обрезка: даже если файл случайно попал не туда, будущее не протечёт.
    return df[(df.index >= STAGE_A_START) & (df.index < STAGE_A_END)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _log(event: dict) -> None:
    event["at"] = datetime.now(timezone.utc).isoformat()
    with open(ACCESS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def grant_access(stage_a_report: Path, passed_candidates: list[str]) -> None:
    """Открывает сейф. Вызывается только после проверки, что кандидаты прошли этап A."""
    if not passed_candidates:
        raise ValueError("Нет кандидатов, прошедших этап A — сейф не открывается.")
    stage_a_report = Path(stage_a_report)
    payload = {
        "granted_at": datetime.now(timezone.utc).isoformat(),
        "report": str(stage_a_report),
        "report_sha256": _sha256(stage_a_report),
        "candidates": passed_candidates,
    }
    ACCESS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _log({"event": "grant", **payload})


def load_stage_b(candidate_id: str, symbol: str = "XAUUSD") -> pd.DataFrame:
    if not ACCESS_FILE.exists():
        _log({"event": "denied", "candidate": candidate_id, "reason": "нет допуска"})
        raise VaultLocked("Сейф закрыт: этап A ещё не пройден.")
    grant = json.loads(ACCESS_FILE.read_text(encoding="utf-8"))
    if candidate_id not in grant["candidates"]:
        _log({"event": "denied", "candidate": candidate_id, "reason": "кандидат не прошёл этап A"})
        raise VaultLocked(f"Кандидат {candidate_id} не прошёл этап A.")
    if _sha256(Path(grant["report"])) != grant["report_sha256"]:
        _log({"event": "denied", "candidate": candidate_id, "reason": "отчёт этапа A изменён"})
        raise VaultLocked("Отчёт этапа A изменён после выдачи допуска.")
    previous = []
    if ACCESS_LOG.exists():
        previous = [json.loads(l) for l in ACCESS_LOG.read_text(encoding="utf-8").splitlines()]
    repeat = any(e.get("event") == "read" and e.get("candidate") == candidate_id for e in previous)
    _log({"event": "read", "candidate": candidate_id, "repeat": repeat})
    return _load_months(VAULT_DIR / "months", symbol)
