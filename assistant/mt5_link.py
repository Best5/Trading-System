"""Связь с терминалом MetaTrader 5 (только Windows): тики, счёт, символ, ваши позиции.

Ассистент ничего не открывает и не закрывает — только читает данные терминала.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from pathlib import Path

import pandas as pd


@dataclass
class SymbolInfo:
    contract: float = 100.0
    vol_min: float = 0.01
    vol_step: float = 0.01
    vol_max: float = 100.0
    digits: int = 2


class MT5Link:
    def __init__(self, symbol: str, terminal_path: str = "", server_offset_hours: float = 0.0):
        import MetaTrader5 as mt5  # Windows-пакет: pip install MetaTrader5
        self.mt5 = mt5
        ok = mt5.initialize(terminal_path) if terminal_path else mt5.initialize()
        if not ok:
            raise RuntimeError(f"MT5 не запущен или не отвечает: {mt5.last_error()}. Откройте терминал Exness и войдите в счёт.")
        self.symbol = symbol
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Символ {symbol} не найден в терминале. Проверьте имя (XAUUSD, XAUUSDm …) в config.ini.")
        self.offset = pd.Timedelta(hours=server_offset_hours)

    def ticks(self, t_from: pd.Timestamp, t_to: pd.Timestamp) -> pd.DataFrame:
        a = (t_from + self.offset).to_pydatetime().astimezone(timezone.utc)
        b = (t_to + self.offset).to_pydatetime().astimezone(timezone.utc)
        arr = self.mt5.copy_ticks_range(self.symbol, a, b, self.mt5.COPY_TICKS_ALL)
        if arr is None or len(arr) == 0:
            return pd.DataFrame(columns=["ts", "bid", "ask"])
        df = pd.DataFrame(arr)
        df["ts"] = pd.to_datetime(df["time_msc"], unit="ms", utc=True) - self.offset
        df = df[(df.bid > 0) & (df.ask > 0)]
        return df[["ts", "bid", "ask"]]

    def tick(self):
        t = self.mt5.symbol_info_tick(self.symbol)
        return (t.bid, t.ask) if t else (float("nan"), float("nan"))

    def balance(self) -> tuple[float, str]:
        a = self.mt5.account_info()
        return (a.balance, a.currency) if a else (float("nan"), "USD")

    def symbol_info(self) -> SymbolInfo:
        s = self.mt5.symbol_info(self.symbol)
        return SymbolInfo(s.trade_contract_size, s.volume_min, s.volume_step, s.volume_max, s.digits)

    def positions(self) -> list[dict]:
        ps = self.mt5.positions_get(symbol=self.symbol) or []
        out = []
        for p in ps:
            out.append({"ticket": p.ticket, "side": 1 if p.type == 0 else -1, "volume": p.volume,
                        "open": p.price_open, "sl": p.sl, "tp": p.tp, "profit": p.profit,
                        "time": pd.Timestamp(p.time, unit="s", tz="UTC") - self.offset})
        return out

    def common_files(self) -> Path:
        return Path(self.mt5.terminal_info().commondata_path) / "Files"


class ReplayLink:
    """Подмена MT5 для проверки: цены берутся из исторических минуток на момент now."""

    def __init__(self, m1: pd.DataFrame, now: pd.Timestamp, out_dir: Path, balance: float = 50_000.0, positions=None):
        self.m1, self.now, self.out = m1, now, Path(out_dir)
        self._bal = balance
        self._pos = positions or []

    def ticks(self, t_from, t_to):
        return pd.DataFrame(columns=["ts", "bid", "ask"])

    def tick(self):
        r = self.m1[self.m1.index < self.now.floor("min")].iloc[-1]
        return float(r.bid_close), float(r.ask_close)

    def balance(self):
        return self._bal, "USD"

    def symbol_info(self):
        return SymbolInfo()

    def positions(self):
        return self._pos

    def common_files(self):
        self.out.mkdir(parents=True, exist_ok=True)
        return self.out
