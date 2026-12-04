//+------------------------------------------------------------------+
//|                                              GoldDayPyramid.mq5   |
//|  Дневной бот XAUUSD для MetaTrader 5 (Exness)                     |
//|                                                                    |
//|  Правила владельца (04.12.2026):                                   |
//|   - торговля каждый торговый день, на любой сессии;                |
//|   - до 5 сделок в день, цель дня $1000+ чистыми;                   |
//|   - лот каждой позиции от 0.5 до 1.0;                              |
//|   - когда позиция набирает +$500 чистыми:                          |
//|       * её стоп переносится на +$100 чистыми                       |
//|         (спред, комиссия и своп учтены);                           |
//|       * можно открыть ещё одну позицию (добор).                    |
//|                                                                    |
//|  Режимы входа: ручной (бот только ведёт ваши сделки),             |
//|  пробой диапазона открытия сессий (ORB), откат к EMA на M5.        |
//|                                                                    |
//|  ВНИМАНИЕ: сначала только демо-счёт. Бэктест этих правил —         |
//|  в reports/bot_gdp/ репозитория Best5/Trading-System.              |
//+------------------------------------------------------------------+
#property copyright "Best5 / Trading-System"
#property version   "1.00"
#property description "XAUUSD day bot: 0.5-1 lot, max 5 trades/day, +$500 -> lock +$100 and add"

#include <Trade/Trade.mqh>

//--- перечисления
enum ENUM_ENTRY_MODE
  {
   ENTRY_MANUAL       = 0, // Ручной вход: бот только ведёт позиции
   ENTRY_ORB          = 1, // Пробой диапазона открытия сессий
   ENTRY_EMA_PULLBACK = 2, // Откат к EMA21 по тренду (M5)
   ENTRY_ORB_AND_EMA  = 3  // Оба сигнала
  };

enum ENUM_LOT_MODE
  {
   LOT_FIXED = 0, // Фиксированный лот
   LOT_RISK  = 1  // Лот от риска в $ (в пределах мин-макс)
  };

enum ENUM_ADD_SL_MODE
  {
   ADD_SL_OWN    = 0, // Добор со своим стопом (как новая сделка)
   ADD_SL_BASKET = 1  // Общий стоп: вся цепочка закрывается не хуже +$100
  };

//--- входные параметры
input group "=== Общие ==="
input ulong            InpMagic                 = 2026120401;   // Magic-номер бота
input ENUM_ENTRY_MODE  InpEntryMode             = ENTRY_ORB;    // Режим входа
input bool             InpManageManualTrades    = true;         // Вести и ручные сделки (magic 0)
input int              InpServerUtcOffsetHours  = 0;            // Сдвиг времени сервера от UTC (Exness = 0)

input group "=== Лоты ==="
input ENUM_LOT_MODE    InpLotMode               = LOT_FIXED;    // Способ расчёта лота
input double           InpFixedLot              = 0.5;          // Фиксированный лот
input double           InpMinLot                = 0.5;          // Минимальный лот
input double           InpMaxLot                = 1.0;          // Максимальный лот
input double           InpRiskPerTradeUSD       = 400.0;        // Риск на сделку, $ (для LOT_RISK)

input group "=== Дневные правила ==="
input int              InpMaxTradesPerDay       = 5;            // Максимум сделок в день
input bool             InpCountAddsAsTrades     = true;         // Доборы считаются сделками
input int              InpMaxOpenChains         = 1;            // Одновременно открытых цепочек
input double           InpDailyTargetUSD        = 1000.0;       // Цель дня, $ чистыми
input bool             InpCloseAllAtTarget      = true;         // При цели закрыть всё и остановиться
input double           InpDailyMaxLossUSD       = 1000.0;       // Дневной лимит убытка, $ (0 = выкл)
input int              InpCloseHourUTC          = 20;           // Закрытие всех позиций, час UTC
input int              InpCloseMinuteUTC        = 45;           // Закрытие всех позиций, минута
input int              InpNoNewEntryMinutes     = 30;           // Без новых входов за N минут до закрытия
input double           InpMaxSpreadPrice        = 0.40;         // Макс. спред для входа, $ за унцию

input group "=== Добор и перенос стопа ==="
input double           InpAddTriggerUSD         = 500.0;        // Прибыль позиции для добора, $
input double           InpLockProfitUSD         = 100.0;        // Фиксируемая прибыль, $ чистыми
input int              InpMaxAddsPerChain       = 2;            // Максимум доборов в цепочке
input ENUM_ADD_SL_MODE InpAddSLMode             = ADD_SL_OWN;   // Стоп добора
input bool             InpStepLock              = false;        // Каждые следующие +$500 поднимать стоп ещё на $500
input double           InpCommissionRoundTurn   = 0.0;          // Комиссия за лот туда-обратно, $ (Standard 0, Raw ~7)

input group "=== Стоп-лосс входа ==="
input ENUM_TIMEFRAMES  InpAtrTF                 = PERIOD_M15;   // Таймфрейм ATR
input int              InpAtrPeriod             = 14;           // Период ATR
input double           InpSlAtrMult             = 1.5;          // Стоп = ATR x
input double           InpMinSlPrice            = 2.0;          // Мин. стоп, $ за унцию
input double           InpMaxSlPrice            = 15.0;         // Макс. стоп, $ за унцию
input double           InpTakeProfitR           = 0.0;          // Тейк в R (0 = без тейка)

input group "=== ORB: пробой диапазона открытия ==="
input int              InpOrbMinutes            = 30;           // Длина диапазона, минут
input int              InpOrbValidMinutes       = 120;          // Сколько минут ждать пробой
input bool             InpOrbAsia               = true;         // Азия
input int              InpOrbAsiaOpenUTC        = 0;            // Азия: открытие, минута дня UTC (0 = 00:00)
input bool             InpOrbLondon             = true;         // Лондон
input int              InpOrbLondonOpenUTC      = 420;          // Лондон: 07:00 UTC
input bool             InpOrbNewYork            = true;         // Нью-Йорк
input int              InpOrbNewYorkOpenUTC     = 810;          // Нью-Йорк: 13:30 UTC

input group "=== Откат к EMA (M5) ==="
input int              InpEmaFast               = 9;            // EMA быстрая
input int              InpEmaMid                = 21;           // EMA средняя (уровень отката)
input int              InpEmaSlow               = 50;           // EMA медленная
input int              InpH1TrendEma            = 50;           // EMA тренда на H1

//--- глобальные
CTrade   g_trade;
int      g_hAtr = INVALID_HANDLE;
int      g_hEmaF = INVALID_HANDLE, g_hEmaM = INVALID_HANDLE, g_hEmaS = INVALID_HANDLE, g_hEmaH1 = INVALID_HANDLE;
datetime g_dayStart = 0;
bool     g_dayStopped = false;
string   g_dayStopReason = "";
bool     g_sessDone[3];
datetime g_lastM5Bar = 0;
string   g_gvPrefix;

//+------------------------------------------------------------------+
//| Вспомогательные функции                                           |
//+------------------------------------------------------------------+
double ValuePerPriceUnit()   // $ за движение цены на 1.0 при объёме 1 лот
  {
   double tv = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double ts = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   if(ts <= 0.0)
      return 0.0;
   return tv / ts;            // XAUUSD на USD-счёте: 100
  }

double NormalizeLot(double lot)
  {
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(step <= 0.0)
      step = 0.01;
   lot = MathFloor(lot / step + 1e-9) * step;
   lot = MathMax(lot, vmin);
   lot = MathMin(lot, vmax);
   return NormalizeDouble(lot, 2);
  }

double RoundPriceUp(double p)
  {
   double ts = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   return NormalizeDouble(MathCeil(p / ts - 1e-9) * ts, _Digits);
  }

double RoundPriceDown(double p)
  {
   double ts = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   return NormalizeDouble(MathFloor(p / ts + 1e-9) * ts, _Digits);
  }

bool IsOurMagic(long magic)
  {
   if(magic == (long)InpMagic)
      return true;
   if(magic == 0 && (InpManageManualTrades || InpEntryMode == ENTRY_MANUAL))
      return true;
   return false;
  }

datetime UtcToServer(datetime utc) { return utc + InpServerUtcOffsetHours * 3600; }
datetime ServerToUtc(datetime srv) { return srv - InpServerUtcOffsetHours * 3600; }

int UtcMinuteOfDay()
  {
   MqlDateTime t;
   TimeToStruct(ServerToUtc(TimeCurrent()), t);
   return t.hour * 60 + t.min;
  }

datetime UtcDayStart()
  {
   datetime u = ServerToUtc(TimeCurrent());
   return u - (u % 86400);
  }

string GvName(string kind, ulong id) { return g_gvPrefix + kind + "_" + (string)id; }

double GvGet(string kind, ulong id, double def = 0.0)
  {
   string n = GvName(kind, id);
   if(GlobalVariableCheck(n))
      return GlobalVariableGet(n);
   return def;
  }

void GvSet(string kind, ulong id, double v) { GlobalVariableSet(GvName(kind, id), v); }

//+------------------------------------------------------------------+
//| Чистый результат позиции: прибыль + своп - комиссия туда-обратно |
//+------------------------------------------------------------------+
double PositionNetUSD()
  {
   double vol = PositionGetDouble(POSITION_VOLUME);
   return PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP) - InpCommissionRoundTurn * vol;
  }

//| Цена стопа, при которой позиция закроется с чистым результатом money
double PriceForNet(long type, double openPrice, double vol, double swap, double money)
  {
   double vpp = ValuePerPriceUnit();
   double dist = (money + InpCommissionRoundTurn * vol - swap) / (vol * vpp);
   if(type == POSITION_TYPE_BUY)
      return RoundPriceUp(openPrice + dist);
   return RoundPriceDown(openPrice - dist);
  }

//+------------------------------------------------------------------+
//| Дневная статистика по истории сделок                              |
//+------------------------------------------------------------------+
void DayStats(double &realized, int &entries)
  {
   realized = 0.0;
   entries = 0;
   datetime from = UtcToServer(UtcDayStart());
   if(!HistorySelect(from, TimeCurrent() + 60))
      return;
   int n = HistoryDealsTotal();
   for(int i = 0; i < n; i++)
     {
      ulong d = HistoryDealGetTicket(i);
      if(d == 0)
         continue;
      if(HistoryDealGetString(d, DEAL_SYMBOL) != _Symbol)
         continue;
      if(!IsOurMagic(HistoryDealGetInteger(d, DEAL_MAGIC)))
         continue;
      long entry = HistoryDealGetInteger(d, DEAL_ENTRY);
      realized += HistoryDealGetDouble(d, DEAL_PROFIT) + HistoryDealGetDouble(d, DEAL_SWAP)
                  + HistoryDealGetDouble(d, DEAL_COMMISSION) + HistoryDealGetDouble(d, DEAL_FEE);
      if(entry == DEAL_ENTRY_IN)
        {
         bool isAdd = (StringFind(HistoryDealGetString(d, DEAL_COMMENT), "GDP add") >= 0);
         if(!isAdd || InpCountAddsAsTrades)
            entries++;
        }
     }
  }

double FloatingNet(int &openCount, int &chains)
  {
   double sum = 0.0;
   openCount = 0;
   chains = 0;
   ulong ids[];
   ArrayResize(ids, 0);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol)
         continue;
      if(!IsOurMagic(PositionGetInteger(POSITION_MAGIC)))
         continue;
      sum += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP)
             - InpCommissionRoundTurn * PositionGetDouble(POSITION_VOLUME) * 0.5;   // комиссия за выход
      openCount++;
      ulong chain = (ulong)GvGet("c", t, (double)t);
      bool seen = false;
      for(int k = 0; k < ArraySize(ids); k++)
         if(ids[k] == chain)
            seen = true;
      if(!seen)
        {
         int k = ArraySize(ids);
         ArrayResize(ids, k + 1);
         ids[k] = chain;
        }
     }
   chains = ArraySize(ids);
   return sum;
  }

void CloseAll(string reason)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol)
         continue;
      if(!IsOurMagic(PositionGetInteger(POSITION_MAGIC)))
         continue;
      if(!g_trade.PositionClose(t))
         PrintFormat("Не удалось закрыть %I64u: %d", t, g_trade.ResultRetcode());
     }
   PrintFormat("Закрыты все позиции: %s", reason);
  }

//+------------------------------------------------------------------+
//| Стоп входа (дистанция в цене)                                     |
//+------------------------------------------------------------------+
double EntrySlDistance()
  {
   double atr[];
   if(CopyBuffer(g_hAtr, 0, 1, 1, atr) != 1)
      return -1.0;
   double d = atr[0] * InpSlAtrMult;
   d = MathMax(d, InpMinSlPrice);
   d = MathMin(d, InpMaxSlPrice);
   return d;
  }

double LotForEntry(double slDist)
  {
   double lot = InpFixedLot;
   if(InpLotMode == LOT_RISK)
     {
      double perLot = slDist * ValuePerPriceUnit() + InpCommissionRoundTurn;
      if(perLot <= 0.0)
         return -1.0;
      lot = InpRiskPerTradeUSD / perLot;
      if(lot < InpMinLot)
         return -1.0;           // даже минимальный лот превышает риск — пропуск
     }
   lot = MathMax(lot, InpMinLot);
   lot = MathMin(lot, InpMaxLot);
   return NormalizeLot(lot);
  }

bool SpreadOk()
  {
   double sp = SymbolInfoDouble(_Symbol, SYMBOL_ASK) - SymbolInfoDouble(_Symbol, SYMBOL_BID);
   return sp <= InpMaxSpreadPrice;
  }

bool StopIsValid(long type, double sl)
  {
   double pt = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double lvl = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * pt;
   if(type == POSITION_TYPE_BUY)
      return sl < SymbolInfoDouble(_Symbol, SYMBOL_BID) - lvl;
   return sl > SymbolInfoDouble(_Symbol, SYMBOL_ASK) + lvl;
  }

//+------------------------------------------------------------------+
//| Открытие позиции                                                  |
//+------------------------------------------------------------------+
ulong OpenPosition(int dir, double lot, double slDist, string comment)
  {
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double sl = 0.0, tp = 0.0;
   bool ok;
   if(dir > 0)
     {
      sl = RoundPriceDown(ask - slDist);
      if(InpTakeProfitR > 0.0)
         tp = RoundPriceUp(ask + slDist * InpTakeProfitR);
      ok = g_trade.Buy(lot, _Symbol, 0.0, sl, tp, comment);
     }
   else
     {
      sl = RoundPriceUp(bid + slDist);
      if(InpTakeProfitR > 0.0)
         tp = RoundPriceDown(bid - slDist * InpTakeProfitR);
      ok = g_trade.Sell(lot, _Symbol, 0.0, sl, tp, comment);
     }
   if(!ok || (g_trade.ResultRetcode() != TRADE_RETCODE_DONE && g_trade.ResultRetcode() != TRADE_RETCODE_PLACED))
     {
      PrintFormat("Ошибка открытия: %d %s", g_trade.ResultRetcode(), g_trade.ResultRetcodeDescription());
      return 0;
     }
   // тикет позиции = тикет ордера на неттинг/хеджинг-счетах MT5 (хеджинг у Exness)
   ulong order = g_trade.ResultOrder();
   if(PositionSelectByTicket(order))
      return order;
   // запасной путь: последняя позиция с нашим magic
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t != 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == (long)InpMagic)
         return t;
     }
   return 0;
  }

//+------------------------------------------------------------------+
//| Ведение позиций: перенос стопа на +$100 и добор при +$500         |
//+------------------------------------------------------------------+
void ManagePositions(int tradesToday, bool entriesAllowed)
  {
   int total = PositionsTotal();
   ulong tickets[];
   ArrayResize(tickets, 0);
   for(int i = total - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol)
         continue;
      if(!IsOurMagic(PositionGetInteger(POSITION_MAGIC)))
         continue;
      int k = ArraySize(tickets);
      ArrayResize(tickets, k + 1);
      tickets[k] = t;
     }

   for(int i = 0; i < ArraySize(tickets); i++)
     {
      ulong t = tickets[i];
      if(!PositionSelectByTicket(t))
         continue;
      long   type  = PositionGetInteger(POSITION_TYPE);
      double open  = PositionGetDouble(POSITION_PRICE_OPEN);
      double vol   = PositionGetDouble(POSITION_VOLUME);
      double swap  = PositionGetDouble(POSITION_SWAP);
      double curSl = PositionGetDouble(POSITION_SL);
      double curTp = PositionGetDouble(POSITION_TP);
      double net   = PositionNetUSD();
      if(net < InpAddTriggerUSD)
         continue;

      //--- 1) фиксация прибыли: стоп на +$100 (или ступенчато выше)
      double lockUsd = InpLockProfitUSD;
      if(InpStepLock)
         lockUsd = InpLockProfitUSD + InpAddTriggerUSD * MathFloor((net - InpAddTriggerUSD) / InpAddTriggerUSD + 1e-9);
      double lockSl = PriceForNet(type, open, vol, swap, lockUsd);
      bool better = (curSl == 0.0) || (type == POSITION_TYPE_BUY ? lockSl > curSl : lockSl < curSl);
      if(better && StopIsValid(type, lockSl))
        {
         if(g_trade.PositionModify(t, lockSl, curTp))
            PrintFormat("#%I64u: прибыль %.2f$, стоп перенесён на +%.0f$ (%.3f)", t, net, lockUsd, lockSl);
        }

      //--- 2) добор: один раз на позицию
      if(GvGet("a", t) > 0.5)
         continue;
      GvSet("a", t, 1.0);    // отметка ставится сразу, чтобы не открыть добор дважды

      ulong chain = (ulong)GvGet("c", t, (double)t);
      int adds = (int)GvGet("n", chain, 0.0);
      bool addCounts = InpCountAddsAsTrades;
      if(!entriesAllowed || adds >= InpMaxAddsPerChain || (addCounts && tradesToday >= InpMaxTradesPerDay) || !SpreadOk())
        {
         Print("Добор пропущен: лимиты дня/цепочки или спред");
         continue;
        }

      int dir = (type == POSITION_TYPE_BUY) ? 1 : -1;
      double lot = (InpLotMode == LOT_FIXED) ? NormalizeLot(InpFixedLot) : NormalizeLot(vol);
      lot = MathMax(MathMin(lot, InpMaxLot), InpMinLot);
      double slDist = EntrySlDistance();
      if(slDist <= 0.0)
         continue;

      if(InpAddSLMode == ADD_SL_BASKET)
        {
         // Общий стоп S: сумма чистых результатов всех позиций цепочки при S = +Lock.
         // Покупка: S = (L + sum(comm) - sum(swap) + V*sum(open_i*vol_i) + V*P*lot) / (V*(sum(vol)+lot))
         double vpp = ValuePerPriceUnit();
         double sOV = 0.0, sV = 0.0, sC = 0.0, sSw = 0.0;
         for(int j = 0; j < ArraySize(tickets); j++)
           {
            if(!PositionSelectByTicket(tickets[j]))
               continue;
            if((ulong)GvGet("c", tickets[j], (double)tickets[j]) != chain)
               continue;
            double v = PositionGetDouble(POSITION_VOLUME);
            sOV += PositionGetDouble(POSITION_PRICE_OPEN) * v;
            sV  += v;
            sC  += InpCommissionRoundTurn * v;
            sSw += PositionGetDouble(POSITION_SWAP);
           }
         double p = (dir > 0) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
         sOV += p * lot;
         sV  += lot;
         sC  += InpCommissionRoundTurn * lot;
         double S;
         if(dir > 0)
            S = RoundPriceUp((InpLockProfitUSD + sC - sSw + vpp * sOV) / (vpp * sV));
         else
            S = RoundPriceDown((vpp * sOV - InpLockProfitUSD - sC + sSw) / (vpp * sV));
         double dist = (dir > 0) ? p - S : S - p;
         if(dist < InpMinSlPrice)
           {
            PrintFormat("Добор пропущен: общий стоп слишком близко (%.2f)", dist);
            continue;
           }
         slDist = dist;
         ulong nt = OpenPosition(dir, lot, slDist, StringFormat("GDP add c%I64u", chain));
         if(nt == 0)
            continue;
         GvSet("c", nt, (double)chain);
         GvSet("n", chain, adds + 1);
         // выровнять стопы всей цепочки на S (только если стоп улучшается)
         for(int j = 0; j < ArraySize(tickets); j++)
           {
            if(!PositionSelectByTicket(tickets[j]))
               continue;
            if((ulong)GvGet("c", tickets[j], (double)tickets[j]) != chain)
               continue;
            double cs = PositionGetDouble(POSITION_SL);
            bool imp = (cs == 0.0) || (dir > 0 ? S > cs : S < cs);
            if(imp && StopIsValid(PositionGetInteger(POSITION_TYPE), S))
               g_trade.PositionModify(tickets[j], S, PositionGetDouble(POSITION_TP));
           }
        }
      else
        {
         ulong nt = OpenPosition(dir, lot, slDist, StringFormat("GDP add c%I64u", chain));
         if(nt == 0)
            continue;
         GvSet("c", nt, (double)chain);
         GvSet("n", chain, adds + 1);
        }
      tradesToday++;
      PrintFormat("Добор в цепочке %I64u: %s %.2f лота", chain, dir > 0 ? "BUY" : "SELL", lot);
     }
  }

//+------------------------------------------------------------------+
//| Сигналы входа (на закрытии бара M5)                               |
//+------------------------------------------------------------------+
int SignalORB()
  {
   bool en[3];
   int  openMin[3];
   en[0] = InpOrbAsia;    openMin[0] = InpOrbAsiaOpenUTC;
   en[1] = InpOrbLondon;  openMin[1] = InpOrbLondonOpenUTC;
   en[2] = InpOrbNewYork; openMin[2] = InpOrbNewYorkOpenUTC;
   datetime barCloseUtc = ServerToUtc(iTime(_Symbol, PERIOD_M5, 0));   // момент закрытия бара [1]
   double close5 = iClose(_Symbol, PERIOD_M5, 1);
   datetime day = UtcDayStart();
   for(int s = 0; s < 3; s++)
     {
      if(!en[s] || g_sessDone[s])
         continue;
      datetime rs = day + openMin[s] * 60;
      datetime re = rs + InpOrbMinutes * 60;
      if(barCloseUtc < re)
         continue;
      if(barCloseUtc > re + InpOrbValidMinutes * 60)
        {
         g_sessDone[s] = true;     // окно пробоя истекло
         continue;
        }
      double hi[], lo[];
      int nh = CopyHigh(_Symbol, PERIOD_M1, UtcToServer(rs), UtcToServer(re) - 1, hi);
      int nl = CopyLow(_Symbol, PERIOD_M1, UtcToServer(rs), UtcToServer(re) - 1, lo);
      if(nh < InpOrbMinutes / 2 || nl < InpOrbMinutes / 2)
         continue;                 // мало баров (праздник/перерыв)
      double rh = hi[ArrayMaximum(hi)];
      double rl = lo[ArrayMinimum(lo)];
      if(close5 > rh)
         return 1 + 10 * s;        // направление + номер сессии
      if(close5 < rl)
         return -1 - 10 * s;
     }
   return 0;
  }

int SignalEMA()
  {
   double f[], m[], s[], h[];
   if(CopyBuffer(g_hEmaF, 0, 1, 1, f) != 1 || CopyBuffer(g_hEmaM, 0, 1, 1, m) != 1 ||
      CopyBuffer(g_hEmaS, 0, 1, 1, s) != 1 || CopyBuffer(g_hEmaH1, 0, 1, 1, h) != 1)
      return 0;
   double o = iOpen(_Symbol, PERIOD_M5, 1), c = iClose(_Symbol, PERIOD_M5, 1);
   double hi = iHigh(_Symbol, PERIOD_M5, 1), lo = iLow(_Symbol, PERIOD_M5, 1);
   double h1c = iClose(_Symbol, PERIOD_H1, 1);
   if(f[0] > m[0] && m[0] > s[0] && h1c > h[0] && lo <= m[0] && c > m[0] && c > o)
      return 1;
   if(f[0] < m[0] && m[0] < s[0] && h1c < h[0] && hi >= m[0] && c < m[0] && c < o)
      return -1;
   return 0;
  }

//+------------------------------------------------------------------+
void NewDayReset()
  {
   g_dayStart = UtcDayStart();
   g_dayStopped = false;
   g_dayStopReason = "";
   for(int s = 0; s < 3; s++)
      g_sessDone[s] = false;
   int oc, ch;
   FloatingNet(oc, ch);
   if(oc == 0)
      GlobalVariablesDeleteAll(g_gvPrefix);   // служебные отметки прошлых дней
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   if(StringFind(_Symbol, "XAU") < 0)
      Print("Внимание: бот рассчитан на XAUUSD, текущий символ ", _Symbol);
   if(InpMinLot > InpMaxLot || InpFixedLot < InpMinLot || InpFixedLot > InpMaxLot)
     {
      Print("Ошибка параметров лота: нужно Мин <= Фикс <= Макс");
      return INIT_PARAMETERS_INCORRECT;
     }
   g_gvPrefix = "GDP" + (string)InpMagic + "_";
   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(50);
   g_trade.SetTypeFillingBySymbol(_Symbol);

   g_hAtr   = iATR(_Symbol, InpAtrTF, InpAtrPeriod);
   g_hEmaF  = iMA(_Symbol, PERIOD_M5, InpEmaFast, 0, MODE_EMA, PRICE_CLOSE);
   g_hEmaM  = iMA(_Symbol, PERIOD_M5, InpEmaMid, 0, MODE_EMA, PRICE_CLOSE);
   g_hEmaS  = iMA(_Symbol, PERIOD_M5, InpEmaSlow, 0, MODE_EMA, PRICE_CLOSE);
   g_hEmaH1 = iMA(_Symbol, PERIOD_H1, InpH1TrendEma, 0, MODE_EMA, PRICE_CLOSE);
   if(g_hAtr == INVALID_HANDLE || g_hEmaF == INVALID_HANDLE || g_hEmaM == INVALID_HANDLE ||
      g_hEmaS == INVALID_HANDLE || g_hEmaH1 == INVALID_HANDLE)
      return INIT_FAILED;

   NewDayReset();
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   IndicatorRelease(g_hAtr);
   IndicatorRelease(g_hEmaF);
   IndicatorRelease(g_hEmaM);
   IndicatorRelease(g_hEmaS);
   IndicatorRelease(g_hEmaH1);
   Comment("");
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   if(UtcDayStart() != g_dayStart)
      NewDayReset();

   double realized;
   int trades;
   DayStats(realized, trades);
   int openCount, chains;
   double floating = FloatingNet(openCount, chains);
   double dayNet = realized + floating;   // закрытые + открытые, чистыми
   int mod = UtcMinuteOfDay();
   int closeMin = InpCloseHourUTC * 60 + InpCloseMinuteUTC;

   //--- конец дня
   if(mod >= closeMin)
     {
      if(openCount > 0)
         CloseAll("конец торгового дня");
      g_dayStopped = true;
      g_dayStopReason = "конец дня";
     }

   //--- цель и лимит убытка дня
   if(!g_dayStopped && InpCloseAllAtTarget && dayNet >= InpDailyTargetUSD)
     {
      CloseAll(StringFormat("цель дня %.2f$", dayNet));
      g_dayStopped = true;
      g_dayStopReason = "цель дня достигнута";
     }
   if(!g_dayStopped && InpDailyMaxLossUSD > 0.0 && dayNet <= -InpDailyMaxLossUSD)
     {
      CloseAll(StringFormat("лимит убытка дня %.2f$", dayNet));
      g_dayStopped = true;
      g_dayStopReason = "лимит убытка дня";
     }

   bool entriesAllowed = !g_dayStopped && (mod < closeMin - InpNoNewEntryMinutes);

   //--- ведение открытых позиций
   ManagePositions(trades, entriesAllowed);

   //--- новые входы — только на закрытии бара M5
   datetime b = iTime(_Symbol, PERIOD_M5, 0);
   bool newBar = (b != g_lastM5Bar);
   if(newBar)
      g_lastM5Bar = b;

   if(newBar && entriesAllowed && InpEntryMode != ENTRY_MANUAL && trades < InpMaxTradesPerDay
      && chains < InpMaxOpenChains && SpreadOk())
     {
      int sig = 0, sess = -1;
      if(InpEntryMode == ENTRY_ORB || InpEntryMode == ENTRY_ORB_AND_EMA)
        {
         int r = SignalORB();
         if(r != 0)
           {
            sig = (r > 0) ? 1 : -1;
            sess = (MathAbs(r) - 1) / 10;
           }
        }
      if(sig == 0 && (InpEntryMode == ENTRY_EMA_PULLBACK || InpEntryMode == ENTRY_ORB_AND_EMA))
         sig = SignalEMA();
      if(sig != 0)
        {
         double slDist = EntrySlDistance();
         double lot = (slDist > 0.0) ? LotForEntry(slDist) : -1.0;
         if(lot > 0.0)
           {
            ulong t = OpenPosition(sig, lot, slDist, sess >= 0 ? StringFormat("GDP orb%d", sess) : "GDP ema");
            if(t != 0)
              {
               GvSet("c", t, (double)t);
               if(sess >= 0)
                  g_sessDone[sess] = true;
              }
           }
        }
     }

   //--- панель
   Comment(StringFormat("GoldDayPyramid | день UTC %s\nСделок сегодня: %d из %d\nРезультат дня: %.2f$ (цель %.0f$, лимит -%.0f$)\nОткрыто позиций: %d\nСтатус: %s",
                        TimeToString(g_dayStart, TIME_DATE), trades, InpMaxTradesPerDay, dayNet,
                        InpDailyTargetUSD, InpDailyMaxLossUSD, openCount,
                        g_dayStopped ? g_dayStopReason : (entriesAllowed ? "торгует" : "без новых входов")));
  }
//+------------------------------------------------------------------+
