//+------------------------------------------------------------------+
//|  A2CT_Assistant.mq5                                               |
//|  Панель и уровни ассистента «A2C + AI-команда».                   |
//|  Читает файл Common\Files\A2CT_state.txt, который каждые 20 с     |
//|  пишет Python-ассистент (assistant/run.py). Сделок НЕ открывает.  |
//+------------------------------------------------------------------+
#property copyright   "Trading-System (Best5)"
#property version     "1.00"
#property description "Ассистент A2C + AI-команда: сигнал, стоп, лот, цели, риски. Только подсказки."
#property indicator_chart_window
#property indicator_buffers 0
#property indicator_plots   0

input string InpFile     = "A2CT_state.txt"; // файл в папке Common\Files
input int    InpFontSize = 9;                 // размер шрифта панели
input int    InpX        = 10;                // отступ панели слева, px
input int    InpY        = 24;                // отступ панели сверху, px
input int    InpWrap     = 110;               // перенос строк панели, символов
input bool   InpAlert    = true;              // окно и звук при новом сигнале
input bool   InpLevels   = true;              // рисовать уровни на графике

string   PFX = "A2CT_";
string   g_last_signal = "";
int      g_lines_drawn = 0;

//+------------------------------------------------------------------+
int OnInit()
  {
   EventSetTimer(2);
   ReadAndDraw();
   return(INIT_SUCCEEDED);
  }
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
   ObjectsDeleteAll(0, PFX);
   ChartRedraw();
  }
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total, const int prev_calculated, const int begin, const double &price[])
  {
   return(rates_total);
  }
//+------------------------------------------------------------------+
void OnTimer()
  {
   ReadAndDraw();
  }
//+------------------------------------------------------------------+
//| Чтение key=value                                                  |
//+------------------------------------------------------------------+
bool ReadState(string &keys[], string &vals[])
  {
   int h = FileOpen(InpFile, FILE_READ | FILE_TXT | FILE_COMMON | FILE_SHARE_READ | FILE_SHARE_WRITE);
   if(h == INVALID_HANDLE)
      return(false);
   ArrayResize(keys, 0);
   ArrayResize(vals, 0);
   while(!FileIsEnding(h))
     {
      string s = FileReadString(h);
      StringTrimRight(s);
      if(StringLen(s) == 0)
         continue;
      if(StringGetCharacter(s, 0) == 0xFEFF)
         s = StringSubstr(s, 1);
      int p = StringFind(s, "=");
      if(p <= 0)
         continue;
      int n = ArraySize(keys);
      ArrayResize(keys, n + 1);
      ArrayResize(vals, n + 1);
      keys[n] = StringSubstr(s, 0, p);
      vals[n] = StringSubstr(s, p + 1);
     }
   FileClose(h);
   return(ArraySize(keys) > 0);
  }
//+------------------------------------------------------------------+
string Get(const string &keys[], const string &vals[], const string k, const string def = "")
  {
   for(int i = 0; i < ArraySize(keys); i++)
      if(keys[i] == k)
         return(vals[i]);
   return(def);
  }
//+------------------------------------------------------------------+
color ColorOf(const string c)
  {
   if(c == "G") return(clrLimeGreen);
   if(c == "R") return(clrTomato);
   if(c == "Y") return(clrGold);
   if(c == "B") return(clrDeepSkyBlue);
   return(clrWhiteSmoke);
  }
//+------------------------------------------------------------------+
//| Горизонтальный уровень + подпись                                  |
//+------------------------------------------------------------------+
void Level(const string name, const double price, const color clr, const ENUM_LINE_STYLE style, const string text)
  {
   string n = PFX + "L_" + name, t = n + "_txt";
   if(!InpLevels || price <= 0.0)
     {
      ObjectDelete(0, n);
      ObjectDelete(0, t);
      return;
     }
   if(ObjectFind(0, n) < 0)
      ObjectCreate(0, n, OBJ_HLINE, 0, 0, price);
   ObjectSetDouble(0, n, OBJPROP_PRICE, price);
   ObjectSetInteger(0, n, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, n, OBJPROP_STYLE, style);
   ObjectSetInteger(0, n, OBJPROP_WIDTH, 1);
   ObjectSetInteger(0, n, OBJPROP_BACK, true);
   ObjectSetInteger(0, n, OBJPROP_SELECTABLE, false);
   ObjectSetString(0, n, OBJPROP_TOOLTIP, text);
   datetime tm = iTime(_Symbol, PERIOD_CURRENT, 0);
   if(ObjectFind(0, t) < 0)
      ObjectCreate(0, t, OBJ_TEXT, 0, tm, price);
   ObjectSetInteger(0, t, OBJPROP_TIME, tm);
   ObjectSetDouble(0, t, OBJPROP_PRICE, price);
   ObjectSetString(0, t, OBJPROP_TEXT, text + " " + DoubleToString(price, _Digits));
   ObjectSetInteger(0, t, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, t, OBJPROP_FONTSIZE, InpFontSize);
   ObjectSetInteger(0, t, OBJPROP_ANCHOR, ANCHOR_LEFT_LOWER);
   ObjectSetInteger(0, t, OBJPROP_SELECTABLE, false);
  }
//+------------------------------------------------------------------+
//| Одна строка панели                                                |
//+------------------------------------------------------------------+
void Label(const int i, const string text, const color clr)
  {
   string n = PFX + "P_" + IntegerToString(i);
   if(ObjectFind(0, n) < 0)
      ObjectCreate(0, n, OBJ_LABEL, 0, 0, 0);
   ObjectSetInteger(0, n, OBJPROP_CORNER, CORNER_LEFT_UPPER);
   ObjectSetInteger(0, n, OBJPROP_XDISTANCE, InpX + 8);
   ObjectSetInteger(0, n, OBJPROP_YDISTANCE, InpY + 6 + i * (InpFontSize + 7));
   ObjectSetString(0, n, OBJPROP_FONT, "Consolas");
   ObjectSetInteger(0, n, OBJPROP_FONTSIZE, InpFontSize);
   ObjectSetInteger(0, n, OBJPROP_COLOR, clr);
   ObjectSetString(0, n, OBJPROP_TEXT, text);
   ObjectSetInteger(0, n, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, n, OBJPROP_BACK, false);
  }
//+------------------------------------------------------------------+
void Background(const int rows)
  {
   string n = PFX + "BG";
   if(ObjectFind(0, n) < 0)
      ObjectCreate(0, n, OBJ_RECTANGLE_LABEL, 0, 0, 0);
   ObjectSetInteger(0, n, OBJPROP_CORNER, CORNER_LEFT_UPPER);
   ObjectSetInteger(0, n, OBJPROP_XDISTANCE, InpX);
   ObjectSetInteger(0, n, OBJPROP_YDISTANCE, InpY);
   ObjectSetInteger(0, n, OBJPROP_XSIZE, (int)(InpWrap * InpFontSize * 0.78) + 20);
   ObjectSetInteger(0, n, OBJPROP_YSIZE, rows * (InpFontSize + 7) + 14);
   ObjectSetInteger(0, n, OBJPROP_BGCOLOR, C'24,26,32');
   ObjectSetInteger(0, n, OBJPROP_BORDER_TYPE, BORDER_FLAT);
   ObjectSetInteger(0, n, OBJPROP_COLOR, C'70,74,86');
   ObjectSetInteger(0, n, OBJPROP_BACK, false);
   ObjectSetInteger(0, n, OBJPROP_SELECTABLE, false);
  }
//+------------------------------------------------------------------+
//| Перенос длинной строки                                            |
//+------------------------------------------------------------------+
int Wrap(const string s, string &out[])
  {
   ArrayResize(out, 0);
   string rest = s;
   bool first = true;
   while(StringLen(rest) > 0)
     {
      int lim = first ? InpWrap : InpWrap - 4;
      string piece;
      if(StringLen(rest) <= lim)
        {
         piece = rest;
         rest = "";
        }
      else
        {
         int cut = lim;
         for(int k = lim; k > lim / 2; k--)
            if(StringGetCharacter(rest, k) == ' ')
              {
               cut = k;
               break;
              }
         piece = StringSubstr(rest, 0, cut);
         rest = StringSubstr(rest, cut + 1);
        }
      int n = ArraySize(out);
      ArrayResize(out, n + 1);
      out[n] = (first ? "" : "    ") + piece;
      first = false;
     }
   return(ArraySize(out));
  }
//+------------------------------------------------------------------+
void ReadAndDraw()
  {
   string keys[], vals[];
   if(!ReadState(keys, vals))
     {
      ObjectsDeleteAll(0, PFX + "P_");
      Background(2);
      Label(0, "A2CT: нет файла " + InpFile + " — запустите assistant\\start.bat", clrTomato);
      Label(1, "(файл ищется в папке Common\\Files терминала)", clrWhiteSmoke);
      ChartRedraw();
      return;
     }
   int row = 0;
   // устаревшие данные?
   datetime upd = StringToTime(Get(keys, vals, "updated", "1970.01.01 00:00"));
   int age_min = (int)((TimeGMT() - upd) / 60);
   int nl = (int)StringToInteger(Get(keys, vals, "lines", "0"));
   string wrapped[];
   // считаем строки заранее для фона
   int total = 0;
   for(int i = 1; i <= nl; i++)
     {
      string v = Get(keys, vals, "line" + IntegerToString(i));
      total += Wrap(StringSubstr(v, 2), wrapped);
     }
   if(age_min > 3)
      total++;
   Background(total);
   if(age_min > 3)
      Label(row++, "ВНИМАНИЕ: ассистент не обновлялся " + IntegerToString(age_min) + " мин — проверьте окно Python и MT5", clrTomato);
   for(int i = 1; i <= nl; i++)
     {
      string v = Get(keys, vals, "line" + IntegerToString(i));
      if(StringLen(v) < 2)
         continue;
      color c = ColorOf(StringSubstr(v, 0, 1));
      int m = Wrap(StringSubstr(v, 2), wrapped);
      for(int j = 0; j < m; j++)
         Label(row++, wrapped[j], c);
     }
   for(int i = row; i < g_lines_drawn; i++)
      ObjectDelete(0, PFX + "P_" + IntegerToString(i));
   g_lines_drawn = row;

   // уровни сигнала
   int side = (int)StringToInteger(Get(keys, vals, "side", "0"));
   if(side != 0)
     {
      Level("entry", StringToDouble(Get(keys, vals, "entry", "0")), clrDeepSkyBlue, STYLE_SOLID, side > 0 ? "A2CT ВХОД (покупка)" : "A2CT ВХОД (продажа)");
      Level("sl", StringToDouble(Get(keys, vals, "sl", "0")), clrTomato, STYLE_SOLID, "A2CT СТОП");
      Level("r1", StringToDouble(Get(keys, vals, "r1", "0")), clrLimeGreen, STYLE_DOT, "+1R: стоп в безубыток");
      Level("r2", StringToDouble(Get(keys, vals, "r2", "0")), clrLimeGreen, STYLE_DOT, "+2R");
      Level("r3", StringToDouble(Get(keys, vals, "r3", "0")), clrLimeGreen, STYLE_DOT, "+3R");
     }
   else
     {
      Level("entry", 0, clrNONE, STYLE_SOLID, "");
      Level("sl", 0, clrNONE, STYLE_SOLID, "");
      Level("r1", 0, clrNONE, STYLE_SOLID, "");
      Level("r2", 0, clrNONE, STYLE_SOLID, "");
      Level("r3", 0, clrNONE, STYLE_SOLID, "");
     }
   // позиция модели
   Level("model_entry", StringToDouble(Get(keys, vals, "model_entry", "0")), clrSilver, STYLE_DASH, "Модель: вход");
   Level("model_stop", StringToDouble(Get(keys, vals, "model_stop", "0")), clrOrange, STYLE_DASH, "Модель: стоп сейчас");

   // оповещение о новом сигнале
   string sid = Get(keys, vals, "signal_id", "");
   if(InpAlert && side != 0 && sid != "" && sid != g_last_signal)
     {
      if(g_last_signal != "" || TimeGMT() - upd < 600)
         Alert("A2CT: ", side > 0 ? "ПОКУПКА" : "ПРОДАЖА", " XAUUSD, стоп ", Get(keys, vals, "sl"), ", лот ", Get(keys, vals, "lots"));
     }
   if(sid != "")
      g_last_signal = sid;
   ChartRedraw();
  }
//+------------------------------------------------------------------+
