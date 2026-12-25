//+------------------------------------------------------------------+
//| QTS_Replay.mq5 - expert advisor, Strategy Tester only            |
//| Executes the walk-forward orders from qts_signals.csv (made by   |
//| `qts mt5-signals`). Decisions come from the Python engine; this  |
//| expert does entries, stops, time exits, sizing and loss limits.  |
//+------------------------------------------------------------------+
#property copyright "QTS"
#property version   "1.00"

#include <Trade\Trade.mqh>

input string InpFile          = "qts_signals.csv"; // Signals file (common folder)
input double InpRiskScale     = 1.0;    // Multiplier for the engine's risk per trade
input double InpFixedLot      = 0.0;    // Fixed lot (0 = size by risk)
input bool   InpUseMinLot     = false;  // Trade the minimum lot when the sized lot is smaller
input double InpMaxDailyLoss  = 2.0;    // Daily loss limit, % (0 = off)
input double InpMaxDrawdown   = 10.0;   // Stop new entries at this drawdown, % (0 = off)
input int    InpMaxDelaySec   = 600;    // Skip a signal when the first tick is later than this
input long   InpMagic         = 770077; // Magic number

struct Signal
  {
   datetime entry_time;
   datetime exit_by;
   int      side;
   double   sl_dist;
   double   tp_dist;
   double   risk_frac;
  };

CTrade   g_trade;
Signal   g_signals[];
int      g_count = 0;
int      g_next = 0;
double   g_peak = 0.0;
double   g_day_start = 0.0;
long     g_day = -1;
bool     g_killed = false;
int      g_opened = 0;
int      g_late = 0;
int      g_small = 0;
int      g_failed = 0;
int      g_blocked = 0;

//+------------------------------------------------------------------+
bool LoadSignals()
  {
   int h = FileOpen(InpFile, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(h == INVALID_HANDLE)
     {
      Print("QTS: cannot open ", InpFile, " in the common folder, error ", GetLastError());
      return(false);
     }
   FileReadString(h); // header
   while(!FileIsEnding(h))
     {
      string line = FileReadString(h);
      string part[];
      if(StringSplit(line, ',', part) < 6)
         continue;
      ArrayResize(g_signals, g_count + 1, 256);
      g_signals[g_count].entry_time = (datetime)StringToInteger(part[0]);
      g_signals[g_count].exit_by    = (datetime)StringToInteger(part[1]);
      g_signals[g_count].side       = (int)StringToInteger(part[2]);
      g_signals[g_count].sl_dist    = StringToDouble(part[3]);
      g_signals[g_count].tp_dist    = StringToDouble(part[4]);
      g_signals[g_count].risk_frac  = StringToDouble(part[5]);
      g_count++;
     }
   FileClose(h);
   return(true);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   if(!MQLInfoInteger(MQL_TESTER))
     {
      Alert("QTS_Replay replays past decisions: it runs in the Strategy Tester only.");
      return(INIT_FAILED);
     }
   if(!LoadSignals())
      return(INIT_FAILED);
   if(g_count == 0)
     {
      Print("QTS: the signals file is empty: the engine found no trade that passed its filters.");
      return(INIT_FAILED);
     }
   while(g_next < g_count && g_signals[g_next].entry_time < TimeCurrent())
      g_next++;
   g_peak = AccountInfoDouble(ACCOUNT_EQUITY);
   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(100);
   g_trade.SetTypeFillingBySymbol(_Symbol);
   Print("QTS: ", g_count, " signals, ", TimeToString(g_signals[0].entry_time), " - ",
         TimeToString(g_signals[g_count - 1].entry_time), "; ", g_next, " before the test start");
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   Print("QTS: opened ", g_opened, ", late ", g_late, ", lot too small ", g_small,
         ", blocked by limits ", g_blocked, ", rejected ", g_failed, ", drawdown stop ", (g_killed ? "YES" : "no"));
  }

//+------------------------------------------------------------------+
void CloseExpired(const datetime now)
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol || PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;
      int k = (int)StringToInteger(PositionGetString(POSITION_COMMENT)); // signal index
      if(k >= 0 && k < g_count && now >= g_signals[k].exit_by)
         g_trade.PositionClose(ticket);
     }
  }

//+------------------------------------------------------------------+
void UpdateLimits(const datetime now)
  {
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   long day = (long)now / 86400;
   if(day != g_day)
     {
      g_day = day;
      g_day_start = equity;
     }
   if(equity > g_peak)
      g_peak = equity;
   if(!g_killed && InpMaxDrawdown > 0.0 && equity <= g_peak * (1.0 - InpMaxDrawdown / 100.0))
     {
      g_killed = true;
      Print("QTS: drawdown limit reached, no new entries");
     }
  }

//+------------------------------------------------------------------+
bool EntryAllowed()
  {
   if(g_killed)
      return(false);
   if(InpMaxDailyLoss > 0.0 &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= g_day_start * (1.0 - InpMaxDailyLoss / 100.0))
      return(false);
   // a netting account holds one position per symbol: a second order would change the first
   if(AccountInfoInteger(ACCOUNT_MARGIN_MODE) != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING && PositionSelect(_Symbol))
      return(false);
   return(true);
  }

//+------------------------------------------------------------------+
double LotFor(const Signal &s, const ENUM_ORDER_TYPE type, const double price, const double stop)
  {
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double min_lot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double max_lot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lot = InpFixedLot;
   if(lot <= 0.0)
     {
      double loss = 0.0; // account currency, one lot, at the stop
      if(!OrderCalcProfit(type, _Symbol, 1.0, price, stop, loss) || loss >= 0.0)
         return(0.0);
      lot = AccountInfoDouble(ACCOUNT_EQUITY) * s.risk_frac * InpRiskScale / (-loss);
     }
   lot = MathFloor(lot / step + 0.000000001) * step;
   if(lot < min_lot)
      lot = InpUseMinLot ? min_lot : 0.0;
   return(NormalizeDouble(MathMin(lot, max_lot), 8));
  }

//+------------------------------------------------------------------+
void OpenSignal(const int k)
  {
   int side = g_signals[k].side;
   ENUM_ORDER_TYPE type = (side > 0) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   double price = SymbolInfoDouble(_Symbol, (side > 0) ? SYMBOL_ASK : SYMBOL_BID);
   double sl = NormalizeDouble(price - side * g_signals[k].sl_dist, _Digits);
   double tp = NormalizeDouble(price + side * g_signals[k].tp_dist, _Digits);
   double lot = LotFor(g_signals[k], type, price, sl);
   if(lot <= 0.0)
     {
      g_small++;
      return;
     }
   if(g_trade.PositionOpen(_Symbol, type, lot, price, sl, tp, IntegerToString(k)))
      g_opened++;
   else
     {
      g_failed++;
      Print("QTS: order rejected: ", g_trade.ResultRetcodeDescription());
     }
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   datetime now = TimeCurrent();
   CloseExpired(now);
   UpdateLimits(now);
   while(g_next < g_count && now >= g_signals[g_next].entry_time)
     {
      int k = g_next;
      g_next++;
      if(now > g_signals[k].entry_time + InpMaxDelaySec)
         g_late++;
      else
         if(!EntryAllowed())
            g_blocked++;
         else
            OpenSignal(k);
     }
  }
//+------------------------------------------------------------------+
