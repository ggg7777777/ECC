//+------------------------------------------------------------------+
//| QTS_ExportBars.mq5 - script                                      |
//| Run on the XAUUSD chart. Writes the broker's H1 bars to          |
//| <common data folder>\Files\qts_bars.csv                          |
//+------------------------------------------------------------------+
#property copyright "QTS"
#property version   "1.00"
#property script_show_inputs

input datetime InpFrom = D'2019.01.01 00:00'; // First bar to export
input string   InpFile = "qts_bars.csv";      // File name (common folder)

void OnStart()
  {
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int n = -1;
   int before = -2;
   // the first call makes the terminal download history: wait until the count stops growing
   for(int i = 0; i < 60 && !IsStopped(); i++)
     {
      n = CopyRates(_Symbol, PERIOD_H1, InpFrom, TimeCurrent(), rates);
      if(n > 0 && n == before)
         break;
      before = n;
      Sleep(1000);
     }
   if(n < 2)
     {
      Alert("QTS: no H1 history for ", _Symbol, ", error ", GetLastError());
      return;
     }
   int h = FileOpen(InpFile, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(h == INVALID_HANDLE)
     {
      Alert("QTS: cannot write ", InpFile, ", error ", GetLastError());
      return;
     }
   FileWriteString(h, "time,open,high,low,close,tick_volume,spread\r\n");
   int last = n - 1; // the newest bar is still forming: leave it out
   for(int i = 0; i < last; i++)
     {
      string row = IntegerToString((long)rates[i].time) + "," +
                   DoubleToString(rates[i].open, _Digits) + "," +
                   DoubleToString(rates[i].high, _Digits) + "," +
                   DoubleToString(rates[i].low, _Digits) + "," +
                   DoubleToString(rates[i].close, _Digits) + "," +
                   IntegerToString(rates[i].tick_volume) + "," +
                   DoubleToString(rates[i].spread * _Point, _Digits) + "\r\n";
      FileWriteString(h, row);
     }
   FileClose(h);
   Alert("QTS: saved ", last, " H1 bars of ", _Symbol, " from ", TimeToString(rates[0].time),
         " to ", TimeToString(rates[last - 1].time), ". Now run 2_make_signals.bat");
  }
//+------------------------------------------------------------------+
