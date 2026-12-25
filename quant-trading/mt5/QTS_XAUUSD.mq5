//+------------------------------------------------------------------+
//| QTS_XAUUSD.mq5 - self-contained expert, Strategy Tester only     |
//|                                                                  |
//| Native port of the Python engine (qts/): liquidity, price action,|
//| order-flow proxy, regime (HMM) and session features -> two       |
//| Bayesian softmax models of the triple-barrier outcome ->         |
//| expected value after costs -> risk gates and sizing.             |
//| The model retrains itself during the test, on closed bars only.  |
//| Always works on H1 bars, whatever the chart period is.           |
//| Order flow is a proxy from tick volume: MT5 has no gold tape.    |
//+------------------------------------------------------------------+
#property copyright "QTS"
#property version   "2.00"

#include <Trade\Trade.mqh>

input group "Strategy"
input int    InpHorizon       = 24;     // Holding limit, H1 bars
input double InpTpAtr         = 2.0;    // Take profit, ATR
input double InpSlAtr         = 1.0;    // Stop loss, ATR
input double InpMinConfidence = 0.65;   // Minimum P(EV > 0)
input double InpMinEv         = 0.05;   // Minimum expected value after costs, R
input group "Learning"
input int    InpTrainWindow   = 4000;   // Training window, bars
input int    InpMinTrain      = 600;    // Minimum training samples
input int    InpRetrainEvery  = 250;    // Retrain every N bars
input double InpL2            = 1.0;    // Regularisation
input int    InpHistoryBars   = 6000;   // Bars before the test start to learn from
input group "Risk"
input double InpRiskPct       = 0.5;    // Risk per trade, % of equity
input double InpMinLotMaxRisk = 3.0;    // Use the minimum lot while its risk is below this, % (0 = never)
input double InpMaxDailyLoss  = 2.0;    // Daily loss limit, % (0 = off)
input double InpMaxDrawdown   = 0.0;    // Stop trading at this drawdown, % (0 = off, 10 recommended)
input int    InpMaxPositions  = 3;      // Maximum open positions
input double InpMaxSpread     = 1.5;    // Maximum spread, USD
input group "Costs used in the expected value"
input double InpCommission    = 7.0;    // Commission, USD per lot round trip
input double InpSwapLong      = -45.0;  // Swap long, USD per lot per night
input double InpSwapShort     = -10.0;  // Swap short, USD per lot per night
input long   InpMagic         = 770078; // Magic number

#define NF        107     // raw features
#define WARMUP    200
#define HMM_N     1500
#define BIG       50.0
#define CORR_DROP 0.9
#define DRAWS     2000
#define SWING_K   3
#define SWING_KM  10
#define LIQ_LOOK  300
#define VP_WIN    200
#define VP_BINS   48

struct Swing
  {
   double price;
   int    idx;
   bool   major;
  };
struct Zone
  {
   double lo;
   double hi;
  };
struct Pending
  {
   int    t0;
   double lvl;
  };
struct SideModel
  {
   double w[];        // weights, block 0 = TP logit, block 1 = SL logit (TIMEOUT is the reference)
   double chol[];     // Cholesky factor of the posterior precision
   double scale;      // 1 / temperature
   double b0;
   double b1;
   double r[3];       // mean realised R for TP, SL, TIMEOUT
   double hold;       // mean bars held
  };
struct SideEval
  {
   double p_tp;
   double p_sl;
   double p_to;
   double ev;
   double conf;
   double m2;
  };
struct Track
  {
   ulong  ticket;
   int    side;
   int    deadline;
   double risk;       // account currency
  };

CTrade g_trade;

// --- bars (mid prices) and per-bar series
int    g_n = 0;
long   g_server[];
long   g_utc[];
double g_o[];
double g_h[];
double g_l[];
double g_c[];
double g_v[];
double g_sp[];
double g_atr[];
double g_tr[];
double g_lc[];        // log close
double g_lr[];        // log return
double g_lv[];        // log volume
double g_dr[];        // delta / volume
double g_cvd[];
double g_vr[];        // TR(10) / TR(100)
double g_vel[];
double g_ac[];        // ATR / close
double g_lrng[];      // log range
double g_shock[];
double g_x[];         // raw features, NF per bar
int    g_col = 0;

// --- liquidity and price-action state
Swing  g_highs[];
Swing  g_lows[];
double g_grab = 0.0;
double g_sh1 = 0.0;
double g_sh0 = 0.0;
double g_sl1 = 0.0;
double g_sl0 = 0.0;
int    g_nsh = 0;
int    g_nsl = 0;
bool   g_hbroken = true;
bool   g_lbroken = true;
int    g_bias = 0;
int    g_lastbreak = -10000;
Zone   g_bullfvg[];
Zone   g_bearfvg[];
Zone   g_bullob[];
Zone   g_bearob[];
Pending g_pup[];
Pending g_pdn[];

// --- hidden Markov model (2 states, 2 features)
bool   g_hmm_ready = false;
double g_mu[4];
double g_var[4];
double g_la[4];       // log transition matrix
double g_lpi[2];
double g_filt[2];

// --- labels, one block per side (0 = long, 1 = short)
int    g_out[];
double g_lab_r[];
int    g_held[];

// --- model
bool   g_ready = false;
int    g_trained = -1;
int    g_d = 0;       // kept features + intercept
int    g_keep[];
double g_mean[];
double g_std[];
SideModel g_model[2];
double g_eps[];

// --- account state and statistics
Track  g_track[];
int    g_tz = 0;
double g_peak = 0.0;
double g_daystart = 0.0;
long   g_day = -1;
int    g_daytrades = 0;
int    g_losses = 0;
int    g_lastloss = -1000000;
int    g_pause = -1;
bool   g_killed = false;
datetime g_lastbar = 0;
int    g_first = -1;
int    g_cnt_fit = 0;
int    g_cnt_dec = 0;
int    g_cnt_ev = 0;
int    g_cnt_conf = 0;
int    g_cnt_gate = 0;
int    g_cnt_small = 0;
int    g_cnt_rej = 0;
int    g_cnt_open = 0;

//+------------------------------------------------------------------+
//| Calendar                                                         |
//+------------------------------------------------------------------+
long DaysFromCivil(int y, const int m, const int d)
  {
   if(m <= 2)
      y--;
   int era = y / 400;
   int yoe = y - era * 400;
   int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
   int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
   return((long)era * 146097 + doe - 719468);
  }

int WeekDay(const long sec) // 0 = Sunday
  {
   return((int)((sec / 86400 + 4) % 7));
  }

int YearOf(const long sec)
  {
   MqlDateTime s;
   TimeToStruct((datetime)sec, s);
   return(s.year);
  }

long NthSunday(const int y, const int m, const int nth) // midnight of the nth Sunday
  {
   long d = DaysFromCivil(y, m, 1);
   int wd = (int)((d + 4) % 7);
   return((d + (7 - wd) % 7 + 7 * (nth - 1)) * 86400);
  }

long LastSunday31(const int y, const int m) // last Sunday of a 31-day month
  {
   long d = DaysFromCivil(y, m, 31);
   return((d - (d + 4) % 7) * 86400);
  }

bool UsDst(const long utc)
  {
   int y = YearOf(utc);
   return(utc >= NthSunday(y, 3, 2) + 7 * 3600 && utc < NthSunday(y, 11, 1) + 6 * 3600);
  }

bool EuDst(const long utc)
  {
   int y = YearOf(utc);
   return(utc >= LastSunday31(y, 3) + 3600 && utc < LastSunday31(y, 10) + 3600);
  }

long ToNy(const long utc)
  {
   return(utc - (UsDst(utc) ? 4 : 5) * 3600);
  }

// server clock: 0 = New York + 7h, 1 = Eastern European, 2..5 = UTC+0..UTC+3
long ServerToUtc(const long server, const int tz)
  {
   long utc = server - 7200;
   if(tz == 0)
      return(UsDst(utc) ? utc - 3600 : utc);
   if(tz == 1)
      return(EuDst(utc) ? utc - 3600 : utc);
   return(server - (tz - 2) * 3600);
  }

bool MarketOpen(const long utc)
  {
   long ny = ToNy(utc);
   int wd = WeekDay(ny);
   int sec = (int)(ny % 86400);
   if(wd == 6)
      return(false);
   if(wd == 0)
      return(sec >= 18 * 3600);
   if(wd == 5 && sec >= 17 * 3600)
      return(false);
   return(!(sec >= 17 * 3600 && sec < 18 * 3600));
  }

int SessionOf(const long utc)
  {
   if(!MarketOpen(utc))
      return(5);
   int lon = (int)((utc + (EuDst(utc) ? 3600 : 0)) % 86400);
   int ny = (int)(ToNy(utc) % 86400);
   bool in_lon = lon >= 8 * 3600 && lon < 59400;
   bool in_ny = ny >= 8 * 3600 && ny < 17 * 3600;
   if(in_lon && in_ny)
      return(2);
   if(in_lon)
      return(1);
   if(in_ny)
      return(3);
   if(ny >= 18 * 3600 || ny < 3 * 3600)
      return(0);
   return(4);
  }

double MinutesToFix(const long utc)
  {
   int now = (int)((utc + (EuDst(utc) ? 3600 : 0)) % 86400) / 60;
   if(now <= 630)
      return(630 - now);
   if(now <= 900)
      return(900 - now);
   return(1440 - now + 630);
  }

//+------------------------------------------------------------------+
//| Rolling statistics over x[t-n+1 .. t]                            |
//+------------------------------------------------------------------+
double Mean(const double &x[], const int t, const int n)
  {
   double s = 0.0;
   for(int i = t - n + 1; i <= t; i++)
      s += x[i];
   return(s / n);
  }

double Std(const double &x[], const int t, const int n)
  {
   double m = Mean(x, t, n);
   double s = 0.0;
   for(int i = t - n + 1; i <= t; i++)
      s += (x[i] - m) * (x[i] - m);
   return(MathSqrt(s / (n - 1)));
  }

double Highest(const double &x[], const int t, const int n)
  {
   double m = x[t];
   for(int i = t - n + 1; i < t; i++)
      if(x[i] > m)
         m = x[i];
   return(m);
  }

double Lowest(const double &x[], const int t, const int n)
  {
   double m = x[t];
   for(int i = t - n + 1; i < t; i++)
      if(x[i] < m)
         m = x[i];
   return(m);
  }

double ZScore(const double &x[], const int t, const int n)
  {
   if(t < n - 1)
      return(0.0);
   double s = Std(x, t, n);
   return(s > 0.0 ? (x[t] - Mean(x, t, n)) / s : 0.0);
  }

double SlopeT(const double &x[], const int t, const int n) // t-statistic of the OLS slope
  {
   if(t < n - 1)
      return(0.0);
   double m = Mean(x, t, n);
   double mid = (n - 1) / 2.0;
   double sxx = 0.0;
   double sxy = 0.0;
   for(int i = 0; i < n; i++)
     {
      sxx += (i - mid) * (i - mid);
      sxy += (i - mid) * (x[t - n + 1 + i] - m);
     }
   double beta = sxy / sxx;
   double rss = 0.0;
   for(int i = 0; i < n; i++)
     {
      double e = x[t - n + 1 + i] - m - beta * (i - mid);
      rss += e * e;
     }
   if(rss <= 0.0)
      return(0.0);
   return(beta / MathSqrt(rss / (n - 2) / sxx));
  }

double Median(double &tmp[], const int n) // sorts tmp
  {
   ArraySort(tmp);
   return(n % 2 == 1 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]));
  }

double Erfc(const double z) // z >= 0, relative error 1.2e-7
  {
   double t = 1.0 / (1.0 + 0.5 * z);
   return(t * MathExp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
          t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
          t * (-0.82215223 + t * 0.17087277))))))))));
  }

double Clip(const double v, const double lo, const double hi)
  {
   return(MathMax(lo, MathMin(hi, v)));
  }

double LogAdd(const double a, const double b)
  {
   double m = MathMax(a, b);
   return(m + MathLog(1.0 + MathExp(MathMin(a, b) - m)));
  }

void Put(const double value) // append one feature of the current bar
  {
   g_x[(g_n - 1) * NF + g_col] = MathIsValidNumber(value) ? value : 0.0;
   g_col++;
  }

bool PivotAt(const double &x[], const int i, const int k, const bool high)
  {
   if(i < k)
      return(false);
   for(int j = 1; j <= k; j++)
     {
      if(high && (x[i] <= x[i - j] || x[i] < x[i + j]))
         return(false);
      if(!high && (x[i] >= x[i - j] || x[i] > x[i + j]))
         return(false);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Liquidity                                                        |
//+------------------------------------------------------------------+
void AddSwing(Swing &book[], const double price, const int idx, const bool major)
  {
   int n = ArraySize(book);
   ArrayResize(book, n + 1, 64);
   book[n].price = price;
   book[n].idx = idx;
   book[n].major = major;
  }

// out: taken, grab, stop hunt, depth, taken external. Removes the taken swings.
void Sweep(Swing &book[], const int t, const double sign, const double at, double &out[])
  {
   ArrayInitialize(out, 0.0);
   int n = ArraySize(book);
   double extreme = sign > 0 ? g_h[t] : g_l[t];
   double depth = 0.0;
   for(int i = 0; i < n; i++)
     {
      if((extreme - book[i].price) * sign <= 0.0)
         continue;
      out[0] = 1.0;
      depth = MathMax(depth, (extreme - book[i].price) * sign);
      if(book[i].major)
         out[4] = 1.0;
      if((g_c[t] - book[i].price) * sign < 0.0)
        {
         out[1] = 1.0;
         int near = 0;
         for(int j = 0; j < n; j++)
            if(MathAbs(book[j].price - book[i].price) <= 0.15 * at)
               near++;
         if(near >= 2)
            out[2] = 1.0;
        }
     }
   if(out[0] == 0.0)
      return;
   out[3] = depth / at;
   if(out[1] > 0.0)
      g_grab -= sign;
   int k = 0;
   for(int i = 0; i < n; i++)
      if((extreme - book[i].price) * sign <= 0.0)
        {
         book[k] = book[i];
         k++;
        }
   ArrayResize(book, k, 64);
  }

void Expire(Swing &book[], const int t)
  {
   int n = ArraySize(book);
   int k = 0;
   for(int i = 0; i < n; i++)
      if(t - book[i].idx <= LIQ_LOOK)
        {
         book[k] = book[i];
         k++;
        }
   ArrayResize(book, k, 64);
  }

// out: dist, pool size, external, p_hit, density, inducement, ext dist, pools within 3 ATR
void Pools(const Swing &book[], const int t, const double sign, const double at, const double sigma, double &out[])
  {
   ArrayInitialize(out, 0.0);
   out[0] = BIG;
   out[6] = BIG;
   double c = g_c[t];
   Swing s[];
   int n = 0;
   for(int i = 0; i < ArraySize(book); i++)
     {
      if((book[i].price - c) * sign <= 0.0)
         continue;
      ArrayResize(s, n + 1, 64);
      int j = n; // insertion sort by price
      while(j > 0 && s[j - 1].price > book[i].price)
        {
         s[j] = s[j - 1];
         j--;
        }
      s[j] = book[i];
      n++;
     }
   if(n == 0)
      return;
   double level[];
   int size[];
   bool major[];
   int m = 0;
   for(int i = 0; i < n; i++)
     {
      if(i == 0 || s[i].price - s[i - 1].price > 0.15 * at)
        {
         m++;
         ArrayResize(level, m, 64);
         ArrayResize(size, m, 64);
         ArrayResize(major, m, 64);
         level[m - 1] = s[i].price;
         size[m - 1] = 0;
         major[m - 1] = false;
        }
      if(sign > 0)
         level[m - 1] = s[i].price;
      size[m - 1]++;
      if(s[i].major)
         major[m - 1] = true;
     }
   int best = 0;
   int ext = -1;
   for(int i = 0; i < m; i++)
     {
      double d = MathAbs(level[i] - c);
      if(d < MathAbs(level[best] - c))
         best = i;
      if(major[i] && (ext < 0 || d < MathAbs(level[ext] - c)))
         ext = i;
      if(d <= 3.0 * at)
         out[7] += 1.0;
     }
   out[0] = MathAbs(level[best] - c) / at;
   out[1] = size[best];
   out[2] = major[best] ? 1.0 : 0.0;
   if(sigma > 0.0)
      out[3] = Clip(Erfc(MathAbs(MathLog(level[best] / c)) / (sigma * MathSqrt(InpHorizon)) / MathSqrt(2.0)), 0.0, 1.0);
   for(int i = 0; i < n; i++)
     {
      double z = (s[i].price - level[best]) / (0.5 * at);
      out[4] += MathPow(0.5, (t - s[i].idx) / 100.0) * MathExp(-0.5 * z * z);
     }
   if(ext >= 0)
     {
      double de = MathAbs(level[ext] - c);
      out[6] = de / at;
      for(int i = 0; i < m; i++)
         if(!major[i] && MathAbs(level[i] - c) < de)
            out[5] += 1.0;
     }
  }

// out: distance to the point of control, value position, nearest void above, below (0 = none)
void VolumeProfile(const int t, const double at, double &out[])
  {
   ArrayInitialize(out, 0.0);
   out[1] = 0.5;
   int first = MathMax(0, t - VP_WIN + 1);
   double top = g_h[first];
   double bot = g_l[first];
   for(int i = first; i <= t; i++)
     {
      top = MathMax(top, g_h[i]);
      bot = MathMin(bot, g_l[i]);
     }
   if(top <= bot)
      return;
   double dens[VP_BINS];
   double cen[VP_BINS];
   double cum[VP_BINS];
   ArrayInitialize(dens, 0.0);
   double step = (top - bot) / VP_BINS;
   for(int i = first; i <= t; i++)
     {
      double unit = g_v[i] / MathMax(g_h[i] - g_l[i], 1e-12);
      int b0 = (int)Clip(MathFloor((g_l[i] - bot) / step) - 1, 0, VP_BINS - 1);
      int b1 = (int)Clip(MathFloor((g_h[i] - bot) / step) + 1, 0, VP_BINS - 1);
      for(int b = b0; b <= b1; b++)
        {
         double ov = MathMin(g_h[i], bot + step * (b + 1)) - MathMax(g_l[i], bot + step * b);
         if(ov > 0.0)
            dens[b] += ov * unit;
        }
     }
   int poc = 0;
   double total = 0.0;
   for(int b = 0; b < VP_BINS; b++)
     {
      cen[b] = bot + step * (b + 0.5);
      total += dens[b];
      cum[b] = total;
      if(dens[b] > dens[poc])
         poc = b;
     }
   double c = g_c[t];
   out[0] = (c - cen[poc]) / at;
   if(total > 0.0)
     {
      if(c <= cen[0])
         out[1] = cum[0] / total;
      else
         if(c >= cen[VP_BINS - 1])
            out[1] = 1.0;
         else
           {
            int k = (int)Clip(MathFloor((c - cen[0]) / step), 0, VP_BINS - 2);
            out[1] = (cum[k] + (cum[k + 1] - cum[k]) * (c - cen[k]) / step) / total;
           }
     }
   double tmp[];
   ArrayResize(tmp, VP_BINS);
   for(int b = 0; b < VP_BINS; b++)
      tmp[b] = dens[b];
   double thr = 0.2 * Median(tmp, VP_BINS);
   for(int b = 0; b < VP_BINS; b++)
     {
      if(dens[b] >= thr)
         continue;
      if(cen[b] > c && out[2] == 0.0)
         out[2] = cen[b];
      if(cen[b] < c)
         out[3] = cen[b];
     }
  }

void LiquidityFeatures(const int t, const double at)
  {
   if(PivotAt(g_h, t - SWING_K, SWING_K, true))
      AddSwing(g_highs, g_h[t - SWING_K], t - SWING_K, false);
   if(PivotAt(g_h, t - SWING_KM, SWING_KM, true))
      AddSwing(g_highs, g_h[t - SWING_KM], t - SWING_KM, true);
   if(PivotAt(g_l, t - SWING_K, SWING_K, false))
      AddSwing(g_lows, g_l[t - SWING_K], t - SWING_K, false);
   if(PivotAt(g_l, t - SWING_KM, SWING_KM, false))
      AddSwing(g_lows, g_l[t - SWING_KM], t - SWING_KM, true);
   double up[5];
   double dn[5];
   double pa[8];
   double pb[8];
   double vp[4];
   g_grab *= MathExp(-0.2);
   Sweep(g_highs, t, 1.0, at, up);
   Sweep(g_lows, t, -1.0, at, dn);
   Expire(g_highs, t);
   Expire(g_lows, t);
   double sigma = t >= 49 ? Std(g_lr, t, 50) : g_ac[t];
   Pools(g_highs, t, 1.0, at, sigma, pa);
   Pools(g_lows, t, -1.0, at, sigma, pb);
   VolumeProfile(t, at, vp);
   for(int i = 0; i < 6; i++)
     {
      Put(pa[i]);
      Put(pb[i]);
     }
   Put(pa[6]);
   Put(pb[6]);
   for(int i = 0; i < 5; i++)
     {
      Put(up[i]);
      Put(dn[i]);
     }
   Put(g_grab);
   Put(vp[2] > 0.0 && vp[2] < g_c[t] + pa[0] * at ? 1.0 : 0.0);
   Put(vp[3] > 0.0 && vp[3] > g_c[t] - pb[0] * at ? 1.0 : 0.0);
   Put(vp[0]);
   Put(vp[1]);
   Put(pa[7]);
   Put(pb[7]);
  }

//+------------------------------------------------------------------+
//| Price action                                                     |
//+------------------------------------------------------------------+
void AddZone(Zone &z[], const double lo, const double hi)
  {
   int n = ArraySize(z);
   ArrayResize(z, n + 1, 64);
   z[n].lo = lo;
   z[n].hi = hi;
  }

// mode 0: keep while x > lo; 1: x < hi; 2: x >= lo; 3: x <= hi
void KeepZones(Zone &z[], const double x, const int mode)
  {
   int n = ArraySize(z);
   int k = 0;
   for(int i = 0; i < n; i++)
     {
      bool keep = mode == 0 ? x > z[i].lo : (mode == 1 ? x < z[i].hi : (mode == 2 ? x >= z[i].lo : x <= z[i].hi));
      if(!keep)
         continue;
      z[k] = z[i];
      k++;
     }
   ArrayResize(z, k, 64);
  }

double ZoneDistance(const Zone &z[], const double c, const double at, const bool below, bool &inside)
  {
   inside = false;
   double best = BIG;
   bool found = false;
   for(int i = 0; i < ArraySize(z); i++)
     {
      if(z[i].lo <= c && c <= z[i].hi)
         inside = true;
      double d = below ? c - z[i].hi : z[i].lo - c;
      if(d >= 0.0 && (!found || d / at < best))
        {
         best = d / at;
         found = true;
        }
     }
   return(inside ? 0.0 : best);
  }

bool FalseBreak(Pending &q[], const int t, const double sign)
  {
   int n = ArraySize(q);
   int k = 0;
   bool hit = false;
   for(int i = 0; i < n; i++)
     {
      if(t > q[i].t0 && (g_c[t] - q[i].lvl) * sign < 0.0)
         hit = true;
      else
         if(t - q[i].t0 < 3)
           {
            q[k] = q[i];
            k++;
           }
     }
   ArrayResize(q, k, 16);
   return(hit);
  }

void AddPending(Pending &q[], const int t, const double lvl)
  {
   int n = ArraySize(q);
   ArrayResize(q, n + 1, 16);
   q[n].t0 = t;
   q[n].lvl = lvl;
  }

double HalfLife(const int t) // AR(1) half-life of the log price over 50 bars, capped at 500
  {
   if(t < 50)
      return(500.0);
   double ma = Mean(g_lc, t - 1, 50);
   double mb = Mean(g_lc, t, 50);
   double sab = 0.0;
   double saa = 0.0;
   for(int i = t - 50; i < t; i++)
     {
      sab += (g_lc[i] - ma) * (g_lc[i + 1] - mb);
      saa += (g_lc[i] - ma) * (g_lc[i] - ma);
     }
   if(saa <= 0.0)
      return(500.0);
   double phi = sab / saa;
   if(phi <= 0.0 || phi >= 1.0)
      return(500.0);
   return(MathMin(500.0, -MathLog(2.0) / MathLog(phi)));
  }

void PriceActionFeatures(const int t, const double at)
  {
   double o = g_o[t];
   double h = g_h[t];
   double l = g_l[t];
   double c = g_c[t];
   double rng = MathMax(h - l, 1e-12);
   double body = MathAbs(c - o) / at;
   bool disp_up = body >= 1.2 && c > o && (c - l) / rng >= 0.75;
   bool disp_dn = body >= 1.2 && c < o && (c - l) / rng <= 0.25;
   if(PivotAt(g_h, t - SWING_K, SWING_K, true))
     {
      g_sh1 = g_sh0;
      g_sh0 = g_h[t - SWING_K];
      g_nsh++;
      g_hbroken = false;
     }
   if(PivotAt(g_l, t - SWING_K, SWING_K, false))
     {
      g_sl1 = g_sl0;
      g_sl0 = g_l[t - SWING_K];
      g_nsl++;
      g_lbroken = false;
     }
   double structure = 0.0;
   if(g_nsh >= 2 && g_nsl >= 2)
     {
      if(g_sh0 > g_sh1 && g_sl0 > g_sl1)
         structure = 1.0;
      if(g_sh0 < g_sh1 && g_sl0 < g_sl1)
         structure = -1.0;
     }
   double bos_up = 0.0;
   double bos_dn = 0.0;
   double choch_up = 0.0;
   double choch_dn = 0.0;
   if(!g_hbroken && c > g_sh0)
     {
      g_hbroken = true;
      if(g_bias == -1)
         choch_up = 1.0;
      else
         bos_up = 1.0;
      g_bias = 1;
      g_lastbreak = t;
      for(int j = t - 1; j > MathMax(-1, t - 11); j--)
         if(g_c[j] < g_o[j])
           {
            AddZone(g_bullob, g_l[j], g_h[j]);
            break;
           }
     }
   if(!g_lbroken && c < g_sl0)
     {
      g_lbroken = true;
      if(g_bias == 1)
         choch_dn = 1.0;
      else
         bos_dn = 1.0;
      g_bias = -1;
      g_lastbreak = t;
      for(int j = t - 1; j > MathMax(-1, t - 11); j--)
         if(g_c[j] > g_o[j])
           {
            AddZone(g_bearob, g_l[j], g_h[j]);
            break;
           }
     }
   double fvg_up = 0.0;
   double fvg_dn = 0.0;
   double fvg_size = 0.0;
   if(t >= 2)
     {
      double gap = (l - g_h[t - 2]) / at;
      if(gap >= 0.1)
        {
         AddZone(g_bullfvg, g_h[t - 2], l);
         fvg_up = 1.0;
         fvg_size = gap;
        }
      gap = (g_l[t - 2] - h) / at;
      if(gap >= 0.1)
        {
         AddZone(g_bearfvg, h, g_l[t - 2]);
         fvg_dn = 1.0;
         fvg_size = -gap;
        }
     }
   KeepZones(g_bullfvg, l, 0);
   KeepZones(g_bearfvg, h, 1);
   KeepZones(g_bullob, c, 2);
   KeepZones(g_bearob, c, 3);
   bool in_bf = false;
   bool in_sf = false;
   bool in_bo = false;
   bool in_so = false;
   double d_bf = ZoneDistance(g_bullfvg, c, at, true, in_bf);
   double d_sf = ZoneDistance(g_bearfvg, c, at, false, in_sf);
   double d_bo = ZoneDistance(g_bullob, c, at, true, in_bo);
   double d_so = ZoneDistance(g_bearob, c, at, false, in_so);
   double brk_up = 0.0;
   double brk_dn = 0.0;
   if(t >= 20)
     {
      double hi = Highest(g_h, t - 1, 20);
      double lo = Lowest(g_l, t - 1, 20);
      if(c > hi)
        {
         brk_up = 1.0;
         AddPending(g_pup, t, hi);
        }
      if(c < lo)
        {
         brk_dn = 1.0;
         AddPending(g_pdn, t, lo);
        }
     }
   bool fb_up = FalseBreak(g_pup, t, 1.0);
   bool fb_dn = FalseBreak(g_pdn, t, -1.0);
   Put(structure);
   Put(g_bias);
   Put(bos_up);
   Put(bos_dn);
   Put(choch_up);
   Put(choch_dn);
   Put(choch_up > 0.0 && disp_up ? 1.0 : 0.0);
   Put(choch_dn > 0.0 && disp_dn ? 1.0 : 0.0);
   Put(MathMin(t - g_lastbreak, 500));
   Put(disp_up ? 1.0 : 0.0);
   Put(disp_dn ? 1.0 : 0.0);
   Put(body);
   Put((h - l) / at);
   Put(fvg_up);
   Put(fvg_dn);
   Put(fvg_size);
   Put(in_bf ? 1.0 : 0.0);
   Put(in_sf ? 1.0 : 0.0);
   Put(d_bf);
   Put(d_sf);
   Put(in_bo ? 1.0 : 0.0);
   Put(in_so ? 1.0 : 0.0);
   Put(d_bo);
   Put(d_so);
   Put(((MathMin(o, c) - l) - (h - MathMax(o, c))) / rng);
   Put(brk_up);
   Put(brk_dn);
   Put(fb_up ? 1.0 : 0.0);
   Put(fb_dn ? 1.0 : 0.0);
   Put(g_nsh > 0 ? (g_sh0 - c) / at : BIG);
   Put(g_nsl > 0 ? (c - g_sl0) / at : BIG);
   g_vel[t] = t >= 5 ? (c - g_c[t - 5]) / (5.0 * at) : 0.0;
   Put(g_vel[t]);
   Put(t >= 5 ? g_vel[t] - g_vel[t - 5] : 0.0);
   Put(g_vr[t]);
   double rel = 0.0;
   if(t >= 49)
     {
      double tmp[];
      ArrayResize(tmp, 50);
      for(int i = 0; i < 50; i++)
         tmp[i] = g_v[t - i];
      double med = Median(tmp, 50);
      if(med > 0.0)
         rel = MathLog(MathMax(g_v[t], 1e-12) / med);
     }
   Put(rel);
   Put(MathLog(1.0 + HalfLife(t)));
  }

//+------------------------------------------------------------------+
//| Order-flow proxy (close location x tick volume)                  |
//+------------------------------------------------------------------+
void OrderFlowFeatures(const int t, const double at)
  {
   double dz = ZScore(g_dr, t, 20);
   double cvd_t = SlopeT(g_cvd, t, 20);
   double px_t = SlopeT(g_lc, t, 20);
   double body = MathAbs(g_c[t] - g_o[t]) / at;
   double vz = ZScore(g_lv, t, 50);
   Put(g_dr[t]);
   Put(dz);
   Put(cvd_t);
   Put(px_t);
   Put(MathTanh(px_t / 3.0) - MathTanh(cvd_t / 3.0));
   Put(-dz * MathMax(0.0, 1.0 - body / 0.5));
   Put(dz * body);
   Put(vz);
   Put(body / MathExp(Clip(vz, -5.0, 5.0)));
   bool ok = t >= 19;
   Put(ok && g_c[t] >= Highest(g_c, t, 20) && g_cvd[t] < Highest(g_cvd, t, 20) ? 1.0 : 0.0);
   Put(ok && g_c[t] <= Lowest(g_c, t, 20) && g_cvd[t] > Lowest(g_cvd, t, 20) ? 1.0 : 0.0);
   Put(ZScore(g_sp, t, 50));
  }

//+------------------------------------------------------------------+
//| Regime: 2-state Gaussian HMM on [return, log range]              |
//+------------------------------------------------------------------+
double Emission(const int t, const int s)
  {
   double e0 = g_lr[t] - g_mu[s * 2];
   double e1 = g_lrng[t] - g_mu[s * 2 + 1];
   return(-0.5 * (MathLog(2.0 * M_PI * g_var[s * 2]) + e0 * e0 / g_var[s * 2] +
                  MathLog(2.0 * M_PI * g_var[s * 2 + 1]) + e1 * e1 / g_var[s * 2 + 1]));
  }

double Obs(const int t, const int f)
  {
   return(f == 0 ? g_lr[t] : g_lrng[t]);
  }

void FitHmm() // Baum-Welch on bars 1 .. HMM_N-1
  {
   int T = HMM_N - 1;
   double key[];
   double srt[];
   ArrayResize(key, T);
   ArrayResize(srt, T);
   double m0 = 0.0;
   for(int i = 0; i < T; i++)
      m0 += g_lr[i + 1] / T;
   for(int i = 0; i < T; i++)
     {
      key[i] = MathAbs(g_lr[i + 1] - m0);
      srt[i] = key[i];
     }
   double edge = Median(srt, T);
   double flr[2];
   for(int f = 0; f < 2; f++)
     {
      double m = 0.0;
      double q = 0.0;
      for(int i = 0; i < T; i++)
         m += Obs(i + 1, f) / T;
      for(int i = 0; i < T; i++)
         q += (Obs(i + 1, f) - m) * (Obs(i + 1, f) - m) / T;
      flr[f] = 1e-6 * q + 1e-12;
      for(int s = 0; s < 2; s++)
        {
         double cnt = 0.0;
         double sm = 0.0;
         double sq = 0.0;
         for(int i = 0; i < T; i++)
            if((key[i] > edge ? 1 : 0) == s)
              {
               cnt += 1.0;
               sm += Obs(i + 1, f);
              }
         sm /= MathMax(cnt, 1.0);
         for(int i = 0; i < T; i++)
            if((key[i] > edge ? 1 : 0) == s)
               sq += (Obs(i + 1, f) - sm) * (Obs(i + 1, f) - sm);
         g_mu[s * 2 + f] = cnt > 1.0 ? sm : m;
         g_var[s * 2 + f] = (cnt > 1.0 ? sq / cnt : q) + flr[f];
        }
     }
   for(int i = 0; i < 4; i++)
      g_la[i] = MathLog(i == 0 || i == 3 ? 0.95 : 0.05);
   g_lpi[0] = MathLog(0.5);
   g_lpi[1] = MathLog(0.5);
   double e[];
   double la[];
   double lb[];
   ArrayResize(e, 2 * T);
   ArrayResize(la, 2 * T);
   ArrayResize(lb, 2 * T);
   double prev = -DBL_MAX;
   for(int it = 0; it < 50; it++)
     {
      for(int i = 0; i < T; i++)
         for(int s = 0; s < 2; s++)
            e[2 * i + s] = Emission(i + 1, s);
      for(int s = 0; s < 2; s++)
        {
         la[s] = g_lpi[s] + e[s];
         lb[2 * (T - 1) + s] = 0.0;
        }
      for(int i = 1; i < T; i++)
         for(int s = 0; s < 2; s++)
            la[2 * i + s] = LogAdd(la[2 * i - 2] + g_la[s], la[2 * i - 1] + g_la[2 + s]) + e[2 * i + s];
      for(int i = T - 2; i >= 0; i--)
         for(int s = 0; s < 2; s++)
            lb[2 * i + s] = LogAdd(g_la[2 * s] + e[2 * i + 2] + lb[2 * i + 2],
                                   g_la[2 * s + 1] + e[2 * i + 3] + lb[2 * i + 3]);
      double ll = LogAdd(la[2 * T - 2], la[2 * T - 1]);
      double xi[4];
      double w[2];
      double sm[4];
      double sq[4];
      ArrayInitialize(xi, 0.0);
      ArrayInitialize(w, 1e-12);
      ArrayInitialize(sm, 0.0);
      ArrayInitialize(sq, 0.0);
      for(int i = 0; i < T; i++)
         for(int s = 0; s < 2; s++)
           {
            double g = MathExp(la[2 * i + s] + lb[2 * i + s] - ll);
            w[s] += g;
            sm[2 * s] += g * g_lr[i + 1];
            sm[2 * s + 1] += g * g_lrng[i + 1];
            if(i < T - 1)
               for(int q = 0; q < 2; q++)
                  xi[2 * s + q] += MathExp(la[2 * i + s] + g_la[2 * s + q] + e[2 * i + 2 + q] + lb[2 * i + 2 + q] - ll);
           }
      double p0 = MathMax(MathExp(la[0] + lb[0] - ll), 1e-12);
      double p1 = MathMax(MathExp(la[1] + lb[1] - ll), 1e-12);
      for(int s = 0; s < 2; s++)
        {
         g_mu[2 * s] = sm[2 * s] / w[s];
         g_mu[2 * s + 1] = sm[2 * s + 1] / w[s];
        }
      for(int i = 0; i < T; i++)
         for(int s = 0; s < 2; s++)
           {
            double g = MathExp(la[2 * i + s] + lb[2 * i + s] - ll);
            sq[2 * s] += g * (g_lr[i + 1] - g_mu[2 * s]) * (g_lr[i + 1] - g_mu[2 * s]);
            sq[2 * s + 1] += g * (g_lrng[i + 1] - g_mu[2 * s + 1]) * (g_lrng[i + 1] - g_mu[2 * s + 1]);
           }
      g_lpi[0] = MathLog(p0 / (p0 + p1));
      g_lpi[1] = MathLog(p1 / (p0 + p1));
      for(int s = 0; s < 2; s++)
        {
         double x0 = MathMax(xi[2 * s], 1e-12);
         double x1 = MathMax(xi[2 * s + 1], 1e-12);
         g_la[2 * s] = MathLog(x0 / (x0 + x1));
         g_la[2 * s + 1] = MathLog(x1 / (x0 + x1));
         g_var[2 * s] = sq[2 * s] / w[s] + flr[0];
         g_var[2 * s + 1] = sq[2 * s + 1] / w[s] + flr[1];
        }
      if(it > 0 && MathAbs(ll - prev) < 1e-4 * MathMax(1.0, MathAbs(prev)))
         break;
      prev = ll;
     }
   if(g_var[0] > g_var[2]) // state 0 = calm
     {
      for(int f = 0; f < 2; f++)
        {
         double x = g_mu[f];
         g_mu[f] = g_mu[2 + f];
         g_mu[2 + f] = x;
         x = g_var[f];
         g_var[f] = g_var[2 + f];
         g_var[2 + f] = x;
        }
      double y = g_lpi[0];
      g_lpi[0] = g_lpi[1];
      g_lpi[1] = y;
      y = g_la[0];
      g_la[0] = g_la[3];
      g_la[3] = y;
      y = g_la[1];
      g_la[1] = g_la[2];
      g_la[2] = y;
     }
   g_hmm_ready = true;
  }

void FilterHmm(const int t) // forward filter only: causal
  {
   double a0;
   double a1;
   if(t == 1)
     {
      a0 = g_lpi[0];
      a1 = g_lpi[1];
     }
   else
     {
      a0 = LogAdd(g_filt[0] + g_la[0], g_filt[1] + g_la[2]);
      a1 = LogAdd(g_filt[0] + g_la[1], g_filt[1] + g_la[3]);
     }
   a0 += Emission(t, 0);
   a1 += Emission(t, 1);
   double z = LogAdd(a0, a1);
   g_filt[0] = a0 - z;
   g_filt[1] = a1 - z;
  }

void RegimeFeatures(const int t, const double at)
  {
   double er = 0.0;
   if(t >= 50)
     {
      double path = 0.0;
      for(int i = t - 49; i <= t; i++)
         path += MathAbs(g_c[i] - g_c[i - 1]);
      if(path > 0.0)
         er = MathAbs(g_c[t] - g_c[t - 50]) / path;
     }
   double slope = SlopeT(g_lc, t, 50);
   double slope_s = SlopeT(g_lc, t, 12);
   double vol_pct = 0.5;
   if(t >= 499)
     {
      int cnt = 0;
      for(int i = t - 499; i <= t; i++)
         if(g_ac[i] <= g_ac[t])
            cnt++;
      vol_pct = cnt / 500.0;
     }
   bool shock = false;
   if(t >= 49)
     {
      double sig = Std(g_lr, t, 50);
      if(sig > 0.0 && MathAbs(g_lr[t]) / sig >= 4.0)
         shock = true;
     }
   if((g_h[t] - g_l[t]) / at >= 3.0 && ZScore(g_lv, t, 50) >= 2.5)
      shock = true;
   g_shock[t] = shock ? 1.0 : 0.0;
   bool recent = shock || (t >= 1 && g_shock[t - 1] > 0.0) || (t >= 2 && g_shock[t - 2] > 0.0);
   double flow = SlopeT(g_cvd, t, 50);
   double min_ratio = t >= 19 ? Lowest(g_vr, t, 20) : 1.0;
   double turb = 0.5;
   if(t == HMM_N)
     {
      FitHmm();
      for(int i = 1; i < t; i++)
         FilterHmm(i);
     }
   if(t >= HMM_N)
     {
      FilterHmm(t);
      turb = MathExp(g_filt[1]);
     }
   bool up = slope > 2.5 && er > 0.3;
   bool dn = slope < -2.5 && er > 0.3;
   bool ranging = !up && !dn;
   int regime = 0;
   if(ranging && vol_pct < 0.5 && flow < -1.5)
      regime = 6;
   if(ranging && vol_pct < 0.5 && flow > 1.5)
      regime = 5;
   if(dn)
      regime = 2;
   if(up)
      regime = 1;
   if(MathAbs(slope) > 2.0 && MathAbs(slope_s) > 2.0 && slope * slope_s < 0.0)
      regime = 4;
   if(min_ratio < 0.7 && g_vr[t] > 1.2 && MathAbs(slope_s) > 2.0)
      regime = 3;
   if(recent)
      regime = 7;
   int vol = 1;
   if(vol_pct < 0.2)
      vol = 0;
   if(vol_pct > 0.8 || turb > 0.7)
      vol = 2;
   for(int i = 0; i < 8; i++)
      Put(regime == i ? 1.0 : 0.0);
   for(int i = 0; i < 3; i++)
      Put(vol == i ? 1.0 : 0.0);
   Put(er);
   Put(slope);
   Put(slope_s);
   Put(vol_pct);
   Put(g_vr[t]);
   Put(g_shock[t]);
   Put(flow);
   Put(turb);
  }

void SessionFeatures(const int t)
  {
   int s = SessionOf(g_utc[t]);
   for(int i = 0; i < 6; i++)
      Put(s == i ? 1.0 : 0.0);
   Put(MathMin(MinutesToFix(g_utc[t]), 600.0));
   Put((ToNy(g_utc[t]) % 86400) / 3600 == 16 ? 1.0 : 0.0);
   Put(t > 0 ? MathAbs(g_o[t] - g_c[t - 1]) / (g_atr[t - 1] > 0.0 ? g_atr[t - 1] : 1e-12) : 0.0);
  }

//+------------------------------------------------------------------+
//| Append one closed bar and compute its features                   |
//+------------------------------------------------------------------+
void Grow(double &x[], const double value)
  {
   ArrayResize(x, g_n, 20000);
   x[g_n - 1] = value;
  }

void AddBar(const long server, const double o, const double h, const double l, const double c, const double v,
            const double spread)
  {
   g_n++;
   int t = g_n - 1;
   double half = spread / 2.0;
   ArrayResize(g_server, g_n, 20000);
   ArrayResize(g_utc, g_n, 20000);
   g_server[t] = server;
   g_utc[t] = ServerToUtc(server, g_tz);
   Grow(g_o, o + half);
   Grow(g_h, h + half);
   Grow(g_l, l + half);
   Grow(g_c, c + half);
   Grow(g_v, v);
   Grow(g_sp, spread);
   double pc = t > 0 ? g_c[t - 1] : g_c[t];
   Grow(g_tr, MathMax(h - l, MathMax(MathAbs(g_h[t] - pc), MathAbs(g_l[t] - pc))));
   Grow(g_atr, t > 0 ? g_atr[t - 1] + (g_tr[t] - g_atr[t - 1]) / 14.0 : g_tr[t]);
   Grow(g_lc, MathLog(g_c[t]));
   Grow(g_lr, t > 0 ? g_lc[t] - g_lc[t - 1] : 0.0);
   Grow(g_lv, MathLog(MathMax(v, 1e-12)));
   Grow(g_ac, g_atr[t] / g_c[t]);
   Grow(g_lrng, MathLog(MathMax((h - l) / g_c[t], 1e-9)));
   double delta = v * (2.0 * c - h - l) / MathMax(h - l, 1e-12);
   Grow(g_dr, delta / MathMax(v, 1e-12));
   Grow(g_cvd, (t > 0 ? g_cvd[t - 1] : 0.0) + delta);
   Grow(g_vr, t >= 99 ? Mean(g_tr, t, 10) / Mean(g_tr, t, 100) : 1.0);
   if(!MathIsValidNumber(g_vr[t]))
      g_vr[t] = 1.0;
   Grow(g_vel, 0.0);
   Grow(g_shock, 0.0);
   ArrayResize(g_x, g_n * NF, 20000 * NF);
   ArrayResize(g_out, 2 * g_n, 40000);
   ArrayResize(g_lab_r, 2 * g_n, 40000);
   ArrayResize(g_held, 2 * g_n, 40000);
   g_out[2 * t] = -1;
   g_out[2 * t + 1] = -1;
   double at = g_atr[t] > 0.0 ? g_atr[t] : 1e-12;
   g_col = 0;
   LiquidityFeatures(t, at);
   PriceActionFeatures(t, at);
   OrderFlowFeatures(t, at);
   RegimeFeatures(t, at);
   SessionFeatures(t);
  }

//+------------------------------------------------------------------+
//| Triple-barrier labels: 0 = TP, 1 = SL, 2 = TIMEOUT, -1 = unknown |
//+------------------------------------------------------------------+
void Label(const int t, const int k, const int end) // uses bars before end only
  {
   int side = k == 0 ? 1 : -1;
   double risk = InpSlAtr * g_atr[t];
   if(risk <= 0.0 || t + 1 >= end)
      return;
   double entry = g_o[t + 1];
   double stop = entry - side * risk;
   double target = entry + side * InpTpAtr * g_atr[t];
   int res = -1;
   int j = t + 1;
   double px = 0.0;
   for(; j <= t + InpHorizon && j < end; j++)
     {
      if(j > t + 1 && (g_o[j] - stop) * side <= 0.0)
        {
         res = 1;
         px = g_o[j];
         break;
        }
      if(side > 0 ? g_l[j] <= stop : g_h[j] >= stop)
        {
         res = 1;
         px = stop;
         break;
        }
      if(side > 0 ? g_h[j] >= target : g_l[j] <= target)
        {
         res = 0;
         px = target;
         break;
        }
      if(j == t + InpHorizon)
        {
         res = 2;
         px = g_c[j];
         break;
        }
     }
   if(res < 0)
      return;
   g_out[2 * t + k] = res;
   g_lab_r[2 * t + k] = (px - entry) * side / risk;
   g_held[2 * t + k] = j - t;
  }

//+------------------------------------------------------------------+
//| Linear algebra on flat row-major matrices                        |
//+------------------------------------------------------------------+
bool Cholesky(double &a[], const int n) // lower factor in place
  {
   for(int j = 0; j < n; j++)
     {
      double s = a[j * n + j];
      for(int k = 0; k < j; k++)
         s -= a[j * n + k] * a[j * n + k];
      if(s <= 0.0)
         return(false);
      double d = MathSqrt(s);
      a[j * n + j] = d;
      for(int i = j + 1; i < n; i++)
        {
         double q = a[i * n + j];
         for(int k = 0; k < j; k++)
            q -= a[i * n + k] * a[j * n + k];
         a[i * n + j] = q / d;
        }
     }
   return(true);
  }

void CholSolve(const double &a[], const int n, double &x[]) // solves L L' x = b in place
  {
   for(int i = 0; i < n; i++)
     {
      double s = x[i];
      for(int k = 0; k < i; k++)
         s -= a[i * n + k] * x[k];
      x[i] = s / a[i * n + i];
     }
   for(int i = n - 1; i >= 0; i--)
     {
      double s = x[i];
      for(int k = i + 1; k < n; k++)
         s -= a[k * n + i] * x[k];
      x[i] = s / a[i * n + i];
     }
  }

void Softmax3(const double z0, const double z1, double &p[])
  {
   double m = MathMax(0.0, MathMax(z0, z1));
   p[0] = MathExp(z0 - m);
   p[1] = MathExp(z1 - m);
   p[2] = MathExp(-m);
   double s = p[0] + p[1] + p[2];
   p[0] /= s;
   p[1] /= s;
   p[2] /= s;
  }

double NegLogPost(const double &X[], const int &y[], const int n, const int d, const double &w[])
  {
   double p[3];
   double f = 0.0;
   for(int i = 0; i < n; i++)
     {
      double z0 = 0.0;
      double z1 = 0.0;
      int row = i * d;
      for(int j = 0; j < d; j++)
        {
         z0 += X[row + j] * w[j];
         z1 += X[row + j] * w[d + j];
        }
      Softmax3(z0, z1, p);
      f -= MathLog(MathMax(p[y[i]], 1e-300));
     }
   for(int j = 1; j < d; j++)
      f += 0.5 * InpL2 * (w[j] * w[j] + w[d + j] * w[d + j]);
   return(f);
  }

// Newton's method on the convex penalised likelihood; the final Hessian is the Laplace precision
bool FitSoftmax(const double &X[], const int &y[], const int n, const int d, SideModel &m)
  {
   int D = 2 * d;
   double grad[];
   double H[];
   double trial[];
   double p[3];
   ArrayResize(m.w, D);
   ArrayInitialize(m.w, 0.0);
   ArrayResize(grad, D);
   ArrayResize(H, D * D);
   ArrayResize(trial, D);
   double f = NegLogPost(X, y, n, d, m.w);
   bool last = false;
   for(int it = 0; it < 60; it++)
     {
      ArrayInitialize(grad, 0.0);
      ArrayInitialize(H, 0.0);
      for(int i = 0; i < n; i++)
        {
         int row = i * d;
         double z0 = 0.0;
         double z1 = 0.0;
         for(int j = 0; j < d; j++)
           {
            z0 += X[row + j] * m.w[j];
            z1 += X[row + j] * m.w[d + j];
           }
         Softmax3(z0, z1, p);
         double g0 = p[0] - (y[i] == 0 ? 1.0 : 0.0);
         double g1 = p[1] - (y[i] == 1 ? 1.0 : 0.0);
         double w00 = p[0] * (1.0 - p[0]);
         double w11 = p[1] * (1.0 - p[1]);
         double w01 = -p[0] * p[1];
         for(int j = 0; j < d; j++)
           {
            double xj = X[row + j];
            if(xj == 0.0)
               continue;
            grad[j] += xj * g0;
            grad[d + j] += xj * g1;
            double a = xj * w00;
            double b = xj * w01;
            double c = xj * w11;
            int r0 = j * D;
            int r1 = (d + j) * D;
            for(int k = 0; k <= j; k++)
              {
               H[r0 + k] += a * X[row + k];
               H[r1 + d + k] += c * X[row + k];
              }
            for(int k = 0; k < d; k++)
               H[r1 + k] += b * X[row + k];
           }
        }
      for(int j = 0; j < D; j++)
        {
         double lam = j % d == 0 ? 0.0 : InpL2;
         grad[j] += lam * m.w[j];
         H[j * D + j] += lam + 1e-6;
        }
      if(!Cholesky(H, D))
         return(false);
      if(last)
         break; // H now belongs to the converged weights
      CholSolve(H, D, grad);
      double step = 1.0;
      double f1 = f;
      double move = 0.0;
      while(step > 1e-6)
        {
         for(int j = 0; j < D; j++)
            trial[j] = m.w[j] - step * grad[j];
         f1 = NegLogPost(X, y, n, d, trial);
         if(f1 <= f + 1e-9)
            break;
         step *= 0.5;
        }
      if(step <= 1e-6)
         last = true;
      else
        {
         for(int j = 0; j < D; j++)
           {
            move = MathMax(move, MathAbs(trial[j] - m.w[j]));
            m.w[j] = trial[j];
           }
         last = move < 1e-7;
         f = f1;
        }
     }
   ArrayResize(m.chol, D * D);
   for(int j = 0; j < D * D; j++)
      m.chol[j] = H[j];
   return(true);
  }

// p = softmax(z * scale + b), fitted on held-out samples; convex, box-constrained
void Calibrate(const double &X[], const int &y[], const int from, const int n, const int d, SideModel &m)
  {
   double z[];
   double p[3];
   double q[3];
   ArrayResize(z, 2 * (n - from));
   for(int i = from; i < n; i++)
     {
      double z0 = 0.0;
      double z1 = 0.0;
      for(int j = 0; j < d; j++)
        {
         z0 += X[i * d + j] * m.w[j];
         z1 += X[i * d + j] * m.w[d + j];
        }
      z[2 * (i - from)] = z0;
      z[2 * (i - from) + 1] = z1;
     }
   q[0] = 1.0;
   q[1] = 0.0;
   q[2] = 0.0;
   for(int it = 0; it < 500; it++)
     {
      double move = 0.0;
      for(int v = 0; v < 3; v++) // coordinate-wise Newton step
        {
         double g = 0.0;
         double h = 1e-9;
         for(int i = from; i < n; i++)
           {
            double z0 = z[2 * (i - from)];
            double z1 = z[2 * (i - from) + 1];
            Softmax3(z0 * q[0] + q[1], z1 * q[0] + q[2], p);
            double u0 = v == 0 ? z0 : (v == 1 ? 1.0 : 0.0);
            double u1 = v == 0 ? z1 : (v == 2 ? 1.0 : 0.0);
            double mean = p[0] * u0 + p[1] * u1;
            g += mean - (y[i] == 0 ? u0 : (y[i] == 1 ? u1 : 0.0));
            h += p[0] * u0 * u0 + p[1] * u1 * u1 - mean * mean;
           }
         double next = v == 0 ? Clip(q[v] - g / h, 0.1, 2.0) : Clip(q[v] - g / h, -3.0, 3.0);
         move = MathMax(move, MathAbs(next - q[v]));
         q[v] = next;
        }
      if(move < 1e-7)
         break;
     }
   m.scale = q[0];
   m.b0 = q[1];
   m.b1 = q[2];
  }

//+------------------------------------------------------------------+
//| Training on decisions whose outcome is known before bar `end`    |
//+------------------------------------------------------------------+
bool FitModels(const int end)
  {
   int idx[];
   int n = 0;
   int first = MathMax(WARMUP, end - InpTrainWindow);
   for(int t = first; t < end; t++)
     {
      for(int k = 0; k < 2; k++)
         if(g_out[2 * t + k] < 0)
            Label(t, k, end);
      if(g_out[2 * t] < 0 || g_out[2 * t + 1] < 0)
         continue;
      ArrayResize(idx, n + 1, 8192);
      idx[n] = t;
      n++;
     }
   if(n < InpMinTrain)
      return(false);

   // drop constant columns, then columns correlated with an earlier kept one
   double mean[NF];
   double sd[NF];
   int keep[];
   int nk = 0;
   for(int j = 0; j < NF; j++)
     {
      double s = 0.0;
      for(int i = 0; i < n; i++)
         s += g_x[idx[i] * NF + j];
      mean[j] = s / n;
      s = 0.0;
      for(int i = 0; i < n; i++)
         s += (g_x[idx[i] * NF + j] - mean[j]) * (g_x[idx[i] * NF + j] - mean[j]);
      sd[j] = MathSqrt(s / n);
      if(sd[j] <= 1e-9)
         continue;
      bool clash = false;
      for(int q = 0; q < nk && !clash; q++)
        {
         int k = keep[q];
         s = 0.0;
         for(int i = 0; i < n; i++)
            s += (g_x[idx[i] * NF + j] - mean[j]) * (g_x[idx[i] * NF + k] - mean[k]);
         if(MathAbs(s / n / sd[j] / sd[k]) > CORR_DROP)
            clash = true;
        }
      if(clash)
         continue;
      ArrayResize(keep, nk + 1, NF);
      keep[nk] = j;
      nk++;
     }
   int d = nk + 1;
   double X[];
   ArrayResize(X, n * d);
   for(int i = 0; i < n; i++)
     {
      X[i * d] = 1.0;
      for(int q = 0; q < nk; q++)
         X[i * d + q + 1] = Clip((g_x[idx[i] * NF + keep[q]] - mean[keep[q]]) / sd[keep[q]], -5.0, 5.0);
     }

   int cut = (int)(n * 0.8);
   SideModel fresh[2];
   int y[];
   ArrayResize(y, n);
   for(int k = 0; k < 2; k++)
     {
      int seen[3];
      double cnt[3];
      double sum[3];
      ArrayInitialize(seen, 0);
      ArrayInitialize(cnt, 0.0);
      ArrayInitialize(sum, 0.0);
      double hold = 0.0;
      for(int i = 0; i < n; i++)
        {
         int s = 2 * idx[i] + k;
         y[i] = g_out[s];
         if(i < cut)
            seen[y[i]]++;
         cnt[y[i]] += 1.0;
         sum[y[i]] += g_lab_r[s];
         hold += g_held[s];
        }
      if(seen[0] == 0 || seen[1] == 0 || seen[2] == 0)
         return(false);
      if(!FitSoftmax(X, y, cut, d, fresh[k]))
         return(false);
      Calibrate(X, y, cut, n, d, fresh[k]);
      for(int q = 0; q < 3; q++)
         fresh[k].r[q] = sum[q] / cnt[q];
      fresh[k].hold = hold / n;
     }
   for(int k = 0; k < 2; k++)
      g_model[k] = fresh[k];
   ArrayResize(g_keep, nk);
   ArrayResize(g_mean, nk);
   ArrayResize(g_std, nk);
   for(int q = 0; q < nk; q++)
     {
      g_keep[q] = keep[q];
      g_mean[q] = mean[keep[q]];
      g_std[q] = sd[keep[q]];
     }
   g_d = d;
   g_ready = true;
   g_cnt_fit++;
   return(true);
  }

//+------------------------------------------------------------------+
//| Expected value and its posterior                                 |
//+------------------------------------------------------------------+
double CostR(const int t, const int k)
  {
   double at = g_atr[t];
   double spread = MathMax(0.25, g_sp[t]);
   if(g_shock[t] > 0.0)
      spread *= 3.0;
   double per_oz = spread + 2.0 * (0.05 + 0.05 * at) + InpCommission / 100.0;
   double swap = (k == 0 ? InpSwapLong : InpSwapShort) / 100.0;
   per_oz -= swap * g_model[k].hold / 24.0 * 7.0 / 5.0;
   return(per_oz / (InpSlAtr * at));
  }

void Evaluate(const int t, const int k, SideEval &e)
  {
   int d = g_d;
   double x[];
   ArrayResize(x, d);
   x[0] = 1.0;
   for(int q = 1; q < d; q++)
      x[q] = Clip((g_x[t * NF + g_keep[q - 1]] - g_mean[q - 1]) / g_std[q - 1], -5.0, 5.0);
   double z0 = 0.0;
   double z1 = 0.0;
   for(int j = 0; j < d; j++)
     {
      z0 += x[j] * g_model[k].w[j];
      z1 += x[j] * g_model[k].w[d + j];
     }
   double p[3];
   double r[3];
   double cost = CostR(t, k);
   for(int q = 0; q < 3; q++)
      r[q] = g_model[k].r[q] - cost;
   double sc = g_model[k].scale;
   double b0 = g_model[k].b0;
   double b1 = g_model[k].b1;
   Softmax3(z0 * sc + b0, z1 * sc + b1, p);
   e.p_tp = p[0];
   e.p_sl = p[1];
   e.p_to = p[2];
   e.ev = p[0] * r[0] + p[1] * r[1] + p[2] * r[2];
   e.m2 = p[0] * r[0] * r[0] + p[1] * r[1] * r[1] + p[2] * r[2] * r[2];
   // the two logits are jointly normal under the Laplace posterior: 2x2 covariance x' H^-1 x
   double u[];
   ArrayResize(u, 2 * d);
   ArrayInitialize(u, 0.0);
   for(int j = 0; j < d; j++)
      u[j] = x[j];
   CholSolve(g_model[k].chol, 2 * d, u);
   double s00 = 0.0;
   double s01 = 0.0;
   double s11 = 0.0;
   for(int j = 0; j < d; j++)
     {
      s00 += x[j] * u[j];
      s01 += x[j] * u[d + j];
     }
   ArrayInitialize(u, 0.0);
   for(int j = 0; j < d; j++)
      u[d + j] = x[j];
   CholSolve(g_model[k].chol, 2 * d, u);
   for(int j = 0; j < d; j++)
      s11 += x[j] * u[d + j];
   double l00 = MathSqrt(MathMax(s00, 1e-300));
   double l10 = s01 / l00;
   double l11 = MathSqrt(MathMax(s11 - l10 * l10, 0.0));
   int wins = 0;
   for(int i = 0; i < DRAWS; i++)
     {
      double d0 = z0 + l00 * g_eps[2 * i];
      double d1 = z1 + l10 * g_eps[2 * i] + l11 * g_eps[2 * i + 1];
      Softmax3(d0 * sc + b0, d1 * sc + b1, p);
      if(p[0] * r[0] + p[1] * r[1] + p[2] * r[2] > 0.0)
         wins++;
     }
   e.conf = (double)wins / DRAWS;
  }

void MakeDraws() // fixed standard-normal draws: the same test always gives the same result
  {
   ArrayResize(g_eps, 2 * DRAWS);
   ulong s = 20240611;
   for(int i = 0; i < DRAWS; i++)
     {
      s = (s * 48271) % 2147483647;
      double a = (double)s / 2147483647.0;
      s = (s * 48271) % 2147483647;
      double b = (double)s / 2147483647.0;
      double q = MathSqrt(-2.0 * MathLog(a));
      g_eps[2 * i] = q * MathCos(2.0 * M_PI * b);
      g_eps[2 * i + 1] = q * MathSin(2.0 * M_PI * b);
     }
  }

// returns 1 = long, -1 = short, 0 = no trade
int Decide(const int t, SideEval &e)
  {
   SideEval a;
   SideEval b;
   Evaluate(t, 0, a);
   Evaluate(t, 1, b);
   int side = a.ev >= b.ev ? 1 : -1;
   if(side > 0)
      e = a;
   else
      e = b;
   g_cnt_dec++;
   if(e.ev < InpMinEv)
     {
      g_cnt_ev++;
      return(0);
     }
   if(e.conf < InpMinConfidence)
     {
      g_cnt_conf++;
      return(0);
     }
   return(side);
  }

//+------------------------------------------------------------------+
//| Positions and risk                                               |
//+------------------------------------------------------------------+
void ForgetTrack(const int i)
  {
   int n = ArraySize(g_track);
   for(int j = i; j < n - 1; j++)
      g_track[j] = g_track[j + 1];
   ArrayResize(g_track, n - 1);
  }

void UpdateTracks(const int t) // results of positions closed since the last bar
  {
   for(int i = ArraySize(g_track) - 1; i >= 0; i--)
     {
      if(PositionSelectByTicket(g_track[i].ticket))
         continue;
      double pnl = 0.0;
      if(HistorySelectByPosition(g_track[i].ticket))
         for(int k = HistoryDealsTotal() - 1; k >= 0; k--)
           {
            ulong deal = HistoryDealGetTicket(k);
            pnl += HistoryDealGetDouble(deal, DEAL_PROFIT) + HistoryDealGetDouble(deal, DEAL_SWAP) +
                   HistoryDealGetDouble(deal, DEAL_COMMISSION);
           }
      if(pnl < 0.0)
        {
         g_losses++;
         g_lastloss = t;
         if(g_losses >= 4)
            g_pause = t + 48;
        }
      else
         g_losses = 0;
      ForgetTrack(i);
     }
  }

void CloseAll(const int t, const bool all)
  {
   for(int i = ArraySize(g_track) - 1; i >= 0; i--)
      if((all || t >= g_track[i].deadline) && PositionSelectByTicket(g_track[i].ticket))
         g_trade.PositionClose(g_track[i].ticket);
  }

bool GatesPass(const int t, const int side, const double equity)
  {
   if(g_killed)
      return(false);
   if(InpMaxDailyLoss > 0.0 && g_daystart > 0.0 && 1.0 - equity / g_daystart >= InpMaxDailyLoss / 100.0)
      return(false);
   int open = ArraySize(g_track);
   if(open >= InpMaxPositions || g_daytrades >= 12)
      return(false);
   for(int i = 0; i < open; i++)
      if(g_track[i].side != side)
         return(false);
   if(t - g_lastloss < 3 || t < g_pause)
      return(false);
   if(g_sp[t] > InpMaxSpread)
      return(false);
   if(AccountInfoInteger(ACCOUNT_MARGIN_MODE) != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING && open > 0)
      return(false); // a netting account would merge the second order into the first
   return(true);
  }

void Trade(const int t, const int side, const SideEval &e, const double equity)
  {
   double dist = InpSlAtr * g_atr[t];
   ENUM_ORDER_TYPE type = side > 0 ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   double price = SymbolInfoDouble(_Symbol, side > 0 ? SYMBOL_ASK : SYMBOL_BID);
   double sl = NormalizeDouble(price - side * dist, _Digits);
   double tp = NormalizeDouble(price + side * InpTpAtr * g_atr[t], _Digits);
   double loss = 0.0; // one lot at the stop, account currency
   if(!OrderCalcProfit(type, _Symbol, 1.0, price, sl, loss) || loss >= 0.0)
     {
      g_cnt_rej++;
      return;
     }
   loss = -loss;
   double open_risk = 0.0;
   for(int i = 0; i < ArraySize(g_track); i++)
      open_risk += g_track[i].risk;
   double frac = MathMin(InpRiskPct / 100.0, 0.25 * e.ev / e.m2) / (1 + g_losses); // quarter Kelly cap
   frac = MathMin(frac, MathMax(0.0, 3.0 * InpRiskPct / 100.0 - open_risk / equity));
   double lot = MathMin(frac * equity / loss, 3.0 * equity / (price * loss / dist)); // leverage cap 3
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double min_lot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   lot = MathFloor(lot / step + 0.000000001) * step;
   if(lot < min_lot)
     {
      if(frac <= 0.0 || min_lot * loss > equity * InpMinLotMaxRisk / 100.0)
        {
         g_cnt_small++;
         return;
        }
      lot = min_lot;
     }
   lot = NormalizeDouble(MathMin(lot, SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX)), 8);
   string note = "QTS EV " + DoubleToString(e.ev, 2) + " P " + DoubleToString(e.conf, 2);
   if(!g_trade.PositionOpen(_Symbol, type, lot, price, sl, tp, note) || g_trade.ResultOrder() == 0)
     {
      g_cnt_rej++;
      Print("QTS: order rejected: ", g_trade.ResultRetcodeDescription());
      return;
     }
   int n = ArraySize(g_track);
   ArrayResize(g_track, n + 1, 8);
   g_track[n].ticket = g_trade.ResultOrder(); // position ticket = opening order
   g_track[n].side = side;
   g_track[n].deadline = t + InpHorizon;
   g_track[n].risk = lot * loss;
   g_daytrades++;
   g_cnt_open++;
  }

//+------------------------------------------------------------------+
//| Events                                                           |
//+------------------------------------------------------------------+
int OnInit()
  {
   if(!MQLInfoInteger(MQL_TESTER))
     {
      Alert("QTS_XAUUSD is not validated for live trading: it runs in the Strategy Tester only.");
      return(INIT_FAILED);
     }
   if(StringFind(_Symbol, "XAU") < 0 && StringFind(_Symbol, "GOLD") < 0 && StringFind(_Symbol, "Gold") < 0)
     {
      Print("QTS: this expert is for gold (XAUUSD) only, not for ", _Symbol);
      return(INIT_FAILED);
     }
   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(100);
   g_trade.SetTypeFillingBySymbol(_Symbol);
   MakeDraws();
   g_peak = AccountInfoDouble(ACCOUNT_EQUITY);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   Print("QTS: bars ", g_n, ", trainings ", g_cnt_fit, ", decisions ", g_cnt_dec, ", EV too low ", g_cnt_ev,
         ", confidence too low ", g_cnt_conf);
   Print("QTS: trades ", g_cnt_open, ", blocked by risk limits ", g_cnt_gate, ", deposit too small ", g_cnt_small,
         ", rejected ", g_cnt_rej, ", drawdown stop ", (g_killed ? "YES" : "no"));
  }

void DetectServerTime(const MqlRates &rates[], const int n)
  {
   string names[6] = {"New York + 7h", "EET", "UTC+0", "UTC+1", "UTC+2", "UTC+3"};
   int best = -1;
   for(int z = 0; z < 6; z++)
     {
      int open = 0;
      for(int i = 0; i < n; i++)
         if(MarketOpen(ServerToUtc((long)rates[i].time, z)))
            open++;
      if(open > best)
        {
         best = open;
         g_tz = z;
        }
     }
   Print("QTS: broker server time ", names[g_tz], ", ", DoubleToString(100.0 * best / n, 1), "% of bars in gold hours");
  }

bool LoadBars()
  {
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   bool initial = g_n == 0;
   int want = initial ? InpHistoryBars : 50;
   int n = CopyRates(_Symbol, PERIOD_H1, 1, want, rates); // shift 1: closed bars only
   if(n <= 0)
      return(false);
   if(initial)
      DetectServerTime(rates, n);
   int added = 0;
   for(int i = 0; i < n; i++)
     {
      if(g_n > 0 && (long)rates[i].time <= g_server[g_n - 1])
         continue;
      AddBar((long)rates[i].time, rates[i].open, rates[i].high, rates[i].low, rates[i].close,
             (double)rates[i].tick_volume, rates[i].spread * _Point);
      added++;
     }
   if(initial)
      Print("QTS: ", n, " H1 bars before the start", (n < WARMUP + InpMinTrain ?
            ": too few to train yet, trading starts later in the test" : ", training now"));
   return(added > 0);
  }

void OnTick()
  {
   long now = (long)TimeCurrent();
   long ny = ToNy(ServerToUtc(now, g_tz));
   if(ArraySize(g_track) > 0 && WeekDay(ny) == 5 && ny % 86400 >= 16 * 3600 + 55 * 60)
      CloseAll(0, true); // flat before the weekend
   datetime bar = iTime(_Symbol, PERIOD_H1, 0);
   if(bar == g_lastbar || !LoadBars())
      return;
   g_lastbar = bar;
   int t = g_n - 1;
   UpdateTracks(t);
   CloseAll(t, false);
   UpdateTracks(t);

   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   long day = (ToNy(g_utc[t]) + 7 * 3600) / 86400; // trading day starts at 17:00 New York
   if(day != g_day)
     {
      g_day = day;
      g_daystart = equity;
      g_daytrades = 0;
     }
   g_peak = MathMax(g_peak, equity);
   if(!g_killed && InpMaxDrawdown > 0.0 && 1.0 - equity / g_peak >= InpMaxDrawdown / 100.0)
     {
      g_killed = true;
      Print("QTS: drawdown limit reached, no new entries");
     }

   if(t < WARMUP + InpMinTrain)
      return;
   if(g_trained < 0 || t - g_trained >= InpRetrainEvery)
     {
      FitModels(t);
      g_trained = t;
     }
   if(!g_ready)
      return;
   SideEval e;
   int side = Decide(t, e);
   if(side == 0)
      return;
   if(!GatesPass(t, side, equity))
     {
      g_cnt_gate++;
      return;
     }
   Trade(t, side, e, equity);
  }
//+------------------------------------------------------------------+
