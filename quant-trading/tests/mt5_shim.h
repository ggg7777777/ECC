// Minimal stand-in for the MQL5 runtime, so tests can compile and run mt5/*.mq5 logic with g++.
// It is not MetaEditor: it checks syntax and behaviour of the calls used, on an OHLC tick path.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <ctime>
#include <vector>
using std::string;
typedef long long datetime;  // ulong comes from <stdlib.h>
// Bounds-checked like MQL5. Box keeps bool elements addressable.
template <class T> struct Box { T v; };
inline void oops(long i, long n) { fprintf(stderr, "array out of range: %ld of %ld\n", i, n); abort(); }
template <class T> struct Arr {
  std::vector<Box<T>> d;
  T &operator[](long i) { if (i < 0 || i >= (long)d.size()) oops(i, d.size()); return d[i].v; }
  const T &operator[](long i) const { return const_cast<Arr &>(*this)[i]; }
  void push_back(const T &x) { d.push_back({x}); }
  void clear() { d.clear(); }
  size_t size() const { return d.size(); }
};
// A parameter declared `T &x[]` in MQL5 accepts dynamic and static arrays.
template <class T> struct Ref {
  Arr<T> *a = nullptr; T *p = nullptr; long n = 0;
  Ref(const Arr<T> &x) : a(const_cast<Arr<T> *>(&x)) {}
  template <size_t N> Ref(const T (&x)[N]) : p(const_cast<T *>(x)), n(N) {}
  long size() const { return a ? (long)a->size() : n; }
  T &operator[](long i) const { if (i < 0 || i >= size()) oops(i, size()); return a ? a->d[i].v : p[i]; }
};
template <class T> int ArrayResize(Arr<T> &a, int n, int = 0) { a.d.resize(n); return n; }
template <class T> int ArrayResize(Ref<T> r, int n, int = 0) { if (!r.a) oops(n, r.n); return ArrayResize(*r.a, n); }
template <class T> int ArraySize(const Arr<T> &a) { return (int)a.size(); }
template <class T> int ArraySize(Ref<T> r) { return (int)r.size(); }
template <class T> void Fill(Ref<T> r, double v) { for (long i = 0; i < r.size(); i++) r[i] = (T)v; }
template <class T> void ArrayInitialize(const Arr<T> &a, double v) { Fill(Ref<T>(a), v); }
template <class T> void ArrayInitialize(Ref<T> r, double v) { Fill(r, v); }
template <class T, size_t N> void ArrayInitialize(T (&a)[N], double v) { Fill(Ref<T>(a), v); }
template <class T> void ArraySort(Ref<T> r) { std::sort(r.a->d.begin(), r.a->d.end(), [](auto &x, auto &y) { return x.v < y.v; }); }
template <class T> void ArraySetAsSeries(Arr<T> &, bool) {}
#define input
enum ENUM_ORDER_TYPE { ORDER_TYPE_BUY, ORDER_TYPE_SELL };
enum { FILE_READ = 1, FILE_WRITE = 2, FILE_TXT = 4, FILE_ANSI = 8, FILE_COMMON = 16, INVALID_HANDLE = -1 };
enum { INIT_SUCCEEDED = 0, INIT_FAILED = 1, MQL_TESTER, ACCOUNT_EQUITY, ACCOUNT_MARGIN_MODE,
       ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, SYMBOL_VOLUME_STEP, SYMBOL_VOLUME_MIN, SYMBOL_VOLUME_MAX,
       SYMBOL_ASK, SYMBOL_BID, POSITION_SYMBOL, POSITION_COMMENT, POSITION_MAGIC, PERIOD_H1,
       SYMBOL_TRADE_CONTRACT_SIZE, DEAL_PROFIT, DEAL_SWAP, DEAL_COMMISSION };
struct MqlDateTime { int year, mon, day, hour, min, sec, day_of_week, day_of_year; };
struct MqlRates { datetime time; double open, high, low, close; long tick_volume; int spread; };
struct Pos { ulong id; int side; double lot, price, sl, tp; string comment; };
const string _Symbol = "XAUUSD";
const int _Digits = 2;
const double _Point = 0.01;
std::vector<MqlRates> bars;
std::vector<Pos> book;
std::map<ulong, double> closed;   // position id -> result
size_t now_bar = 0;               // index of the forming bar in tester mode
double balance = 100000, bid_ = 0, spread_ = 0;
datetime clock_ = 0;
Pos sel;
ulong ids = 0;
double ask() { return bid_ + spread_; }
double pnl(const Pos &p) { return ((p.side > 0 ? bid_ : ask()) - p.price) * p.side * p.lot * 100; }
void done(size_t i, double px, const char *why) {
  Pos p = book[i];
  double v = (px - p.price) * p.side * p.lot * 100;
  balance += v;
  closed[p.id] = v;
  std::replace(p.comment.begin(), p.comment.end(), ' ', '_');
  printf("TRADE %s %s %lld %.4f\n", p.comment.c_str(), why, clock_, v / (std::fabs(p.price - p.sl) * p.lot * 100));
  book.erase(book.begin() + i);
}
struct CTrade {
  void SetExpertMagicNumber(ulong) {}
  void SetDeviationInPoints(ulong) {}
  bool SetTypeFillingBySymbol(string) { return true; }
  ulong ResultOrder() { return ids; }
  string ResultRetcodeDescription() { return ""; }
  bool PositionOpen(string, ENUM_ORDER_TYPE t, double lot, double px, double sl, double tp, string c) {
    book.push_back({++ids, t == ORDER_TYPE_BUY ? 1 : -1, lot, px, sl, tp, c});
    return true;
  }
  bool PositionClose(ulong id) {
    for (size_t i = 0; i < book.size(); i++)
      if (book[i].id == id) { done(i, book[i].side > 0 ? bid_ : ask(), "time"); return true; }
    return false;
  }
};
template <class... A> void Print(A... a) { (std::cerr << ... << a) << "\n"; }
template <class... A> void Alert(A... a) { Print(a...); }
int GetLastError() { return 0; }
bool IsStopped() { return false; }
void Sleep(int) {}
void TimeToStruct(datetime t, MqlDateTime &o) { time_t x = t; struct tm g; gmtime_r(&x, &g); o.year = g.tm_year + 1900; }
datetime iTime(string, int, int) { return bars[now_bar].time; }
int CopyRates(string, int, int start, int count, Arr<MqlRates> &r) {
  r.clear();
  long last = (long)now_bar - start, first = std::max(0L, last - count + 1);
  for (long i = first; i <= last; i++) r.push_back(bars[i]);
  return (int)r.size();
}
bool PositionSelectByTicket(ulong id) { for (auto &p : book) if (p.id == id) { sel = p; return true; } return false; }
ulong hist_ = 0;
bool HistorySelectByPosition(ulong id) { hist_ = id; return closed.count(id) > 0; }
int HistoryDealsTotal() { return 1; }
ulong HistoryDealGetTicket(int) { return hist_; }
double HistoryDealGetDouble(ulong id, int k) { return k == DEAL_PROFIT ? closed[id] : 0; }
int StringFind(string s, string x) { size_t i = s.find(x); return i == string::npos ? -1 : (int)i; }
bool MathIsValidNumber(double v) { return std::isfinite(v); }
double MathMax(double a, double b) { return std::max(a, b); }
double MathAbs(double v) { return std::fabs(v); }
double MathSqrt(double v) { return std::sqrt(v); }
double MathLog(double v) { return std::log(v); }
double MathExp(double v) { return std::exp(v); }
double MathPow(double a, double b) { return std::pow(a, b); }
double MathTanh(double v) { return std::tanh(v); }
double MathSin(double v) { return std::sin(v); }
double MathCos(double v) { return std::cos(v); }
datetime TimeCurrent() { return clock_; }
string TimeToString(datetime t) { return std::to_string(t); }
string IntegerToString(long v) { return std::to_string(v); }
string DoubleToString(double v, int d) { char b[64]; snprintf(b, 64, "%.*f", d, v); return b; }
long StringToInteger(string s) { return atol(s.c_str()); }
double StringToDouble(string s) { return atof(s.c_str()); }
int StringSplit(string s, char c, Arr<string> &o) {
  o.clear(); std::stringstream ss(s); string x;
  while (std::getline(ss, x, c)) o.push_back(x);
  return (int)o.size();
}
std::fstream file_;
int FileOpen(string n, int f) { file_.open(n, f & FILE_WRITE ? std::ios::out | std::ios::binary : std::ios::in); return file_.is_open() ? 1 : INVALID_HANDLE; }
string FileReadString(int) { string s; std::getline(file_, s); return s; }
bool FileIsEnding(int) { return file_.peek() == EOF; }
void FileWriteString(int, string s) { file_ << s; }
void FileClose(int) { file_.close(); }
long MQLInfoInteger(int) { return 1; }
long AccountInfoInteger(int) { return ACCOUNT_MARGIN_MODE_RETAIL_HEDGING; }
double AccountInfoDouble(int) { double e = balance; for (auto &p : book) e += pnl(p); return e; }
double SymbolInfoDouble(string, int k) {
  return k == SYMBOL_ASK ? ask() : k == SYMBOL_BID ? bid_ : k == SYMBOL_VOLUME_MAX ? 50 : 0.01;
}
int PositionsTotal() { return (int)book.size(); }
ulong PositionGetTicket(int i) { sel = book[i]; return sel.id; }
bool PositionSelect(string) { return !book.empty(); }
string PositionGetString(int k) { return k == POSITION_SYMBOL ? _Symbol : sel.comment; }
long PositionGetInteger(int);
bool OrderCalcProfit(ENUM_ORDER_TYPE t, string, double lot, double o, double c, double &v) {
  v = (c - o) * (t == ORDER_TYPE_BUY ? 1 : -1) * lot * 100; return true;
}
double MathFloor(double v) { return std::floor(v); }
double MathMin(double a, double b) { return std::min(a, b); }
double NormalizeDouble(double v, int d) { double m = std::pow(10, d); return std::round(v * m) / m; }
int CopyRates(string, int, datetime, datetime, Arr<MqlRates> &r) { r.clear(); for (auto &b : bars) r.push_back(b); return (int)r.size(); }
void load(const char *path) {
  std::ifstream f(path); string s; std::getline(f, s);
  while (std::getline(f, s)) {
    MqlRates b; double sp;
    sscanf(s.c_str(), "%lld,%lf,%lf,%lf,%lf,%ld,%lf", &b.time, &b.open, &b.high, &b.low, &b.close, &b.tick_volume, &sp);
    b.spread = (int)std::lround(sp / _Point); bars.push_back(b);
  }
}
