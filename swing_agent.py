"""
Swing trading signal agent for NSE stocks (educational, places no orders).

Setup:     pip install yfinance pandas numpy
Backtest:  python swing_agent.py backtest
Today:     python swing_agent.py scan

Rules
  Entry : close > 200-day average AND RSI(14) < 40; buy at next day's open
  Stop  : entry - 2 x ATR(14)
  Target: entry + 3 x ATR(14)
  Time  : exit at the close of the 20th trading day if neither is hit
"""
import sys
import numpy as np
import pandas as pd

# Nifty 50 as of Dec 2026 (BSE replaced Wipro on 30 Sep 2026). Update after each index review.
TICKERS = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE
BAJAJFINSV BEL BHARTIARTL BSE CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM
HCLTECH HDFCBANK HDFCLIFE HINDALCO HINDUNILVR ICICIBANK INDIGO INFY ITC JIOFIN
JSWSTEEL KOTAKBANK LT M&M MARUTI MAXHEALTH NESTLEIND NTPC ONGC POWERGRID RELIANCE
SBILIFE SHRIRAMFIN SBIN SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN
TRENT ULTRACEMCO""".split()

YEARS = 10
RSI_MAX, STOP_ATR, TARGET_ATR, MAX_DAYS = 40, 2.0, 3.0, 20
COST = 0.003  # round-trip brokerage + charges + slippage; excludes capital gains tax


def load(ticker):
    import yfinance as yf
    df = yf.Ticker(ticker + ".NS").history(period=f"{YEARS}y", auto_adjust=True)
    return df[["Open", "High", "Low", "Close"]].dropna()


def indicators(df):
    d = df.copy()
    c = d.Close
    d["sma200"] = c.rolling(200).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d["rsi"] = 100 * up / (up + dn)
    tr = pd.concat([d.High - d.Low, (d.High - c.shift()).abs(),
                    (d.Low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d["signal"] = (c > d.sma200) & (d.rsi < RSI_MAX)
    return d


def backtest_one(ticker, df):
    d = indicators(df)
    trades, i, n = [], 200, len(d)
    while i < n - 1:
        if not d.signal.iloc[i]:
            i += 1
            continue
        start = i + 1
        entry, atr = d.Open.iloc[start], d.atr.iloc[i]
        stop, target = entry - STOP_ATR * atr, entry + TARGET_ATR * atr
        exit_px = None
        last = start + MAX_DAYS - 1
        for j in range(start, min(last + 1, n)):
            r = d.iloc[j]
            if r.Low <= stop:  # if both hit on one day, assume the stop came first
                exit_px, why = min(r.Open, stop), "stop"
            elif r.High >= target:
                exit_px, why = max(r.Open, target), "target"
            elif j == last:
                exit_px, why = r.Close, "time"
            if exit_px is not None:
                break
        if exit_px is None:
            break  # trade still open at end of data
        trades.append(dict(ticker=ticker, entry_date=d.index[start].date(),
                           exit_date=d.index[j].date(), entry=round(entry, 2),
                           exit=round(exit_px, 2), reason=why,
                           return_pct=round((exit_px / entry - 1 - COST) * 100, 2)))
        i = j + 1
    return trades


def backtest(data):
    t = pd.DataFrame([x for k, df in data.items() for x in backtest_one(k, df)])
    if t.empty:
        return print("No trades found.")
    t.to_csv("trades.csv", index=False)
    r = t.return_pct
    loss = -r[r < 0].sum()
    print(f"Trades         : {len(t)}")
    print(f"Win rate       : {(r > 0).mean():.1%}")
    print(f"Avg per trade  : {r.mean():+.2f}% (after costs)")
    print(f"Avg win / loss : {r[r > 0].mean():+.2f}% / {r[r <= 0].mean():+.2f}%")
    print(f"Profit factor  : {r[r > 0].sum() / loss if loss else np.inf:.2f}  (below 1 = loses money)")
    bh = np.mean([(df.Close.iloc[-1] / df.Close.iloc[200] - 1) * 100 for df in data.values()])
    print(f"Buy & hold     : {bh:+.0f}% avg per stock over the test window")
    print("All trades saved to trades.csv")


def scan(data):
    rows = []
    for k, df in data.items():
        x = indicators(df).iloc[-1]
        if x.signal:
            rows.append(dict(stock=k, date=x.name.date(), close=round(x.Close, 2),
                             rsi=round(x.rsi, 1), approx_stop=round(x.Close - STOP_ATR * x.atr, 2),
                             approx_target=round(x.Close + TARGET_ATR * x.atr, 2),
                             momentum_6m_pct=round((x.Close / df.Close.iloc[-126] - 1) * 100, 1)))
    if not rows:
        return print("No buy setups today. Staying in cash is a valid signal.")
    out = pd.DataFrame(rows).sort_values("momentum_6m_pct", ascending=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("backtest", "scan"):
        sys.exit("Usage: python swing_agent.py [backtest|scan]")
    data = {}
    for k in TICKERS:
        try:
            df = load(k)
            if len(df) > 260:
                data[k] = df
            else:
                print(f"skip {k}: not enough data")
        except ImportError:
            sys.exit("Run first: pip install yfinance pandas numpy")
        except Exception as e:
            print(f"skip {k}: {e}")
    if not data:
        sys.exit("No data downloaded. Check your internet connection.")
    (backtest if mode == "backtest" else scan)(data)
