"""Swing trading dashboard for NSE stocks. Educational; places no orders."""
import hashlib
import time as time_mod
from datetime import date, datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import requests

from swing_agent import (MAX_DAYS, RSI_MAX, STOP_ATR, TARGET_ATR, TICKERS,
                         indicators)


API = "https://api-t1.fyers.in"
IST = ZoneInfo("Asia/Kolkata")


def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        st.error(f"Add {name} in your app's Settings > Secrets, then reload.")
        st.stop()


def symbol(t):
    return f"NSE:{t}-EQ"


def login():
    """Returns today's access token for this browser session, or shows the login button."""
    today = datetime.now(IST).date()
    if st.session_state.get("token") and st.session_state.get("token_day") == today:
        return st.session_state["token"]
    app_id, key = secret("FYERS_APP_ID"), secret("FYERS_SECRET")
    code = st.query_params.get("auth_code")
    if code:
        st.query_params.clear()
        try:
            r = requests.post(API + "/api/v3/validate-authcode", timeout=15, json={
                "grant_type": "authorization_code", "code": code,
                "appIdHash": hashlib.sha256(f"{app_id}:{key}".encode()).hexdigest()}).json()
        except Exception as e:
            r = {"message": type(e).__name__}
        if r.get("access_token"):
            st.session_state["token"], st.session_state["token_day"] = r["access_token"], today
            return r["access_token"]
        st.error(f"Fyers login failed: {r.get('message', 'unknown error')}. Try again.")
    url = API + "/api/v3/generate-authcode?" + urlencode({
        "client_id": app_id, "redirect_uri": secret("REDIRECT_URI"),
        "response_type": "code", "state": "swing"})
    st.write("Log in with Fyers to see live prices. You'll need to do this once a day.")
    st.link_button("Log in with Fyers", url, type="primary")
    st.stop()


def get(path, token, params):
    r = requests.get(API + path, params=params, timeout=15,
                     headers={"Authorization": f"{secret('FYERS_APP_ID')}:{token}"}).json()
    if r.get("s") not in ("ok", "no_data"):
        raise RuntimeError(r.get("message", "Fyers request failed"))
    return r


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load(ticker, day, _token):
    candles, end = [], day
    for _ in range(5):  # Fyers allows about one year of daily candles per request
        start = end - timedelta(days=364)
        time_mod.sleep(0.35)  # stay under the per-minute rate limit
        candles += get("/data/history", _token, {
            "symbol": symbol(ticker), "resolution": "D", "date_format": "1",
            "range_from": str(start), "range_to": str(end), "cont_flag": "1"}).get("candles", [])
        end = start - timedelta(days=1)
    if not candles:
        raise ValueError("no data returned")
    df = pd.DataFrame(candles, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    df.index = (pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert(IST)
                .dt.tz_localize(None).dt.normalize())
    df = df[~df.index.duplicated()].sort_index()
    return df[["Open", "High", "Low", "Close"]]


def load_all(token):
    data, failed = {}, []
    bar = st.progress(0.0, "Loading price history (2-3 minutes the first time)...")
    for i, t in enumerate(TICKERS, 1):
        try:
            df = load(t, datetime.now(IST).date(), token)
            if len(df) > 260:
                data[t] = df
            else:
                failed.append(t)
        except Exception:
            failed.append(t)
        bar.progress(i / len(TICKERS), f"Loading price history: {t}")
    bar.empty()
    return data, failed


def with_live(data, token):
    """Put the live quote into today's candle."""
    r = get("/data/quotes", token, {"symbols": ",".join(symbol(t) for t in data)})
    quotes = {q["n"]: q["v"] for q in r.get("d", []) if q.get("s") == "ok"}
    now = datetime.now(IST)
    today = pd.Timestamp(now.date())
    out = {}
    for t, df in data.items():
        v = quotes.get(symbol(t))
        df = df.copy()
        if v and v.get("lp") and now.weekday() < 5 and now.time() >= time(9, 15):
            bar = [v.get("open_price"), v.get("high_price"), v.get("low_price"), v["lp"]]
            last = df.iloc[-1]
            holiday = df.index[-1] < today and np.allclose(bar[:3], last.values[:3])
            if all(bar) and not holiday:
                df.loc[today] = bar
        out[t] = df
    return out


def buy_table(data):
    rows = []
    for t, df in data.items():
        x = indicators(df).iloc[-1]
        if x.signal:
            rows.append({"Stock": t, "Data date": x.name.date(), "Price": round(x.Close, 2),
                         "RSI": round(x.rsi, 1),
                         "Approx stop-loss": round(x.Close - STOP_ATR * x.atr, 2),
                         "Approx target": round(x.Close + TARGET_ATR * x.atr, 2),
                         "6-month return %": round((x.Close / df.Close.iloc[-126] - 1) * 100, 1)})
    out = pd.DataFrame(rows)
    return out.sort_values("6-month return %", ascending=False) if rows else out


def check_exit(df, entry, bought):
    d = indicators(df)
    before = d[d.index.date < bought]
    if before.empty or np.isnan(before.atr.iloc[-1]):
        return None
    atr = before.atr.iloc[-1]
    stop, target = entry - STOP_ATR * atr, entry + TARGET_ATR * atr
    held = d[d.index.date >= bought]
    status = "HOLD"
    for n, (day, r) in enumerate(held.iterrows(), 1):
        if r.Low <= stop:
            status = f"EXIT: stop-loss was hit on {day.date()}"
        elif r.High >= target:
            status = f"EXIT: target was hit on {day.date()}"
        elif n >= MAX_DAYS:
            status = f"EXIT: {MAX_DAYS} trading days reached on {day.date()}"
        if status != "HOLD":
            break
    return dict(status=status, stop=stop, target=target, price=d.Close.iloc[-1])


def long_term_table(data):
    rows = []
    for t, df in data.items():
        c = df.Close.iloc[-1260:]
        years = (c.index[-1] - c.index[0]).days / 365.25
        if years < 3:
            continue
        cagr = (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1
        vol = c.pct_change().std() * np.sqrt(252)
        rows.append({"Stock": t, "Yearly growth %": round(cagr * 100, 1),
                     "Volatility %": round(vol * 100, 1),
                     "Worst fall %": round((c / c.cummax() - 1).min() * 100, 1),
                     "Growth per unit risk": round(cagr / vol, 2),
                     "Years of data": round(years, 1)})
    out = pd.DataFrame(rows)
    return out.sort_values("Growth per unit risk", ascending=False) if rows else out


st.set_page_config(page_title="NSE Swing Agent", layout="wide")
st.title("NSE Swing Agent")
st.caption("Rule-based signals on live Fyers prices. Not investment advice. No orders are placed.")

token = login()
history, failed = load_all(token)
if failed:
    st.warning("Could not load: " + ", ".join(failed))
if not history:
    load.clear()
    st.error("No market data from Fyers. Reload the page to log in again.")
    st.session_state.pop("token", None)
    st.stop()


@st.fragment(run_every=15)
def dashboard():
    now = datetime.now(IST)
    try:
        data = with_live(history, token)
        st.caption(f"Prices checked at {now:%H:%M:%S} IST. Refreshes every 15 seconds.")
    except Exception as e:
        data = history
        st.warning(f"Live prices unavailable ({e}). Showing the last loaded data.")
    if now.weekday() < 5 and time(9, 15) <= now.time() < time(15, 30):
        st.info("Market is open. Buy signals are provisional until the 3:30 pm close.")
    buy, sell, long_ = st.tabs(["When to invest", "When to exit", "Long term"])
    with buy:
        st.write(f"Stocks above their 200-day average with RSI below {RSI_MAX}.")
        table = buy_table(data)
        if table.empty:
            st.success("No buy setups right now. Wait.")
        else:
            st.dataframe(table, hide_index=True)
    with sell:
        stock = st.selectbox("Stock you bought", list(data))
        entry = st.number_input("Your buy price (₹)", min_value=0.0, step=1.0)
        bought = st.date_input("Date you bought", value=now.date() - timedelta(days=7),
                               max_value=now.date())
        st.caption("Assumes no split or bonus since you bought. The purchase day's full range is checked.")
        if entry > 0:
            res = check_exit(data[stock], entry, bought)
            if res is None:
                st.error("Not enough price history before that date.")
            else:
                (st.success if res["status"] == "HOLD" else st.error)(res["status"])
                a, b, c = st.columns(3)
                a.metric("Latest price", f"₹{res['price']:,.2f}", f"{(res['price']/entry-1)*100:+.1f}%")
                b.metric("Stop-loss", f"₹{res['stop']:,.2f}")
                c.metric("Target", f"₹{res['target']:,.2f}")
    with long_:
        st.write("Ranked by the last 5 years of price growth relative to volatility. "
                 "This shows what **has** grown steadily. It does not check earnings or debt, "
                 "excludes dividends, and can't tell you what will grow.")
        st.dataframe(long_term_table(history), hide_index=True)


dashboard()
