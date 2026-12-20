"""Price-only plumbing checks and a forward paper simulation. No order placement."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import requests
import pandas as pd

GROUPS = [["SPY","TLT","GLD"], ["AAPL","AMD","MSFT","NVDA"], ["KO","PEP","JNJ","XLP"]]
ASSETS = sorted(sum(GROUPS, []))
CUTOFF = "2026-12-18"
PIN = "c8b24a00b106279ec17f434421b8978e0b5e341d"


def read_prices(data, ticker):
    meta = data["Meta Data"]
    if meta["2. Symbol"] != ticker:
        raise ValueError("Symbol mismatch")
    key, = [k for k in data if k.startswith("Time Series (")]
    series = pd.Series({pd.Timestamp(k):float(v["4. close"]) for k,v in data[key].items()}).sort_index()
    if not series.index.is_unique or not np.isfinite(series).all() or min(series) <= 0:
        raise ValueError("Invalid series")
    return series


def checks():
    out = {}
    for market, names in [("AlphaVantageDemo", ["IBM"]), ("AITraderV1", ["AAPL","GOOG","MSFT"])]:
        series = {}
        for ticker in names:
            url = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol=IBM&apikey=demo"
                   if ticker=="IBM" else f"https://raw.githubusercontent.com/HKUDS/AI-Trader/{PIN}/data/daily_prices_{ticker}.json")
            r = requests.get(url,timeout=30)
            r.raise_for_status()
            series[ticker] = read_prices(r.json(),ticker)
        frame = pd.DataFrame(series).dropna()
        if len(frame) < 11:
            raise ValueError("Insufficient aligned data")
        out[market] = dict(symbols=names, aligned=len(frame), start=str(frame.index.min()), end=str(frame.index.max()),
            last_ten_bar_equal_weight=float((frame.iloc[-1]/frame.iloc[-11]-1).mean()))
    return out


def inputs(prices, cutoff=CUTOFF):
    if (len(prices)<61 or str(prices.index[-1].date()) != cutoff or not prices.index.is_unique or
            not prices.index.is_monotonic_increasing or set(prices.columns)!=set(ASSETS)
            or not np.isfinite(prices.values).all() or (prices.values<=0).any()):
        raise ValueError("Missing, stale or invalid data")
    def features(x):
        return [round(100*(x.iloc[-1]/x.iloc[-1-k]-1),2) for k in [20,60]] + [
            round(100*x.pct_change().iloc[-20:].std()*np.sqrt(252),2)]
    return [{k:features(prices[k]) for k in group} for group in GROUPS]


# Exact bytes in 9499837. This is a single frozen evaluation.
FROZEN_SHA256 = "03523acd78619382e98246b76def423450479e8aae48062139802b3bb5dd1e6b"
SESSIONS = pd.to_datetime([
    "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24",
    "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31",
    "2027-01-04", "2027-01-05", "2027-01-06",
])


def load_frozen(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError("Expected original forward.json from 9499837")
    return json.loads(raw)


def require_closed(now):
    if now < pd.Timestamp("2027-01-06 16:00", tz="America/New_York"):
        raise ValueError("Wait for the January 6 closing prices")


def forward(frame, commitment):
    prices = frame.loc[frame.index > pd.Timestamp(CUTOFF)]
    if (not prices.index.equals(SESSIONS) or not prices.columns.is_unique or
            set(prices.columns)!=set(ASSETS) or not np.isfinite(prices.values).all() or
            (prices.values<=0).any()):
        raise ValueError("Review calendar or missing quotes")
    returns = prices.iloc[-1]/prices.iloc[0]-1
    result = []
    for names, row in zip(GROUPS, commitment["allocations"], strict=True):
        r = returns[names]
        out = {"equal": float(r.mean())}
        if set(row) != {"claude-haiku-5-5", "gemini-2.5-flash-lite"}:
            raise ValueError("Expected both frozen providers")
        for provider, weights in row.items():
            if not np.isfinite(list(weights.values())).all():
                raise ValueError("Nonfinite weight")
            if set(weights)!=set(names) or min(weights.values())<0 or abs(sum(weights.values())-1)>1e-8:
                raise ValueError("Invalid portfolio")
            out[provider] = float(r @ pd.Series(weights))
        result.append(out)
    return result


if __name__ == "__main__":
    if sys.argv[1]=="sources":
        print(json.dumps(checks(), indent=2))
    else:
        import yfinance as yf
        if sys.argv[1]=="freeze":
            prices = yf.download(ASSETS,start="2026-08-01",end="2026-12-19",auto_adjust=False,progress=False)["Close"]
            print(json.dumps(dict(cutoff=CUTOFF, source="Yahoo Finance via yfinance, unadjusted close",
                input_sha256=hashlib.sha256(prices.to_csv().encode()).hexdigest(),features=inputs(prices)),indent=2))
        elif sys.argv[1]=="evaluate":
            require_closed(pd.Timestamp.now(tz="UTC"))
            commitment = load_frozen(sys.argv[2])
            prices = yf.download(ASSETS,start="2026-12-21",end="2027-01-07",auto_adjust=False,progress=False)["Close"]
            print(json.dumps(forward(prices,commitment),indent=2))
