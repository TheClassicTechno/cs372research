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


def inputs(prices):
    if (len(prices)<61 or str(prices.index[-1].date()) != CUTOFF or not prices.index.is_unique or
            not prices.index.is_monotonic_increasing or set(prices.columns)!=set(ASSETS)
            or not np.isfinite(prices.values).all() or (prices.values<=0).any()):
        raise ValueError("Missing, stale or invalid data")
    def features(x):
        return [round(100*(x.iloc[-1]/x.iloc[-1-k]-1),2) for k in [20,60]] + [
            round(100*x.pct_change().iloc[-20:].std()*np.sqrt(252),2)]
    return [{k:features(prices[k]) for k in group} for group in GROUPS]


def forward(frame, commitment):
    prices = frame.loc[frame.index > pd.Timestamp(CUTOFF)].iloc[:11]
    if len(prices)<11:
        raise ValueError("Wait for 11 closing prices")
    if (not prices.index.is_monotonic_increasing or not prices.index.is_unique or
            str(prices.index[0].date())!="2026-12-21" or str(prices.index[-1].date())!="2027-01-06"
            or set(prices.columns)!=set(ASSETS) or not np.isfinite(prices.values).all() or (prices.values<=0).any()):
        raise ValueError("Review calendar or missing quotes")
    returns = prices.iloc[-1]/prices.iloc[0]-1
    result = []
    for names, row in zip(GROUPS, commitment["allocations"], strict=True):
        r = returns[names]
        out = {"equal": float(r.mean())}
        for provider, weights in row.items():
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
            prices = yf.download(ASSETS,start="2026-12-21",end="2027-01-07",auto_adjust=False,progress=False)["Close"]
            print(json.dumps(forward(prices,json.loads(Path(sys.argv[2]).read_text())),indent=2))
