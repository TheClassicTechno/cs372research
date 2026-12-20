"""Market calendar for the accelerated study. Dates are Eastern."""
import datetime as dt
from zoneinfo import ZoneInfo

NY=ZoneInfo("America/New_York")
GROUPS=[s.split() for s in (
    "SPY TLT GLD", "AAPL AMD MSFT NVDA", "KO PEP JNJ XLP",
    "XLE XLF XLK XLV", "EFA EEM IWM QQQ", "JPM BAC GS MS",
    "XOM CVX COP SLB", "HD LOW WMT COST", "MRK PFE ABBV AMGN",
    "CAT DE HON GE")]
ASSETS=sorted(sum(GROUPS,[]))
DATES=("2026-12-18 2026-12-21 2026-12-22 2026-12-23 2026-12-24 2026-12-28 2026-12-29 "
       "2026-12-30 2026-12-31 2027-01-04 2027-01-05 2027-01-06 2027-01-07 2027-01-08 "
       "2027-01-11 2027-01-12 2027-01-13 2027-01-14 2027-01-15 2027-01-19 2027-01-20 2027-01-21").split()
WINDOWS=[(DATES[i],DATES[i+1],DATES[i+3],DATES[i+6]) for i in range(0,18,3)]


def close(day):
    return dt.datetime.fromisoformat(day+("T13:00" if day=="2026-12-24" else "T16:00")).replace(tzinfo=NY)
