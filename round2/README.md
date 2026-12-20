# Timing sensitivity

Use the existing SEC submissions cache from analysis/sec_dates.py. It includes company_tickers.json, issuer JSON files and any historical submissions needed by the original join. Run from here with Python 3.12.

    python timing.py "$CACHE" > replay.json
    cmp result.json replay.json
    python -m unittest

The test uses elapsed Eastern wall-clock hours to a nominal cutoff. The zero-, one-, seven- and thirty-day checks are exploratory. Overlap keys 2 and 3 index the short and long exit columns in the planned windows. The digest check covers the first accelerated panel only. A dated public archive would strengthen provenance. Future observations must come from the specified prices after the relevant close.

See [Look-Ahead-Bench](https://arxiv.org/abs/2601.13770) and [ForecastBench](https://arxiv.org/abs/2409.19839).
