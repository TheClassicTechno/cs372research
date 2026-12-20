# Short-window study, December 19, 2026

Freeze this plan before generation. The short study has its own forecasts and never replaces the original January 6 endpoint. We already saw judge scores for three baskets on the December 18 features. All other combinations are new. We chose baskets for sector and asset diversity after inspecting input availability. This convenience sample supports exploratory comparisons.

| Window | Features through | Enter | Primary exit | Secondary exit |
|---|---|---|---|---|
| 1 | Dec 18 | Dec 21 | Dec 23 | Dec 29 |
| 2 | Dec 23 | Dec 24 | Dec 29 | Jan 4 |
| 3 | Dec 29 | Dec 30 | Jan 4 | Jan 7 |
| 4 | Jan 4 | Jan 5 | Jan 7 | Jan 12 |
| 5 | Jan 7 | Jan 8 | Jan 12 | Jan 15 |
| 6 | Jan 12 | Jan 13 | Jan 15 | Jan 21 |

Use the ten fixed baskets in analysis/fast_data.py. Use Eastern exchange closes. Freeze all decisions and scores before the entry open. Skip missed windows. Keep every valid first answer and all ties and duplicate allocations. Report failed responses, missing quotes and split events. No trades. Use long-only integer percentages and unadjusted close-to-close price returns without dividends. Treat a split inside a window as a flag for manual review before reporting. The five-session sensitivity uses the original two-session decisions and overlaps other windows.

For each basket, generate six portfolios per mode (symbols and date alone, those plus price features, or anonymous numbers alone). Use the existing three styles and two models. Features are trailing 20- and 60-session price returns and annualized 20-session volatility. Repeat the original ranking and randomized explanation protocols using the shorter horizon. Run one additional full rubric rating per judge and candidate to measure repeatability. Compare exact top sets and within-group changes. Estimate own-model preference descriptively by comparing each judge's own-versus-other score gap, then averaging the gaps of the two judges. This balances differences in candidate pools but cannot isolate bias.

Primary endpoint per window is Gemini's mean selected two-session return minus the uniform mean of the six options in the blinded condition. Split top ties equally. Average equally across baskets, then equally across complete windows. Report all windows regardless of direction. Secondary comparisons include Claude, within-basket rank correlations, selection by weighted trailing 20-session return, equal asset allocation, own and other model subsets, and the same allocation question with original, absent, swapped or generic reasoning. Compare original minus absent first. Cost sensitivity charges 0, 5, 10 and 25 basis points per unit of one-way turnover from equal asset weights at entry. Keep the initial ranking fixed. Ten baskets share each market window. Avoid treating baskets, repeated ratings or overlapping horizons as independent draws.

Retrospective sensitivity uses a compact new single-decision task on all 35 archived scenarios. Compare four memo macro values with their ALFRED counterparts holding the available assets and rounded trailing indicators fixed, in separate requests to both providers. Report paired changes, allocation distance and costs. This isolates a data substitution in the new task. It cannot certify historical prompts or training histories as leakage free.

Use the first valid format. Separate ledger ceilings per window are $1 for Claude and $0.45 for Gemini. Reserve $0.80 and $0.50 respectively for the historical sensitivity. Total estimated API charge ceiling $10 across these jobs. No paid OpenAI calls.
