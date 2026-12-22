# Order and repeated choices

Run `python3 api_review/verify.py` from the repository root using Python 3.10 or newer. The script uses stored outcomes and makes no live calls. These exploratory results condition on the recorded model outputs. Identical prompts shared one response within each pass.

Judge codes a and g denote Claude Haiku 5.5 (thinking off) and Gemini 2.5 Flash-Lite (temperature zero). The limit was 128 tokens. Order maps A through D to equal, inverse volatility, momentum and contrarian rules indexed 0 through 3. Use the sealed W1 features only. Shuffle sorted assets with seed 20261221 plus the zero-based basket index and shuffle rule IDs with seed 761 plus that index. Rotate left and round weights to six decimals. finance_first precedes two format retries. finance includes them. rotate contains three new passes without format retries. The printed rows give provider, missing decisions, basket count, same-order and cross-order agreement percentages and numbers of baskets favoring each.

> Blinded research simulation. Choose the allocation you expect to give the highest two-session portfolio return. Only use the provided trailing information. Each asset row shows 20-session return, 60-session return and annualized 20-session volatility, in percent. Allocations give weights in the same asset order. No explanation. Reply with a single letter A, B, C, or D.
