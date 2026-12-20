# Does the evaluator gap depend on 2023Q1?

Set VINTAGES to the folder of 48 ALFRED CSVs from analysis/vintage_audit.py. From here run `python pilot.py` and `python -m unittest -v` with Python 3.12 and NumPy 2.5.5. The full test requires VINTAGES.

The script checks hashes, recomputes each available macro value and joins cutoffs to the next quarter. For each scenario it gives tied top choices equal weight after rounding scores to ten decimals. Each selection entry contains the sample size and the mean Gemini minus GPT Sharpe difference. An empty group has a null result. The annual bootstrap keeps scenarios paired, resamples observed years and weights each sampled scenario equally.

The W1 panel checksum verifies agreement with a stored seal. It cannot establish when a file was created. No prospective outcomes are included. Matching a single economic series cannot exclude leakage through other inputs or a model's historical knowledge.
