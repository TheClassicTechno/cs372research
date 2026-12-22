# Reproduce the candidate-set analysis

From the repository root on Python 3.12+ with no third-party packages, run

    python3 review_dec21/selection_checks.py > /tmp/choices.json
    python3 -m unittest discover -s review_dec21

The unit suite reconciles all means and intervals at 10 decimal places. The inputs are analysis/rq1/per_run_results.csv and icml2027/gemini_results.json. For full provenance, supply the original archive to robustness_dec19/audit.py and set DEBATE_ARCHIVE for analysis/test_archive_replay.py. Prior performance means the expanding average of previous observed scenario Sharpes per configuration. Every basket from the current quarter is excluded. Cold starts and ties are uniform. Both return and Sharpe evaluate the same historical Sharpe-based choice. Absolute return is in percentage points. Scores are matched at ten decimals.

The candidate sets, contrasts, baselines and resampling checks are exploratory. All fixed choices are reported to avoid selecting the best in hindsight. We make no simultaneous significance claim across the two outcomes, three menus and two main comparators. The 3,125 samples represent only five years. The annual sensitivity conditions on the historical ranking path and cannot establish the performance of a rule relearned in a different market.

## Independent confirmation

Preserve icml2027/fast/protocol.md and the W1 seal. The frozen December 21 entry has a December 23 primary exit. Never infer missing future prices, backfill late windows or silently revise forecasts. Archive dated immutable features, release timestamps, prices, raw code version and a public or third-party timestamped hash before entry. Verify one forecast per basket and each planned horizon. Compute the registered short-window contrast first. Longer horizons overlap. A local digest alone does not certify creation time. Keep identity masks, reruns and cost stress tests secondary.

For a subsequent study choose the smallest useful effect before sampling. With independent nonoverlapping windows, two-sided 5% size, 80% power and a hypothetical paired gain of 0.5 window SD, the normal approximation requires ceil(((1.96+0.842)/0.5)^2) = 32 windows. Five independent years would require about 1.25 SD under this idealized approximation. Use simulation with actual autocorrelation and costs before planning deployment. Preselect a single primary selector versus a mechanical rule. If promoting the two comparisons over three menus to confirmatory tests, adjust that six-test family, for example with Holm. Do not pool short-horizon returns and annual Sharpe units.

Replay the same-month search with `python review_dec21/reconcile.py /path/to/vintages`. Inputs are the original 48 downloaded ALFRED CSVs, matched by digest. The output lists cutoff, series, observation month, count of later archived vintages, and classification. Prioritize an exact same-date value, then an exact later value, then proximity within 0.05 in that series' units. This last category is a descriptive tolerance, with no presumption of equivalent data. The archive is sparse. Preserve the original mismatch analysis.
