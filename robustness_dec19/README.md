# Does the evaluator difference survive changes in the time unit?

Across 35 historical scenarios, the Gemini-selected runs averaged **0.171 more Sharpe units** and **0.895 percentage points more return** than the GPT-selected runs. With equal weight per quarter, the Sharpe difference was 0.187. Omitting one calendar year at a time gave 0.123 to 0.206. Resampling whole years gave a much wider range of plausible conclusions.

| Resampling unit | Observed blocks | Sharpe difference, 95% interval | Return difference in points, 95% interval |
|---|---:|---:|---:|
| Quarter | 12 | 0.013 to 0.336 | 0.189 to 1.534 |
| Half-year | 8 | 0.037 to 0.319 | 0.136 to 1.561 |
| Year | 5 | −0.024 to 0.251 | −0.028 to 1.422 |

With only five observed years, these intervals illustrate sensitivity. The annual interval includes zero for both outcomes. Shared assets, nearby periods, missing quarters and historical leakage limit inference. These are retrospective choices among six archived runs. They do not test future performance.

## Checks

1. Join icml2027/gemini_results.json to analysis/rq1/per_run_results.csv by scenario and configuration. Check 210 unique outcomes. With the optional archive argument the script also verifies 10,970 file hashes through analysis/archive_replay.py and reconstructs GPT means from 490 role scores. Gemini uses the stored ratings. No model calls occur.
2. Use scores before four-decimal archival rounding. Round to ten decimal places for numerical ties, then divide selection probability equally across winners. Using archived group scores instead changes one top set. Uniform means drawing one of six runs uniformly. Sharpe is averaged over choices, never computed on a blended portfolio.
3. For each draw sample observed nonoverlapping calendar blocks with replacement. Keep all scenarios and both judges together and divide by the number of sampled scenarios. Calendar labels preserve gaps. No synthetic periods or wraparound enter the analysis. This is a calendar cluster sensitivity check. [Time-series bootstrap guidance](https://arch.readthedocs.io/en/latest/bootstrap/timeseries-bootstraps.html) describes how other block schemes change endpoint handling. Dependence can cross calendar boundaries.
4. Reconcile scenario means with archived contrasts. Report all six contrasts and every omitted block in results.json. Half-year suffix 0 denotes January through June. The prospective study stays separate and unchanged.

## Reproduction

This exploratory audit used a38545e on December 19, 2026. Run the following in robustness_dec19 with Python 3.12 and NumPy 2.5.5. For the full check append the path of the original unpacked archive to the audit command. Both modes produced the same report.

```sh
python -m unittest -q
python audit.py > /tmp/cs372-icml-dec18_replay.json
cmp results.json /tmp/cs372-icml-dec18_replay.json
```

The [percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) use 20,000 draws with seed 20261219 and endpoints at the 2.5th and 97.5th percentiles. Each interval covers a single contrast. We make no family-wide significance claim. The full numbers are in [results.json](results.json).
