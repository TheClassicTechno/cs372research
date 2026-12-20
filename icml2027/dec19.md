# December 19 follow-up

The earlier cost and readiness notes describe the plan before execution. The new results below supersede those status entries. The accepted workshop paper is unchanged.

## Which portfolio won?

[Selection records](gemini_results.json) give the six scores, returns, Sharpe ratios and tie weights for each scenario under two judges. In the 2021Q4 example, Gemini tied A7 baseline and A10 baseline. Neither was the highest-Sharpe run. Across the full panel, Gemini beat the six-way mean Sharpe more often than GPT-5. This exploratory comparison changes with the judge, and we have one Gemini pass.

To replay privately, set DEBATE_ARCHIVE to the original package directory and PRIVATE to the directory containing crit, repeats and vintages. Use the analysis environment with NumPy, pandas, SciPy, PyYAML and requests. The controlled study also imports LiteLLM. These commands read saved files without calling models.

    python analysis/compare_judges.py "$PRIVATE/crit" "$DEBATE_ARCHIVE"
    python analysis/recheck_panel.py "$DEBATE_ARCHIVE" "$PRIVATE/crit"
    python analysis/controlled_study/verify_draws.py "$PRIVATE/repeats"
    python analysis/controlled_study/repeat_results.py "$PRIVATE/repeats"
    python -m unittest discover -s analysis
    python -m unittest discover -s analysis/controlled_study

[The independent calculation](recheck.json) recomputes ranks directly from the response files. We used individual scores at common precision for the provider comparison and stored group scores for the historical rescore. These conventions give three and two original ties, respectively.

## What information was available?

[ALFRED comparison](vintage_audit.json) covers 48 printed values. For a clean rerun, rebuild each briefing from the observations available on its date and recheck all summaries, price adjustments, historical issuer membership, earnings releases and news timestamps. A later revision can change a figure without proving that the model exploited future information. [Filing checks](sec_dates.json) cover 225 distinct references and compare the Eastern acceptance date with the earliest end-of-day briefing cutoff. They leave the source of each statement in the summaries open.

    python analysis/vintage_audit.py "$DEBATE_ARCHIVE" "$PRIVATE/vintages"
    python analysis/sec_dates.py "$DEBATE_ARCHIVE" "$PRIVATE/sec"

Missing files trigger public data requests. Set SEC_USER_AGENT to an identifying research user agent with a contact address before downloading. Ticker mappings can change. The historical XOM filings use CIK 34088.

The [recognition test](recognition_numeric.json) reuses seed 17 and one target per case. We kept the candidate list and replaced all issuer evidence with eight rounded features. The result measures closed-list identification. [KTD-FIN](https://arxiv.org/abs/2605.28359) motivates masking. We could not verify an official benchmark download. The [price checks](source_checks.json) exercise the [Alpha Vantage demo](https://www.alphavantage.co/documentation/) and a pinned [AI-Trader data sample](https://github.com/HKUDS/AI-Trader/tree/c8b24a00b106279ec17f434421b8978e0b5e341d/data) using equal weights. The latter has hourly timestamps despite its filenames. Neither check evaluates the full trading framework.

## Which changes exceed ordinary variation?

[Protocol](repeat_protocol.md) and [results](repeat_results.json) cover all 350 provider, scenario and repetition combinations. The initial ceiling of four attempts left four Claude records incomplete. We recovered only those records using cached calls and up to eight attempts. Both limit-only branches began with the same prompt in all 700 agent pairs. No Gemini weight sequence differed across five repetitions within a scenario. All five Claude sequences differed within each scenario. This comparison includes provider settings and recovery behavior.

## What remains prospective?

[Six allocations](forward.json) were frozen in commit 9499837. The three baskets share the same time window and the agents used a smaller price-only task. Evaluate after the January 6 close when all quotes exist. Only the following command fetches the new closing prices for the forward pilot.

    python analysis/price_panels.py evaluate icml2027/forward.json

## Cost of this follow-up

| Task | Gemini USD | Claude USD |
|---|---:|---:|
| 490 archived arguments | 0.9147771 | 0 |
| [Repeat study](repeat_usage.json) | 2.8036100 | 5.5004110 |
| Recognition and forward pilot | 0.0039093 | 0.0104354 |
| Total | 3.7222964 | 5.5108464 |

These are estimates from reported tokens, before taxes or discounts. They exclude earlier work. We used per-million input and output rates of $0.10 and $0.40 for [Gemini](https://ai.google.dev/gemini-api/docs/pricing#gemini-2.5-flash-lite) and $0.10 and $0.50 for [Haiku](https://www.anthropic.com/claude/haiku). We made no paid OpenAI calls. Raw responses, prompt caches and credentials stay outside the repository.

## How to extend the pilot

The evaluator checks the exact bytes frozen in 9499837, both providers, finite weights and the full [NYSE calendar](https://www.nyse.com/trade/hours-calendars) for the requested interval. Run the evaluation command above after the January 6, 2027 close and allow time for the vendor to finalize quotes. Preserve the downloaded inputs with their retrieval time and hash for audit. Check for splits or trading interruptions before interpreting returns. Report each basket's provider return and equal-weight return, plus their difference in percentage points. Withhold results if the calendar or quotes fail validation. Never change the original file to accommodate a new window.

For further paper simulations, a proposed sequence of non-overlapping windows is below. Only the first has frozen weights. The existing evaluator is deliberately specific to that first window.

| Evidence through close | Simulated entry close | Exit close |
|---|---|---|
| Dec 18, 2026 | Dec 21, 2026 | Jan 6, 2027 |
| Jan 6, 2027 | Jan 7, 2027 | Jan 22, 2027 |
| Jan 22, 2027 | Jan 25, 2027 | Feb 8, 2027 |

Before the next entry, fix the full schedule and basket rules, use only available trailing observations, then publish a separate dated allocation file with model settings, input hashes and the scoring rule. Preserve failures and avoid stopping after a favorable window. Average basket differences within a window. Adjacent windows may share market conditions. Treat three windows as descriptive. To test the paper's judge-selection claim directly, also freeze six competing decisions per case and both judges' rankings before entry. The price-only pilot does not exercise that choice.

For a separate [KTD-FIN](https://arxiv.org/pdf/2605.28359v2) adaptation, hold the universe, trading rules, costs, decision time and asset order fixed. Compare identities and dates alone, identities and dates with price features, and the same price features with anonymous asset codes and relative dates. Use the same price normalization in the latter two conditions. Apply aliases to prompts, tool results and history. Remove absolute prices, calendars and identifying free text from blinded inputs. Audit the serialized inputs and include a closed-list identification probe. Compare paired returns and turnover by window. Label this a local adaptation until the authors' data and evaluation protocol can be verified.
