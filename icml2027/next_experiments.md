> See the [December 19 results](dec19.md) for current status. The notes below reflect the earlier study.

# CS372 follow-up decisions, December 19

This is a research plan with local checks. It is not a preregistration. No new provider requests or financial trades were made. The historical panel, compact follow-up and any future panel must stay distinguishable.

## 1. Does changing the auditor change which portfolio wins?

The archived role prompts cover 210 macro, 210 technical and 70 risk evaluations. GPT-5 scored them and GPT-5 scored them again. Claude and Gemini graded short explanations on a different scale in the compact comparison. Neither substituted for the original CRIT judge.

Use one external family first. Gemini 2.5 Flash-Lite is a low-cost continuity option if its exact build is available and approved for the archived material. A provider change also changes model capability. A more capable Claude judge could check whether any difference holds across multiple alternatives. Do not pool auditors or appoint a winner by whichever correlates best with historical returns. [Evaluative Fingerprints](https://arxiv.org/abs/2601.05114) motivates comparing rankings across judges. Its results concern another domain.

1. Confirm data permissions and paid endpoint handling. Inventory scripts check selected patterns, not licensing or comprehensive de-identification. Do not upload the archive. Use only the system and user strings of each task. Keep the role and evidence, omit original scores, file paths, final portfolio returns and experiment labels.
2. Test format and cost on a stratified subset without inspecting outcomes. Use the same model snapshot, system/user roles, four pillars and output contract for all items. Keep one record per opaque ID. Cache responses and counts securely. Log invalid attempts. If changing the rubric, start a separate arm.
3. Require all 490 responses. The primary descriptive endpoint is agreement on the six-way top set over 35 scenarios. Report the mean gap in selection gains with a paired scenario interval, role and pillar disagreement, within-scenario correlations and quarter sensitivity. Compare with GPT-5 repeatability. Agreement does not establish validity.
4. The existing second GPT-5 audit used 7,569,810 input and 1,528,232 completion tokens. At [Google's listed standard text prices](https://ai.google.dev/gemini-api/docs/pricing#gemini-2.5-flash-lite) of $0.10 and $0.40 per million, those volumes would cost about $1.37. Different tokenizers, reasoning, retries and model routing change cost. This is an estimate, not a cap. Check the served model and actual token accounting before scaling.

From the repository root run python analysis/judge_transfer.py "$DEBATE_ARCHIVE" for an offline inventory. A second argument accepts a private JSON dictionary of opaque ID to parsed rubric response, with four pillar_scores in [0,1]. The offline script has no API adapter. Original-response replay verifies all 35 choices under common precision. Rebuilding both sides from role scores avoids one artificial tie break.

## 2. Would the result hold without access to future information?

Two problems require different fixes. A model can remember an event. A data pipeline can also supply a statistic published after the cutoff, even to a model trained years earlier.

The December 31, 2022 briefing included 3.5% unemployment. [BLS on December 2](https://www.bls.gov/news.release/archives/empsit_12022022.htm) gave 3.7% for November. [BLS on January 6](https://www.bls.gov/news.release/archives/empsit_01062023.htm) gave 3.5% for December. The draft now reports the 24 affected runs and a quarter omission check. The remaining 11 quarters have not been certified clean. Historical outputs are frozen.

For the next panel use these sources and checks.

| Input | Decision rule |
|---|---|
| [FRED and ALFRED](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html) | Use a closed historical vintage at the end of the last complete day before decisions. Save the observation and publication dates. Prefer a prior day if intraday availability is uncertain. The revised builder requests a vintage and aligns inflation to its actual observation month. Test live series availability before generating new briefings. |
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Retain accession, acceptance time and original filing. Include only public filings available before cutoff. Never backfill an amendment into the original release. |
| [Alpha Vantage](https://www.alphavantage.co/documentation/) or licensed point-in-time market data | Freeze the eligible list at decision time, including securities that later disappear. Store raw closes, splits, dividends, delisting treatment and a cash benchmark. Verify coverage and rights first. Keep later outcome adjustments out of prompts. |
| Text and news | Require release timestamps and archived source versions. Drop sources lacking these. Prevent summaries from adding outside facts and disable tools. |

Freeze the eligible universe, input hashes, decision time, execution rule, model versions and analysis before outcomes. Write a timestamped commitment to allocations and scores before the first eligible execution close. Simulate only. Record prices afterward. Primary replication should keep a full quarter, the original objective and matched configurations. Starting now cannot produce a completed new quarter before January 22. A shorter prospective pilot can test operational feasibility, with a separate endpoint and no pooled historical claims.

[AI-Trader](https://arxiv.org/abs/2512.10971) illustrates live evaluation. [KTD-Fin](https://arxiv.org/abs/2605.28359) motivates consistent masking of dates and entities across the full interface. [Lopez-Lira et al.](https://arxiv.org/abs/2504.14765) explain why residual memorization remains possible. For a secondary historical stress test, compare original, issuer-masked and issuer-plus-calendar-masked panels with consistent labels, shuffled ordering, normalized price levels and tests for identifier remnants. Removing information can change the task. Never certify a masked historical benchmark as prospective.

## 3. Does the warning change decisions beyond sampling variation?

The two arms sometimes make separate calls with identical instructions. Among untriggered scenarios, allocations differed in 28/32 Claude comparisons and 0/28 Gemini comparisons. Among triggered scenarios they differed in 2/3 and 2/7. Only one scenario triggered both providers. A different response can come from drawing again. [DISSENT](https://arxiv.org/abs/2612.03780) motivates distinguishing evidence-based convergence from premature agreement. Our allocation-distance indicator is not a diagnosis of conformity.

Start with five new draws per provider on the ten existing triggered provider–scenario pairs and a prespecified sample of nontriggered controls. Reuse the exact stored pre-warning texts for a conditional replay, with fresh request IDs. Pair warning plus limit with limit alone and a second independent limit-only call. Compare half the absolute weight difference summed across assets, compliance and paired Sharpe. Estimate background variability using the two limit-only calls. Keep this pilot descriptive. It needs a separate replay adapter and cleared stored text.

For fresh full debates, the controlled.run replicate option creates distinct cache tags and output locations while preserving prompt text. Use one private study root for total usage. Changing a tag does not guarantee diverse outputs, especially with Gemini at temperature zero. Keep temperature fixed for replication and report duplicate rates. Any temperature change is a new experiment.

Five complete draws across 35 scenarios and two providers would mean 350 provider–scenario runs and 5,600 planned agent calls at 16 each, before rating or format recovery. The observed rates imply about 15 and 35 triggers across those draws if rates persist. These are expected events, not independent markets. Five is a pilot design choice, not a power guarantee.

For a larger study, sample new markets before viewing outcomes. Fix initial divergence at least 0.10 and revised divergence below 80% of initial. Freeze each first revision before branching. Keep the all-scenario policy effect separate from the conditional effect on triggered cases. Count independent quarters, scenarios and generations separately. Average repeats within scenario before inference. Do not lower the threshold after looking at results. Determine sample size from pilot variance and a prespecified smallest meaningful effect.

## Local reproduction

Use the existing analysis environment and the controlled-study dependencies. Set DEBATE_ARCHIVE to the private archive root. No credentials are needed for these checks.

    python analysis/temporal_review.py "$DEBATE_ARCHIVE"
    python analysis/controlled_study/trigger_review.py "$PRIVATE_RECORD_DIRECTORY"
    python -m unittest discover -s analysis
    python -m unittest discover -s analysis/controlled_study
    python -m pytest data-pipeline/tests
