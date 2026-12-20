# Can a reasoning score help choose among six portfolios?

December 19, 2026. Exploratory companion to the frozen price pilot. Record the design before generating candidates. Use the same three baskets and windows as [the pilot plan](dec19.md). Keep the original decisions separate. Freeze each new panel before its entry session opens in New York. Do not replace a missed window with a retrospective run.

Each basket has six candidates. Claude Haiku 5.5 and Gemini 2.5 Flash-Lite each make one recommendation from each of three perspectives (momentum, risk and reversal). This short task isolates the ranking step. It does not recreate the debate or the original CRIT prompts. Use integer weights totaling 100%, long only. Retain duplicate portfolios and ties. Repeat for three matched conditions inspired by [KTD-FIN](https://arxiv.org/abs/2605.28359).

* Identity only shows the cutoff and symbols.
* Visible adds trailing 20- and 60-session price returns and annualized 20-session volatility.
* Blinded uses the same numbers and order with letters only. Omit dates and company descriptions. Check the full outgoing messages for identifier leakage. This cannot rule out inference from the numbers.

Both models independently rate each candidate without its author, other scores or future prices. Average four 0–100 ratings for logical validity, evidential support, consideration of alternatives and causal alignment. In separate requests with the same evidence, have each judge rate the allocation alone. Both judges will see some outputs from their own model family. Report cross-family subsets separately. Use the first valid response and log retries.

## Primary comparison

For the blinded condition and Gemini judge, compare the mean simple price return of the highest-scoring candidates with the mean of all six returns. This is the expected gain over a uniform random choice. Average within basket first, then equally across baskets within each window. The evidence is stronger if rankings also beat the weights-only judge. That comparison changes the rubric along with the information seen, so it cannot isolate the causal effect of reasoning.

Report Claude separately. Also show within-basket Spearman correlations with midranks (undefined for a constant series), equal-weight asset returns, and the gain over a rule that selects the candidate with the largest weighted trailing 20-session return. Report all three modes. Measure half the L1 distance from equal weights and between matched visible and blinded allocations. Use unadjusted close-to-close returns without fees or dividends. Record any price discontinuities before interpretation.

The three windows share assets and adjacent market conditions. Report them individually and keep conclusions descriptive. No significant result is required for reporting. A later confirmatory study should lock the judge and endpoint, set an economically meaningful minimum effect, size the study using variability across windows and evaluate on additional untouched dates. Use time blocks for uncertainty. An interval spanning both material gain and loss leaves the question open.
