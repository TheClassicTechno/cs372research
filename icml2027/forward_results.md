# Forward ranking study, December 19

The [design](forward_protocol.md) was pushed in 03146ba before generation. The [first decision file](ranking_2026-12-18.json) contains 54 recommendations and 216 judge scores, including dimension scores and hashes of the private rationales. Each condition has three baskets. Claude and Gemini assessed the same candidates. The weights-only prompt initially elicited weights or unexpected keys, so we discarded the first weights-only pass and specified the numeric schema for both judges. We retained the candidate cache. Offline replay with network calls disabled reproduced every final record.

| Input | Distinct portfolios in baskets 1, 2 and 3 | Identical top sets across judges |
|---|---|---|
| Blinded | 6, 6, 5 | 1 of 3 |
| Visible | 6, 5, 5 | 1 of 3 |
| Identity only | 6, 3, 1 | 2 of 3 |

Rankings refer to candidate IDs. Two different candidates can recommend the same allocation. A constant outcome gives an undefined correlation. Keep that basket's zero selection gain. The 368 settled requests include 44 discarded weights-only calls and 54 further format attempts. Token-based estimates are $0.02905 for Gemini and $0.05988 for Claude. No prices after the cutoff have entered this analysis.

## How to read the outcomes

A judge might identify the best argument and still select a portfolio that loses money. Compare each selection with a uniform choice among the same six candidates. A positive difference means an improvement over that choice, even if both lost money. Use Spearman correlation to ask the separate question of whether the whole ordering predicted returns. Check whether reading the argument helped relative to scoring only the weights. That comparison varies the rubric too. A cleaner follow-up would use an identical quality question and randomly assign matched, omitted or shuffled rationales while keeping the weights and evidence fixed.

[Campbell and Thompson](https://www.nber.org/papers/w11468) assess forecasts against a simple out-of-sample benchmark. Our corresponding baselines include equal asset weights and trailing momentum. [The Price of Thought](https://arxiv.org/abs/2609.30705) finds that changes in reasoning effort can yield unstable portfolio choices. Here we measure the usefulness of scores for a fixed candidate set. [AI-Trader](https://arxiv.org/abs/2512.10971) motivates the forward timing. [KTD-FIN](https://arxiv.org/abs/2605.28359) motivates masking. This adaptation uses short recommendations, no tools and three baskets. It does not reproduce either benchmark. The alias checks only catch listed patterns. Feature values can still reveal an issuer. In a [post-freeze recognition probe](rank_probe.json), we gave each model one asset’s three percentages and a shuffled list of basket members. Claude identified 4 of 11 assets and Gemini 5 of 11. Uniform guessing would average three correct per model. The small sample and shared baskets leave substantial uncertainty. The probe cost an estimated $0.00694 in total, bringing the whole follow-up to $0.09630.

## Replay and next windows

From the repository root, run the first command any time. The second requires the January 6, 2027 close and finalized daily data. Set PRIVATE to a private working directory outside the repository. Use a fresh destination for each export. The report includes the original six portfolios and the separate ranking experiment. Return units are fractions. The script checks the two initial file hashes, trading sessions and full quote panel. Keep the raw CSV and verify splits and interruptions before interpretation.

    python analysis/check_rank.py icml2027/ranking_2026-12-18.json
    python analysis/rank_outcomes.py evaluate 2026-12-18 "$PRIVATE/exit1"

After the January 6 close and before the January 7 open, prepare the next inputs. The next generation step requires a separate private STUDY_ROOT, ALLOW_BILLED_RUN=yes and authorized provider credentials. It incurs charges. Publish the frozen panel and timestamp before entry. Missing the window means skipping that period.

    python analysis/rank_outcomes.py prepare 2027-01-06 "$PRIVATE/inputs2"
    python analysis/controlled_study/forward_rank.py "$PRIVATE/inputs2/report.json" icml2027/ranking_2027-01-06.json --live

Repeat for cutoff 2027-01-22 before January 25. Evaluate the two later windows with their cutoff dates after the January 22 and February 8 closes. Verify future file hashes against their pre-entry commits. The [accelerated job](fast/README.md) now covers the January 6 evaluation. The two later ten-session runs remain optional. The calendar uses the [NYSE holiday schedule](https://www.nyse.com/trade/hours-calendars) for these windows.

## Fixed-question follow-up

The [randomized design](rationale_protocol.md) was recorded in 0e0baff before rating. Each judge evaluated every allocation with its original explanation, another candidate's text, no explanation and a generic circular explanation. The grading question stayed fixed. [All 432 ratings](explanations.json) matched the private responses. The additional token estimate was $0.0057974 for Gemini and $0.0459752 for Claude. No new allocation was generated.

Run python analysis/score_reasons.py from the repository root for score differences and top sets. The existing January 6 evaluation command now also checks the hash of the explanation ratings. Its rationale section gives original-minus-control differences in selected price returns, split evenly across tied winners. Its summary section includes same-family and cross-family gains over separate three-candidate pools. A family difference can reflect candidate quality.

In the blinded baskets, omitting the explanation changed all three Gemini top sets through ties. None lost all its original winners. Claude kept the same single winner in each basket. Effects on returns are pending. The additional ten-session windows beyond January 6 remain unscheduled and the new explanation module is specific to the first window.
