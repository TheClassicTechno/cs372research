> See the [December 19 results](dec19.md) for current status. The notes below reflect the earlier study.

# CS372 manuscript evidence and review status

December 19, 2026. This is an internal guide to the anonymous ICML draft. The PDF is the manuscript. Do not upload the repository as an anonymous supplement.

## What came forward

The workshop source is neuripsworkshoppaper.tex at revision 903dd2c. The ICML paper keeps the historical design (lines 183–260), intervention comparisons (395–410), system diagram (831–840), rescoring and agent tables (1213–1328), claim schema, templates and sample memo (1755–3281). The old financial summary and repeatability probe move to Appendix C. The new analysis asks whether the score can choose among six alternatives. The follow-up tests two instructions separately.

The original log dump used independent-run tests for dependent observations. The draft uses the scenario analysis instead. It leaves out the unsupported prompting gain, speculative case narratives, unrelated exploratory provider tables and workshop checklist. The templates are historical illustrations with typeset normalization. They do not describe the short follow-up requests. See analysis/controlled_study for the actual follow-up.

## Review issues and evidence

| Concern | Manuscript response | Remaining limit |
|---|---|---|
| R1, historical score gain | Section 3 and archive_replay.json. All 210 archived runs have enriched roles. The old 0.72 to 0.84 claim is removed. | Original basic-profile logs remain missing. Section 6 is a new study. |
| R2, historical leakage | Section 7 and recognition_summary.json. Both masking levels still permit identification. | No future-return recall test, masked trading comparison or prospective holdout. |
| R3, limits and warnings | Section 6 and Appendix D. The four retry arms share a starting debate. See summary.json and retry_diagnostics.json in analysis/controlled_study. | Three and seven triggers. Limits were advisory. The compact task changes the models, aggregation and execution. |
| R4, uncertainty | Sections 4–5 and Appendix B. Report scenario intervals, quarter sensitivity, multiplicity and an illustrative independent-pairs calculation. | No prespecified equivalence claim. The illustration is not a power calculation for the clustered design. |
| R5, evaluation scope | Same-family replay of 490 arguments. Cross-provider evaluation of compact explanations only. | Independent scoring of the original 490 arguments and a second domain remain open. |
| R6, prior work | Section 2 separates self-consistency, voting, critique and audit. Section 6 uses identical aggregation across retry arms. | No claim that debate beats voting or that agreement demonstrates conformity. |
| R7, portfolio synthesis | Section 5 and Appendix B. Own-agent comparisons use analysis/rq1/agent_level_stats.json. | Market outcomes remain noisy measures of reasoning. |
| R8, equal allocation | Section 5 reports the security benchmark from analysis/rq1/vs_equal_weight_clustered.json. Appendix C reports historical single-agent and ensemble results. | The 1/N comparison does not include all other historical systems. |
| Repeated markets and draw noise | Sections 4–5, quarter_sensitivity.json and Appendix C. Shading in the inherited plot is an illustrative standard error. | Five repeat scenarios for one configuration. No repeated generations for the compact experiment. |

## Reproduction

From the repository root, with NumPy and pandas installed, run the following commands. Use the private archive variable only on a machine authorized to read the data.

    python analysis/selection.py
    python analysis/quarter_sensitivity.py
    python -m unittest discover -s analysis
    uv run --no-project --with matplotlib --with pandas --with numpy python analysis/paper_figures.py
    (cd icml2027 && latexmk -pdf -halt-on-error main.tex)

The selection analysis joins analysis/rq1/per_run_results.csv and analysis/task1_camera_ready/results/per_run_results_fresh.csv. It checks keys, paths and outcomes before ranking. Compare output to selection.json. The figures read these summaries, analysis/verify_paper_tables.csv and analysis/seed_variance_report.txt. The historical system diagram is shared with the workshop paper.

For full archive tests set DEBATE_ARCHIVE to the directory containing PACKAGE_MANIFEST.json. In the separate private study directory follow analysis/controlled_study/README.md and run retry_diagnostics.py alongside summarize.py and recognition_summary.py. The three summaries reproduced from saved records. Run unittest discovery there with the controlled_study directory as the start directory and test*.py as the pattern. No new inference is required. The historical financial summaries, repeatability probe and second evaluator scores are inherited records. Their original model generations were not repeated for this revision.

## Before submission

[Verify-Agents](https://verify-agents-workshop.github.io/) describes its OpenReview papers as non-archival with no proceedings. The [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers) permits presentations at workshops without published proceedings. That presentation alone does not disqualify this draft. Confirm other overlapping work, team consent, contribution and AI disclosures, submission limits and reviewing obligations. The abstract and paper deadlines are January 14 and January 22 AoE respectively. No submission has been made.
