> See the [December 19 results](dec19.md) for current status. The notes below reflect the earlier study.

# What the saved runs can support

## Prompting comparison

All 210 archived runs used enriched profiles. The historical summary gives no run IDs for the 0.72 to 0.84 comparison. See claim_evidence_map.md and analysis/task1_camera_ready/README.md. Ask the original experimenter for the run manifest, exact prompts, scorer version, per-agent outputs and aggregation rule. Without them, call the following study a new comparison.

Use the same 35 scenario IDs for the macro and technical agents. Compare the standard and enriched_intense profiles as packages. The standard profile already contains a causal contract. Changing both the contract and the role text cannot isolate either part. Freeze the rendered prompts, data cutoff, model versions, scoring rubric and decoding settings before collecting outcomes. Pair on scenario, retain failures and report the mean difference in recorded rubric scores with scenario-level uncertainty. Report pillar differences separately.

## Historical information check

Pair the original and masked versions of the same evidence. Use consistent, reversible aliases within a scenario. Replace names and symbols in instructions, evidence, examples and output schemas. Keep mapping files separate from model inputs and reverse the mapping before scoring. Verify that the identity transform preserves the original portfolio scores, that aliases round trip and that the text has no remaining identifiers. Compare the same fixed agent configuration with identical data cutoffs and budgets. Report paired changes in reasoning score and portfolio performance. Masking changes the information available and cannot by itself establish memorization. A fresh pair doubles the cost of the extra-arm-only estimate. A compatible unmasked arm could be shared with the prompting comparison if declared in advance.

## Retry controls

Run analysis/prepare_controls.py with the path to the verified 210-run archive. It checks the scenario and profile inputs and prints a design preview. Keep the output local. On the 35 baseline scenarios, the saved rounded divergence values would activate the instruction on 22. Recompute the indicator from the common initial state at full precision for any actual run. Never select arms from their eventual outcomes.

The existing runner appends limits when an intervention fires. The planned comparison requires every scenario to get one extra revision in every arm. Use the same saved initial state for all four arms. Pass a neutral instruction when the indicator is off. Apply the limit independently of the nudge. Check retry allocations against the original proposal, including newly introduced or removed positions. Keep noncompliant outcomes in the assigned arm. The limit is an instruction. Do not silently clip or renormalize the model output. See matched_control.txt for the statistical plan.

The helper tests the decision and allocation rules. A model runner still needs to clone the same starting state for all arms, save the raw replies and run portfolio evaluation. Check these steps on development fixtures before any billed run.

## Independent scoring

Pair each of the 490 original agent prompts with the same run and role. Verify permission to transfer the archived material, exclude prior verdicts and financial outcomes from judge inputs, test schema parsing on development examples and record failures. Aggregate within run, then compare across matched scenarios. Treat scores from another vendor as a sensitivity check.

## What identifier masking can test

Use `python3 analysis/mask_assets.py ARCHIVE` to check the original archive in memory.
Run `DEBATE_ARCHIVE=ARCHIVE python3 -m unittest discover -s analysis -p test_mask_assets.py`
with the same directory to check actual saved portfolio weights. No prompt or mapping is written.

For the new study, use one Mask instance per scenario and seed across all agents and rounds. Apply render to every outgoing message including examples and scoring instructions. Keep the unmasked evaluation key outside the conversation. Validate each newly assembled request. Reject an unknown or out-of-universe alias before historical scoring and report invalid output counts by arm. Check weight sums and trading constraints separately. Assets map back exactly. Redacted prose cannot be reconstructed from the masked input.

The first pass replaces uppercase tickers and listed company aliases. The stronger pass removes a list of distinctive product and third-party clues. For example, Apple and AAPL receive the same asset label while iPhone becomes [REDACTED]. The archive checks cover those explicit strings. They do not guarantee anonymity. Delta and Meta can be ordinary words. Dates, industries, unlisted subsidiaries and numeric series can identify companies. Manually review ambiguous replacements and run a blinded issuer-recovery test before interpreting results. Compare against chance within each scenario and check that all quantitative evidence and citation links survived.

Treat the two seeds as sensitivity checks within scenario. Pair fresh original and masked runs with the same profile, model and data cutoff. Keep the standard-versus-enriched comparison separate. A change under masking can reflect lost context, different tokenization or knowledge of past events. Report the observed paired differences and scenario-level intervals regardless of direction. The archive has no recoverable original standard arm.

On the December 18 replay, seeds 17 and 29 each covered 210 archived runs across 35 scenarios, including 210 memos and 2,125 prompt files. The strong mask left zero scanner matches against 36 ticker symbols, 62 aliases and 36 additional cues. All 420 final portfolio round trips preserved the original weights exactly. This check did not recompute market returns or call a model.
