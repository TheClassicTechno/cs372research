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
