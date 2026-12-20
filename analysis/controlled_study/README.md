# Controlled follow-up

The comparison uses new generations. It cannot recover the missing standard-profile logs from the workshop paper. The 35 scenarios reuse market periods and issuers. Neither the agents nor their training data were time-isolated.

## What changed

We used the proposal and revision contracts and role text from the standard and enriched_intense YAML files. Both arms use the same compact JSON format. We excluded the optional tone entry and replaced the original user templates with a shared task. Each agent saw up to 4,300 characters of the memo opening before the first ticker block and up to 1,500 characters per issuer. A single revision combines critique and allocation. The two revisions are generated separately from the same pair of proposals. Both roles use the same provider. A separate provider rates both explanations together. This is a new three-point rubric, not CRIT.

Five scenario-provider files needed extra format attempts. The runner allows four attempts. We never repair weights or drop a valid unfavorable result. The validator requires known assets, integer points summing to 100 and nonnegative weights. The request for two to five positions is advisory. Gemini returned 19 proposals and four first revisions outside that range by key count. Repeated setup jobs briefly overlapped on the first scenario and during format recovery. We used the final saved record for each cell and matched judge inputs to saved allocation weights. Retain one worker per scenario and avoid concurrent launches in the same folder.

The cap is an instruction, not a projection. summary.json gives counts over 70 role revisions per arm and warning activations over 35 scenarios. Each interval array gives n, mean paired difference and bootstrap 2.5th and 97.5th percentiles. The primary comparison is both minus cap. The Holm array covers trigger minus neutral, cap minus neutral and their interaction, in that order. The sign-flip tests are exploratory because scenarios overlap. Returns use first-to-last available close within the investment quarter with fractional units and zero interest. Profiles were never selected on returns.

## Recognition

The candidate list is explicit. The target symbol is hidden in the passage. We used one randomly selected available issuer per scenario, seed 17, and shuffled the choices. A technology memo warned that MSFT and NVDA were missing, so only the two available blocks entered its draw. The 120-token development pass truncated replies. We discarded that entire pass and ran both providers and both masks at 1,400 tokens. Expectations sum reciprocal candidate counts. The test measures recognition with choices. No masked portfolio returns are inferred.

## Replay

Use Python 3.12, LiteLLM 1.82.6, NumPy and PyYAML. Set DEBATE_ARCHIVE to the package containing PACKAGE_MANIFEST.json. Run in a private output directory outside Git, with S pointing to this directory. The local records contain the original evidence. Only aggregate outputs are shared.

    python "$S/recognition_summary.py"
    python "$S/summarize.py"
    python -m unittest discover -s "$S" -p test_local.py

For new paid data, explicitly set ALLOW_BILLED_RUN=yes and supply ANTHROPIC_API_KEY and GEMINI_API_KEY via the process environment. Run identify.py, controlled.py 35 4, then judge.py, in that order. Use a fresh private working directory. The budget guard is per working directory and uses estimated token costs. Check provider rates and funding before reuse. One trial cannot establish stability across generation seeds.
