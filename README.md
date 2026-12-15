# Do Reasoning-Quality Metrics Predict Better Decisions?

**Verifying Multi-Agent Debate Against External Market Outcomes**
Juli Huang, Alanood Alrassan, Deveen Harischandra, Theodore Wu, Veljko Skarich, Matthew Hayes
(Stanford University). *Verify-Agents: Who Verifies the Agents?* workshop, NeurIPS 2026.

[Paper (PDF)](neuripsworkshoppaper.pdf) ·
[Poster (PDF)](https://github.com/TheClassicTechno/cs372research/blob/camera-ready/neurips_poster_template_for_agentic_financial_one/poster.pdf) ·
[Claim → evidence map](claim_evidence_map.md) · [Per-run data](analysis/rq1/per_run_results.csv)

Multi-agent LLM systems are often judged by internal reasoning-quality rubrics and consensus
measures. We test whether those proxies predict better *decisions*, using simulated portfolio
allocation as a testbed: every reasoning trace can be checked against an objective outcome (realized
return, Sharpe, drawdown). Specialist LLM agents run as a single agent, as an independent ensemble,
and in multi-round debate, scored with a CRIT-style four-pillar rubric and Jensen–Shannon portfolio
divergence.

![System design: simulation pipeline, multi-agent debate structure, and data generation pipeline](https://raw.githubusercontent.com/TheClassicTechno/cs372research/camera-ready/assets/system_design.png)

> **Camera-ready code.** The final paper version, the poster, the fresh CRIT re-scoring
> (`analysis/task1_camera_ready/`) and the figures are on the
> [`camera-ready`](https://github.com/TheClassicTechno/cs372research/tree/camera-ready) branch.

## News

- **Nov 2026:** camera-ready version, workshop poster, and a fresh re-scoring of all 490 per-agent
  CRIT evaluations (`analysis/task1_camera_ready/`).
- **Aug 2026:** submitted to the Verify-Agents workshop at NeurIPS 2026.
- **Feb–Apr 2026:** CS 372 project (Stanford): debate system, simulation, data pipeline,
  interventions.

## Findings

| Question | Finding | Evidence |
| :--- | :--- | :--- |
| **RQ1:** Do CRIT reasoning scores predict financial outcomes? | No detectable association | 210 runs on 35 reused scenarios. Sharpe: pooled r = +0.07 (scenario-clustered 95% CI [−0.13, 0.25]); within-scenario r = −0.02 ([−0.16, 0.12]). Fresh re-scoring of 490 agent evaluations: every interval includes zero |
| Are the scores movable at all? | Yes, by prompting | Structured prompts raise mean ρ̄ from 0.72 to 0.84 (Cohen's d ≈ 2.0) |
| **RQ2:** Does debate beat simple baselines? | Not on return | Debate beats an equal-weight (1/N) portfolio in only 33% of comparisons, with a return gap of −2.4 pp (95% CI [−4.1, −0.8]). Agents converge toward the group position during revision without new evidence (consensus convergence) |
| **RQ3:** Do interventions help? | The one that limits consensus collapse does; the one that repairs reasoning scores does not | A divergence-collapse trigger (A7) improves Sharpe by +0.14 (p = 0.028, uncorrected; not significant after Bonferroni). It also capped revision size, so the mechanism is not isolated. An RCA-style check lowers volatility and drawdown but not return. A causal-reasoning repair slightly degrades performance |

In the prompt comparisons against the single-agent baseline, every return difference falls inside the
measured run-to-run noise floor (±0.31 pp over 35 paired scenarios). Across configurations the
clearest benefits concern risk and risk-adjusted performance, not consistent alpha.

![CRIT score vs. Sharpe ratio, pooled and within scenario](https://raw.githubusercontent.com/TheClassicTechno/cs372research/camera-ready/assets/crit_vs_sharpe.png)

## Quickstart

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m multi_agent.demo --verbose          # full debate with mock LLMs, no API key needed
```

The demo prints each phase (propose → critique → revise → judge) for every agent. For live LLM
calls, set `OPENAI_API_KEY` in `.env` and add `--live` (for example
`--live --verbose --config 1`).

## Running experiments

A simulation takes an agent/debate configuration and a scenario:

```bash
./run_experiment.sh --agents config/debate/experiment_role_llm_A.yaml \
                    --scenario config/scenarios/2022Q1_inflation_shock.yaml
```

`run_experiment.sh` wraps `uv run python run_simulation.py` and saves a timestamped log to `logs/`.
Run `python run_simulation.py --help` for the flags: CRIT model, logging mode, prompt dumps,
parallelism and custom memos.

<details>
<summary><b>Reproducing the intervention ablations (A7, A8, A10)</b></summary>

Each ablation folder holds its debate configs, a manifest of the scenarios and git commit it ran
with, and a resumable runner:

```bash
python vskarich_ablations/ablation_7/run_ablation.py --workers 4 --retries 1
```

The 35 reused scenarios are in `config/scenarios/baseline_sweep/`, and the baseline debate configs in
`config/debate/baselines/`. Appendix "Experiment map" in the paper lists every condition and ablation.

</details>

<details>
<summary><b>Re-running the paper's analyses</b></summary>

All scripts read stored run artifacts, not runtime state.

```bash
python analysis/rq1_clustered_stats.py        # RQ1 scenario-clustered CIs, within-scenario r
python analysis/agent_level_crit.py           # each agent's CRIT vs. its own portfolio (490 agent-runs)
python analysis/vs_equal_weight_clustered.py  # debate vs. 1/N
python analysis/ablation_paired_ttests.py     # intervention paired tests
python analysis/seed_variance.py              # run-to-run noise floor
python analysis/make_crit_scatter_figure.py   # CRIT vs. Sharpe figure
python analysis/verify_paper_tables.py        # check paper tables against stored results
```

Outputs are in `analysis/rq1/`. The fresh GPT-5 re-scoring and its checksums are in
`analysis/task1_camera_ready/` (see its README).

</details>

## Data

Agents allocate on the first day of each quarter using the previous quarter's data and are evaluated
daily through the quarter. The 35 scenarios span 12 quarters (2021Q4–2025Q3), including the 2022 bear
market, the regional banking crisis and the AI-driven rally, with 3–35 tickers (mean 11.5) across
seven sectors. Inputs come from SEC EDGAR filings, earnings-call summaries, macro data, news
sentiment and Yahoo Finance daily prices (`data-pipeline/`). Agents use `gpt-5-mini` at temperature
0.3; CRIT scoring uses `gpt-5`.

## Repository map

```
multi_agent/          LangGraph debate: roles, prompts, propose/critique/revise/judge, majority vote
simulation/           simulation runner and broker (portfolio, trade execution)
agents/, models/      pluggable agent systems and shared Pydantic data contracts
eval/                 CRIT scorer, financial metrics, divergence, PID controller, interventions
data-pipeline/        EDGAR, earnings, macro, sentiment, daily price builder
config/               debate configs, agent profiles, scenarios (see config/HOW_TO_CONFIGURE.md)
vskarich_ablations/   intervention ablations with manifests and runners
analysis/             paper analyses; analysis/rq1/ holds the released per-run tables
results/              seed-variance and scenario runs used in the paper
paper.tex, neuripsworkshoppaper.tex/.pdf, checklist.tex   paper sources
neurips_poster_template_for_agentic_financial_one/        workshop poster
tests/                unit and integration tests (uv run pytest)
```

More detail: [`README_MULTI_AGENT_DEBATE.md`](README_MULTI_AGENT_DEBATE.md) (debate system),
[`README_TRADING_SIMULATION.md`](README_TRADING_SIMULATION.md) (simulation harness),
[`documentation/pid_guide.md`](documentation/pid_guide.md) (PID controller).

## Limitations

Each run is a single draw, and many small-N configurations are exploratory. The pillar tables and the
0.72 → 0.84 prompt gain come from runs whose CRIT logs were not recovered and rest on author records.
The 210 RQ1 run directories were recovered and checksum-verified, and their per-run table is
released. See the paper's Limitations section.

## Citation

```bibtex
@inproceedings{huang2026reasoningmetrics,
  title     = {Do Reasoning-Quality Metrics Predict Better Decisions? Verifying Multi-Agent Debate Against External Market Outcomes},
  author    = {Huang, Juli and Alrassan, Alanood and Harischandra, Deveen and Wu, Theodore and Skarich, Veljko and Hayes, Matthew},
  booktitle = {Verify-Agents: Who Verifies the Agents? Workshop at NeurIPS},
  year      = {2026}
}
```
