> See the [December 19 results](dec19.md) for current status. The notes below reflect the earlier study.

# CS372 • Decide whether to spend after recovering the prompt versions

The evidence package in cs372research/CS372_210_debate_runs/logging/runs covers 210 decisions. Three local replay tests passed. Those tests cover the saved analysis. They cannot recover the missing logs behind the historical 0.72 to 0.84 comparison. The new paper excludes that comparison from inference. The workshop source at neuripsworkshoppaper.tex line 1216 already describes a GPT-5 rescore. A new judge should add an independent provider.

I counted visible text with o200k_base in the A7 folder (70 decisions). The ordinary prompt and judge files plus CRIT contain 14,889,371 input tokens and 1,221,497 visible response tokens. At [GPT-5 mini rates](https://developers.openai.com/api/docs/models/gpt-5-mini) of $0.25 and $2 per million tokens this works out to $6.16534. That all-mini scenario underprices the configured scorer. The A7 YAML specifies GPT-5 mini for debate and [GPT-5](https://developers.openai.com/api/docs/models/gpt-5) for CRIT. Pricing 12,740,547 input and 1,164,489 output tokens for debate at the mini rate and 2,148,824 input and 57,008 output tokens for CRIT at $1.25/$10 per million gives $8.770225 per 70 decisions. The table uses this mixed-model proxy. The saved inputs include more prompt files than plain text outputs and omit some API overhead and hidden reasoning. New generations may use different lengths. No GPU is needed for hosted calls.

| Study | Proposed unit and comparison | Example cost | Required before a run |
|---|---|---:|---|
| E1 | Base and enriched prompts on 35 scenarios each, matched agent roles and rubric | $8.77 at A7 volume | Recover or reconstruct prompt versions and preserve all outputs. A reconstruction is a new experiment. |
| E2 | One configuration on one independent masked scenario | $0.13 at 1/70 of A7 | Predefine the leakage measure. A single scenario only tests feasibility. A 35-scenario pass would be about $4.39. |
| E3 | Cap alone on 35 scenarios | $4.39 | Match retries and seeds. A fresh full design crossing trigger on/off and cap on/off takes 140 decisions, about $17.54 at the same volume. |
| E4 | Independent provider rescores 490 existing rubric prompts | $17.17 | Confirm external processing permission, remove identifiers and blind the scorer. Validate the parser on development data before freezing the run. |

E4 uses 7,569,810 archived input tokens and 202,919 visible output tokens as a proxy at [Sonnet 5.5 rates](https://www.anthropic.com/claude/sonnet) of $2 and $10 per million. Anthropic tokenization differs. E1–E3 assume an OpenAI key and the original model's availability. Moving them to Claude would change the comparison. E4 needs only an Anthropic key. Start with a small development batch, record actual billed usage and set a hard cap before scaling.

Planning estimates, December 18, 2026. These are not invoices or spending approvals.
