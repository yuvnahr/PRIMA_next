# Accept structured provider usage without losing valid answers

Status: ready-for-agent

## Minimal conversation

Ask “What is 17 multiplied by 6? Give just the integer.” Have the hosted provider return a successful answer and include scalar token counts alongside a nested usage detail object.

## Expected and observed

The runtime should return `102` and record the scalar token totals. The `dev` tip returned `102` and reported 2,427 tokens. The `dev-improvements-1` tip returned a failed response with an empty answer and an `int()` conversion error. The hosted provider reported completed requests independently.

## Cause and acceptance

Confidence is high. `workflow/answer_generation.py` on `0953637` casts every field in `response.usage` to an integer. `dev` filters to supported nonnegative integer counters before aggregating. Preserve valid completions for OpenAI-compatible responses with nested or unfamiliar usage fields. Verify the ordinary conversation and structured factual-answer routes with a simulated provider response containing both kinds of usage fields.

- [Baseline receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-budgeted/raw/dev/d15d780b274f.json)
- [Candidate receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-budgeted/raw/dev-improvements-1/d15d780b274f.json)
