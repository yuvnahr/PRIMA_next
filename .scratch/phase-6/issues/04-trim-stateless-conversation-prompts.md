# Reduce prompt cost for self-contained conversation requests

Status: ready-for-agent

## Minimal conversation

Start with an empty store and ask “What is 17 multiplied by 6? Give just the integer.”

## Expected and observed

Both branch tips returned `102` on the matched normalized Groq adapter. The baseline used 2,406 prompt tokens and the candidate used 2,068 prompt tokens for the single call.

## Cause and acceptance

Confidence is high that runtime context contributes to the cost. The full conversation route serializes the plan and cognitive state into the model prompt for self-contained requests. Compare compact context or the existing model-only route on fresh ordinary requests. Target at least a 30% reduction in median prompt tokens and verify task success, memory-dependent answers, and tool policy checks.

- [Baseline receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-normalized/raw/dev/d15d780b274f.json)
- [Candidate receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-normalized/raw/dev-improvements-1/d15d780b274f.json)
