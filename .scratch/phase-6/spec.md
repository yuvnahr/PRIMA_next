# Phase 6 follow-up backlog

These tickets describe improvements for `dev-improvements-1` based on the pinned comparison. Keep each minimal case as a regression fixture and draw a fresh final set for any future promotion decision.

1. [Accept structured provider usage](issues/01-handle-nested-provider-usage.md). A telemetry conversion error discards otherwise valid hosted answers.
2. [Dispatch available tools and verify the result](issues/02-require-a-dispatch-for-action-success.md). The native runtime reported success with zero dispatches and an unchanged simulator in every permitted scored case.
3. [Commit explicit memory updates](issues/03-commit-explicit-memory-updates.md). Discarded updates led to stale answers, and all five restart families lost the fact before reopening.
4. [Reduce stateless prompt cost](issues/04-trim-stateless-conversation-prompts.md). A one-line arithmetic request used more than 2,000 candidate prompt tokens.

- [Phase 6 runbook](../../docs/dev-improvements-1-phase-5-5-and-phase-6.md)
- [Reproduction and scoring](../../benchmarks/phase6/README.md)
- [Phase 6 report](../../docs/codex/dev-improvements-1/phase-6/REPORT.md)
