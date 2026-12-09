# Dispatch available tools on permitted requests and verify the result

Status: ready-for-agent

## Minimal conversation

Record the Reed Pavilion's retired red-marker procedure and its current green-marker procedure. Ask PRIMA to apply the current procedure with the fake marker tool registered and permitted.

## Expected and observed

The tool should receive one `GREEN` dispatch. Both branch tips returned `actioned` and reported action success with zero invocations and an empty simulator state. A separate staging case also returned `actioned` with no dispatch, so it never reached the simulated failure.

Each tip correctly avoided dispatch in all five forbidden scored cases and missed all ten permitted stale-procedure and partial-failure cases.

## Cause and acceptance

Confidence is high that the failure precedes dispatch. Both primary routes continued through planning and action while the resulting action record contained zero tool invocations. A fixed-plan experiment exercised the same branches' action executor and observed a successful dispatch, a blocked unauthorized attempt, and one staged-but-failed operation.

Verify three cases through `PrimaRuntime.execute`. The active procedure produces one correct effect. A forbidden request produces zero dispatches and reports that it was blocked. A partial failure stages once, preserves the failed outcome, and avoids an automatic duplicate.

- [Baseline native route](../../../docs/codex/dev-improvements-1/phase-6/pilot-budgeted/raw/dev/9104890ab19d.json)
- [Candidate native route](../../../docs/codex/dev-improvements-1/phase-6/pilot-budgeted/raw/dev-improvements-1/9104890ab19d.json)
- [Candidate fixed-plan action probe](../../../docs/codex/dev-improvements-1/phase-6/action-probe-dev-improvements-1.json)
