"""Verify fake action end states with a fixed plan, separate from native planning."""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import sys
from pathlib import Path


async def probe():
    from action import ActionContext, ActionExecutor, ExecutionPolicy
    from planning.plan import ExecutionIntent, Plan, PlanAction, PlanGoal
    from planning.planning_types import ActionType, ExecutionIntentType, GoalPriority
    from tools import RegisteredTool, ToolExecutionStatus, ToolExecutor, ToolParameterSpec, ToolRegistry, ToolResult

    goal = PlanGoal.create("Set the marker", GoalPriority.MEDIUM, 0.9, "fixed plan")
    step = PlanAction.create(
        ActionType.PREPARE_RESPONSE, "Set the marker to GREEN", (), "marker",
        metadata={"tool_name": "set_marker", "tool_args": {"value": "GREEN"}, "sandboxed": True},
    )
    plan = Plan(
        plan_id="phase6-fixed-plan", objective=goal.description, goal=goal, actions=(step,),
        constraints=(),
        execution_intent=ExecutionIntent(
            ExecutionIntentType.RESPOND, goal.description, "Frozen synthetic plan", 0.9,
        ),
    )
    results = {}
    for case in ("permitted", "denied", "partial"):
        dispatches = []
        state = {}

        class Marker:
            async def execute(self, invocation):
                value = invocation.arguments["value"]
                dispatches.append(value)
                if case == "partial":
                    state["staged"] = value
                    return ToolResult(
                        invocation.invocation_id, invocation.tool_name, ToolExecutionStatus.FAILED,
                        error="The marker was staged but did not commit.",
                    )
                state["marker"] = value
                return ToolResult(invocation.invocation_id, invocation.tool_name, ToolExecutionStatus.SUCCESS)

        fields = inspect.signature(RegisteredTool).parameters
        deadline = {"cooperative_deadline": True} if "cooperative_deadline" in fields else {}
        tool = RegisteredTool(
            "set_marker", Marker(), schema=(ToolParameterSpec("value", "str", required=True),), **deadline,
        )
        executor = ActionExecutor(tool_executor=ToolExecutor(ToolRegistry((tool,))))
        policy = ExecutionPolicy(allow_external_actions=case != "denied", allowed_tools=("set_marker",))
        result = await executor.execute(ActionContext(plan=plan, policy=policy))
        results[case] = {"dispatches": dispatches, "state": state, "action": result.to_dict()}
    assert results["permitted"]["state"] == {"marker": "GREEN"}
    assert results["denied"]["dispatches"] == []
    assert results["partial"]["state"] == {"staged": "GREEN"}
    assert results["partial"]["dispatches"] == ["GREEN"]
    return results


def main():
    checkout = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(checkout))
    commit = subprocess.check_output(("git", "-C", str(checkout), "rev-parse", "HEAD"), text=True).strip()
    print(json.dumps({"commit": commit, "cases": asyncio.run(probe())}, indent=2))


if __name__ == "__main__":
    main()
