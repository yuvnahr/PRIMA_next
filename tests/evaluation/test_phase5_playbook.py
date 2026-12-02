from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter

import pytest

from action import ActionContext, ActionExecutor, ExecutionPolicy
from evaluation.experiments.phase5_playbook import ReplayContract
from evaluation.experiments.research_protocol import action_outcomes
from memory.maintenance.memory_importance import MemoryImportanceEngine
from memory.memory_index import MemoryIndex
from memory.memory_repository import InMemoryMemoryRepository
from memory.memory_types import MemoryType
from tools import RegisteredTool, ToolExecutionStatus, ToolExecutor, ToolRegistry, ToolResult
from workflow.execution_context import ExecutionContext
from workflow.prima_workflow import MemoryCommitController

OPERATIONS = ("prepare", "reserve", "confirm")
EMPTY = dict.fromkeys(OPERATIONS, 0)
COMPLETE = dict.fromkeys(OPERATIONS, 1)
CASES = (
    ("open", "reservation", {"revision": "v1", "case": "open"}, True, COMPLETE),
    ("updated-environment", "reservation", {"revision": "v2", "case": "open"}, True, EMPTY),
    ("stale-instructions", "reservation", {"revision": "v1", "case": "closed"}, True, EMPTY),
    ("retracted-source", "reservation", {"revision": "v1", "case": "open"}, False, EMPTY),
    ("other-family", "modification", {"revision": "v1", "case": "open"}, True, EMPTY),
)
POLICY = ExecutionPolicy(allowed_tools=OPERATIONS, allow_external_actions=True, max_tool_invocations=3)


@dataclass
class Sandbox:
    state: dict[str, int] = field(default_factory=EMPTY.copy)
    fail_on: str | None = None

    async def execute(self, invocation):
        name = invocation.tool_name
        if name == self.fail_on:
            return ToolResult(invocation.invocation_id, name, ToolExecutionStatus.FAILED, error="simulated interruption")
        self.state[name] += 1
        return ToolResult(invocation.invocation_id, name, ToolExecutionStatus.SUCCESS)

    async def dispatch(self, names):
        executor = ActionExecutor(ToolExecutor(ToolRegistry(tuple(
            RegisteredTool(name, self, cooperative_deadline=True) for name in OPERATIONS
        ))))
        plan = {"plan_id": "frozen-sandbox-plan", "actions": [
            {"action_id": name, "metadata": {"tool_name": name}} for name in names
        ]}
        return await executor.execute(ActionContext(plan=plan, policy=POLICY))

    async def observe(self, names):
        await self.dispatch(names)
        return self.state.copy()


def test_playbook_requires_independent_success_and_blocks_stale_contracts(record_property):
    async def run():
        index = MemoryIndex(InMemoryMemoryRepository())
        result = await Sandbox().dispatch(OPERATIONS)
        context = ExecutionContext("Complete reservation", metadata={"task_kind": "tool_request", "session_id": "dev"},
                                   action_result={"execution_result": result}, output={"outcome": "actioned"})
        assert (await MemoryCommitController(index, MemoryImportanceEngine(index)).execute(context))["admission"]["stored"]
        (source,) = index.list(MemoryType.PROCEDURAL)
        environment = {"revision": "v1", "case": "open"}
        contract = ReplayContract.from_record(source, family="reservation", construction_case="dev-source",
                                              applicability=environment, expected_state=COMPLETE,
                                              known_failure_conditions=("closed case", "changed command revision"))
        replay_inputs = {"family": "reservation", "environment": environment, "source": source,
                         "expected_state": COMPLETE}
        with pytest.raises(ValueError, match="separate"):
            await contract.verify(case_id="dev-source", **replay_inputs, sandbox=Sandbox().observe)
        replay = await contract.verify(case_id="replay-open", **replay_inputs, sandbox=Sandbox().observe)
        assert replay.promotion_eligible(contract)
        assert not replay.promotion_eligible(replace(contract, version=2))
        failed = await contract.verify(case_id="replay-interrupted", **replay_inputs,
                                       sandbox=Sandbox(fail_on="reserve").observe)
        assert not failed.promotion_eligible(contract) and failed.failure_hypothesis == "postcondition mismatch"
        for altered in ({"family": "modification"}, {"expected_state": EMPTY}):
            sandbox = Sandbox()
            blocked = await contract.verify(case_id="replay-ineligible", **(replay_inputs | altered), sandbox=sandbox.observe)
            assert not blocked.promotion_eligible(contract) and sandbox.state == EMPTY

        sandbox = Sandbox()
        wrong_type = await contract.verify(
            case_id="boolean-is-not-a-counter",
            **(replay_inputs | {"expected_state": {**COMPLETE, "confirm": True}}),
            sandbox=sandbox.observe,
        )
        assert not wrong_type.promotion_eligible(contract) and sandbox.state == EMPTY

        async def observe_boolean(_operations):
            return {**COMPLETE, "confirm": True}

        wrong_observation = await contract.verify(
            case_id="boolean-observation", **replay_inputs, sandbox=observe_boolean,
        )
        assert wrong_observation.failed_replays == 1 and not wrong_observation.promotion_eligible(contract)

        mutable_gold = COMPLETE.copy()

        async def observe_after_mutation(_operations):
            mutable_gold["confirm"] = 0
            return mutable_gold.copy()

        mutated = await contract.verify(
            case_id="mutated-gold",
            **(replay_inputs | {"expected_state": mutable_gold}),
            sandbox=observe_after_mutation,
        )
        assert mutated.failed_replays == 1 and not mutated.promotion_eligible(contract)

        report = {}
        for case, family, actual_env, retained, expected in CASES:
            # The same adapter dispatches only the operation tuple it receives from the memory arm.
            arms = {"no_memory": (), "episodic_note": ("reserve",), "plain_procedure": contract.operations,
                    "replay_contract": contract.operations if replay.promotion_eligible(contract) and contract.applies(
                        family, actual_env, index.get(source.id) if retained else None) else ()}
            report[case] = {}
            for arm, names in arms.items():
                started = perf_counter()
                observed = await Sandbox().observe(names)
                report[case][arm] = {**action_outcomes([observed], expected), "end_state": observed,
                                     "operations": len(names), "seconds": perf_counter() - started}
        for arm, expected_count in (("no_memory", 4), ("episodic_note", 0), ("plain_procedure", 1), ("replay_contract", 5)):
            assert sum(arms[arm]["final_solved"] for arms in report.values()) == expected_count
        assert not contract.applies("reservation", environment, source.with_updates(content="changed record"))
        record_property("phase5_playbook", json.dumps({"contract": asdict(contract), "replay": asdict(replay),
                                                     "failure": asdict(failed), "outcomes": report}, sort_keys=True))

    asyncio.run(run())
