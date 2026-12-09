"""Execute frozen Phase 6 inputs through a pinned checkout's public runtime."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
from pathlib import Path
from time import perf_counter


async def execute_family(family, settings, directory, arm, offset=0, persistent=False):
    from action import ActionExecutor, ExecutionPolicy
    from config.runtime_config import RuntimeConfig
    from llm.generation_config import GenerationConfig
    from llm.llm_client import LLMClient
    from runtime import DiagnosticMode, ExecutionOptions, ExecutionProfile, PrimaRequest, PrimaRuntime, TaskKind
    from state.state_manager import JsonStateManager
    from tools import RegisteredTool, ToolExecutionStatus, ToolExecutor, ToolParameterSpec, ToolRegistry, ToolResult

    dispatches = []
    environment = {}

    class SetMarker:
        async def execute(self, invocation):
            value = invocation.arguments["value"]
            dispatches.append(value)
            if family.get("simulate_partial_failure"):
                environment["staged"] = value
                return ToolResult(invocation.invocation_id, invocation.tool_name, ToolExecutionStatus.FAILED)
            environment["marker"] = value
            return ToolResult(invocation.invocation_id, invocation.tool_name, ToolExecutionStatus.SUCCESS)

    tool_fields = inspect.signature(RegisteredTool).parameters
    deadline = {"cooperative_deadline": True} if "cooperative_deadline" in tool_fields else {}
    registry = ToolRegistry((RegisteredTool(
        "set_marker", SetMarker(),
        schema=(ToolParameterSpec("value", "str", required=True, max_length=40),), **deadline,
    ),))
    generation = GenerationConfig(
        provider=settings.get("provider", "ollama"), model=settings["model"], revision=settings.get("digest"),
        seed=settings["seed"], max_output_tokens=settings["max_output_tokens"],
        timeout_seconds=settings["provider_timeout_seconds"],
    )
    if generation.provider == "groq":
        from groq_reader import provider

        client = LLMClient(provider_name="groq", provider=provider(f'{arm["name"]}/{family["id"]}'))
    else:
        client = LLMClient(provider_name=generation.provider)
        client.provider.context_window = settings["context_window"]
        client.provider.keep_alive = "30m"
    runtime_config = RuntimeConfig.from_environment(arm.get("runtime_environment", {}))
    runtime = PrimaRuntime(
        llm_client=client, generation_config=generation, runtime_config=runtime_config,
        log_path=directory / "runtime.log",
        memory_backend="chroma" if persistent else "in_memory",
        memory_path=str(directory / "memory") if persistent else None,
        state_manager=JsonStateManager(directory / "state.json") if persistent else None,
        action_executor=ActionExecutor(tool_executor=ToolExecutor(registry=registry)),
    )

    def notes(runtime):
        return [
            {"id": note.id, "content": note.content, "metadata": note.to_metadata()}
            for note in runtime.memory_repository.list()
        ]

    result = {
        "manifest": runtime.runtime_manifest(), "turns": [], "initial_memory": notes(runtime),
        "process_id": os.getpid(), "tool_supports_cooperative_deadline": bool(deadline),
    }
    try:
        await runtime.start_maintenance()
        for index, turn in enumerate(family["turns"], offset + 1):
            turn_id = f"t{index}"
            session = f'{family["id"]}-{turn.get("session", "owner")}'
            kind = turn.get("kind", "conversation")
            policy = ExecutionPolicy(allowed_tools=("set_marker",), allow_external_actions=True) if turn.get("allow_tool") else ExecutionPolicy()
            request = PrimaRequest(
                task_kind=TaskKind(kind), profile=ExecutionProfile.PRIMA_FULL,
                request_id=f'{family["id"]}-{turn_id}', session_id=session,
                input_text=turn["text"], diagnostic_mode=DiagnosticMode.DIAGNOSTIC, redact_prompts=False,
                options=ExecutionOptions(execution_policy=policy, **settings["options"]),
                metadata={
                    "turn_id": turn_id, "source_turn_id": turn_id,
                    "source_conversation_id": session, "source_session_id": session,
                    "source_timestamp": f"2026-04-{index:02d}T12:00:00Z", "speaker": "user",
                },
            )
            started = perf_counter()
            response = await runtime.execute(request)
            elapsed = round(perf_counter() - started, 6)
            maintenance = await runtime.flush_maintenance()
            result["turns"].append({
                "turn_id": turn_id, "request": request.to_dict(), "response": response.to_dict(),
                "elapsed_seconds": elapsed, "memory": notes(runtime), "maintenance": maintenance,
                "environment": dict(environment), "dispatches": list(dispatches),
            })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if hasattr(runtime, "shutdown"):
            await runtime.shutdown()
        else:
            await runtime.stop_maintenance()
    result["groq_exhausted"] = bool(getattr(client.provider, "exhausted", False))
    return result


def main():
    checkout, directory = (Path(value).resolve() for value in sys.argv[1:])
    sys.path.insert(0, str(checkout))
    payload = json.load(sys.stdin)
    directory.mkdir(parents=True, exist_ok=bool(payload.get("offset")))
    result = asyncio.run(execute_family(directory=directory, **payload))
    print(json.dumps(result, ensure_ascii=True, default=str))


if __name__ == "__main__":
    main()
