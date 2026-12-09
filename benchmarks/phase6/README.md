# Phase 6 branch comparison

The shared runner calls `PrimaRuntime.execute` in detached, clean checkouts. It records request and response bodies, route and component diagnostics, evidence IDs, note snapshots, action dispatches, and usage. Each family and arm gets a fresh store. The scored runner reuses loaded branch code for in-memory families and checks that each family starts with empty memory. Restart cases use the same Chroma and JSON state files across two separate Python processes. Tool cases use an in-process fake marker with no external side effects.

The primary arms are the exact `dev` and `dev-improvements-1` tips. The archived Phase 5.5 repair is a third arm. The separate admission ablation changes one runtime setting on that same archived commit and uses the historical replay route where it applies. The fixed-plan action probe bypasses native planning and checks whether the action executor can enforce permission and record a partial failure.

## Run

The campaign artifacts live under `docs/codex/dev-improvements-1/phase-6/`. Use the same Python environment for all arms. Set up the checkout paths and exact commits in `benchmarks/phase6/run.py` before freezing. The archived checkout is located through the Phase 5.5 isolation receipt. The Phase 6 Git bundle can restore that commit in a clone which already has its recorded prerequisite.

```powershell
$base = 'docs/codex/dev-improvements-1/phase-6'
venv/Scripts/python.exe -m benchmarks.phase6.run freeze-groq "$base/pilot-new" --endpoint http://127.0.0.1:11434
venv/Scripts/python.exe -m benchmarks.phase6.run run "$base/pilot-new"
venv/Scripts/python.exe -m benchmarks.phase6.run freeze-scored "$base/scored-new" --pilot "$base/pilot-new"
venv/Scripts/python.exe -m benchmarks.phase6.run run "$base/scored-new"
venv/Scripts/python.exe -m benchmarks.phase6.run freeze-admission "$base/admission-new" --pilot "$base/pilot-new"
venv/Scripts/python.exe -m benchmarks.phase6.run run "$base/admission-new"
```

The hosted reader is `openai/gpt-oss-20b` using the configured Groq credential. The transport passes scalar usage to all pinned runtimes and records the provider's authoritative total separately. The allocation database covers the entire campaign, including pilot and ablations. It reserves tokens before each HTTP request and reconciles them against the API's reported total. An unsettled request retains its reservation. When headroom reaches 14,000 tokens, new families use local Ollama `qwen3.5:4b`. An in-flight token refusal archives the affected hosted trial and reruns every arm of that family on Ollama. The runner verifies the fallback model digest.

The first run writes frozen inputs, rubrics, source pins and provider settings. Each finished trial publishes an atomic receipt. Rerunning with the same plan resumes from the receipts. Use fresh output directories for independent replications.

## Grade

```powershell
venv/Scripts/python.exe -m benchmarks.phase6.score blind "$base/scored-new"
venv/Scripts/python.exe -m benchmarks.phase6.score freeze-grades "$base/scored-new" --review "$base/scored-new/review.json"
venv/Scripts/python.exe -m benchmarks.phase6.score aggregate "$base/scored-new"
```

Share `blind-packets.json` with graders. It contains frozen source passages, questions, rubrics and anonymous outputs. The separate identity key is revealed by the aggregate command after `frozen-scores.json` is written. The scoring seal covers the raw trials, anonymous packets, identity key and frozen inputs. Submit a review object with `grader`, `agreement`, and `votes` fields. Include an `id`, anonymous `label`, boolean `correct`, and evidence-based `reason` for each candidate with `answer_auto` set to null. Repeat ambiguous judgments with the order reversed in a separate Codex context. Keep the original votes and adjudication record.

The aggregate includes every selected family in the success denominator. The confidence interval resamples family-level paired differences. Models and categories are also reported individually.

Run the targeted checks with `venv/Scripts/python.exe -m pytest -q tests/test_phase6_benchmark.py`.
