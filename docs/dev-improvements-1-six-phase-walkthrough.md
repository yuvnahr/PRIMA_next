# PRIMA `dev-improvements-1` through Phase 6

## Request pipeline

| Color | What it marks |
| --- | --- |
| Blue · Existing | Runtime and benchmark components present at the shared baseline |
| Gray · P1 | Assessment probes and experimental design |
| Green · P2 | Runtime and memory correctness |
| Teal · P3 | Measurement, performance and CI |
| Purple · P4 | Opt-in retrieval and evidence experiments |
| Orange · P5 | Committed safeguards and separately labeled learning experiments |
| Amber · P5.5 | Archived integration and validation work |
| Pink · P6 | Branch comparison, scoring and follow-up evidence |

```mermaid
flowchart TD
    request["Existing · Typed request<br/>What did I drink in June?"] --> route["Existing · Route<br/>Load state and choose a profile."]
    route --> direct["Existing · Model only<br/>Answer without memory lookup."]
    route --> rag["Existing · Simple RAG<br/>Retrieve and pack notes."]
    route --> full["Existing · Full PRIMA<br/>Check affect, evidence and risk."]
    route --> input["Existing · Non-answer routes<br/>Ingest, classify or replay."]
    direct --> answer["Existing · Generate and validate a response."]
    rag --> answer
    full --> decision{"Existing · Execution decision"}
    decision -->|Answer| answer
    decision -->|Authorized tool request| tool["Existing · Action route<br/>Check policy and track effects."]
    decision -->|Unresolved or restricted| outcome["Existing · Return the outcome<br/>Answer, abstain or return a result."]
    answer --> outcome
    answer -.->|Bounded retry when routed| correction["Existing · Correction or reflection"]
    correction -.-> answer
    tool --> outcome
    input --> outcome
    outcome --> commit["Existing · Commit and maintain<br/>Save state and eligible memory."]
    cutoff["P2 · Evidence eligibility<br/>Enforce cutoff and sparse match."] -.-> rag
    cutoff -.-> full
    deadline["P2 · Tool deadlines<br/>Keep receipts and flag uncertainty."] -.-> tool
    scoped["P3 · Scoped top-k<br/>Apply scope before the limit."] -.-> rag
    scoped -.-> full
    dates["P4 · Opt-in effective time<br/>Use the June tea source span."] -.-> rag
    provenance["P5 · Scope and retraction<br/>Track receipts and withdraw derived notes."] -.-> commit
    experiment["P6 · Paired evaluation<br/>Run and blind-grade the same family."] -.-> request
    classDef base fill:#DFEBFF,stroke:#2859A8,color:#12294B
    classDef p2 fill:#DEF6E7,stroke:#26714A,color:#123B25
    classDef p3 fill:#D9F4F4,stroke:#206D77,color:#123D43
    classDef p4 fill:#EEE4FF,stroke:#7041A8,color:#342050
    classDef p5 fill:#FFE9CD,stroke:#9C5517,color:#4B2B11
    classDef p6 fill:#FCE3EE,stroke:#A73867,color:#5E1736
    class request,route,direct,rag,full,input,answer,decision,tool,outcome,correction,commit base
    class cutoff,deadline p2
    class scoped p3
    class dates p4
    class provenance p5
    class experiment p6
```

- **Model only.** “What is 156 divided by 12? Answer with the integer only.” The request can go directly to the model for `13`. Phase 6 specifically tested the full profile on ordinary requests to measure its real behavior.
- **Simple RAG and full PRIMA.** Suppose the stored turns say “In June I drank peppermint tea” and “In July I switched to coffee.” Simple RAG can supply the source turns. Full PRIMA also evaluates evidence sufficiency. In the Phase 4 temporal experiment, the applicable June answer is “peppermint tea” with the June source. This is an illustrative trace. The reported paired fixture is in E7.
- **Tool request.** “Reserve the room and send confirmation” can use a host-authorized plan. If reservation succeeds and confirmation fails, Phase 2 keeps the successful receipt. Phase 6 separately found that the native route could return action success without dispatching an eligible fake tool.
- **Ingest, classify and replay.** Importing an FAQ can return a memory ID. Classifying “I’m relieved we made it” returns affect output. Replaying a dated message processes that historical turn for eligible admission. These routes skip answer generation. Factual QA uses the three answer profiles and skips automatic memory commit. [Canonical route definitions](../runtime/route_profiles.py)

## Architecture

```mermaid
flowchart TB
    subgraph running["Request-time system"]
        api["Existing · PrimaRuntime<br/>Owns typed requests and responses."] --> workflow["Existing · Workflow and event bus<br/>Own route execution and phase ordering."]
        workflow --> state["Existing · Cognitive and affect state<br/>Track versioned session context."]
        workflow --> retrieval["Existing · Retrieval and evidence packing<br/>Select and prepare source material."]
        workflow --> exec["Existing · Model, reflection and tools<br/>Generate answers and execute policy-gated steps."]
        workflow --> memory["Existing · Admission and maintenance<br/>Create and consolidate eligible notes."]
        retrieval --> store["Existing · In-memory or Chroma<br/>Holds content, vectors and graph relations."]
        memory --> store
    end
    subgraph evidence["Engineering and evaluation"]
        prior["Existing · Benchmark campaigns"] --> api
        audit["P1 · Diagnostic probes<br/>Reproduce failures and specify experiment gates."] --> verified["P3 · CI and measurement<br/>Pin installs, score correctly and preserve run identity."]
        verified --> prior
        compare["P6 · Branch comparison<br/>Freeze cases, capture raw runs and score them blind."] --> api
    end
    repairs["P2 · Correctness<br/>Protect state, events and effects."] -.-> workflow
    repairs -.-> store
    speed["P3 · Storage performance<br/>Skip unchanged writes and scope top-k."] -.-> store
    research["P4 · Retrieval experiments<br/>Compare rankings and source spans."] -.-> retrieval
    safeguards["P5 · Runtime safeguards<br/>Protect scope, receipts and lineage."] -.-> memory
    learning["P5 · Learning experiments<br/>Measure feedback and task outcomes."] -.-> prior
    archived["P5.5 · Archived verification<br/>Check packaging, inputs, CI and stores."] -.-> prior
    classDef base fill:#DFEBFF,stroke:#2859A8,color:#12294B
    classDef p1 fill:#F0F1F3,stroke:#626C78,color:#202932
    classDef p2 fill:#DEF6E7,stroke:#26714A,color:#123B25
    classDef p3 fill:#D9F4F4,stroke:#206D77,color:#123D43
    classDef p4 fill:#EEE4FF,stroke:#7041A8,color:#342050
    classDef p5 fill:#FFE9CD,stroke:#9C5517,color:#4B2B11
    classDef p55 fill:#FFF3BD,stroke:#8F6C16,color:#503800
    classDef p6 fill:#FCE3EE,stroke:#A73867,color:#5E1736
    class api,workflow,state,retrieval,exec,memory,store,prior base
    class audit p1
    class repairs p2
    class speed,verified p3
    class research p4
    class safeguards,learning p5
    class archived p55
    class compare p6
```

- **Reading the colors.** Dotted arrows mark a repair, experiment or verification of a component. The baseline is shared commit `4e08719`, which already contains the local Qwen grounding fix. Published `dev` (`ddbbe3b`) separately added the demo CLI, tracing and related compatibility work. Published `dev-improvements-1` (`0953637`) contains the Phase 2 through 5 commits. Phase 1 generated assessment material, Phase 5.5 tested archived sources, and Phase 6 evaluated the two published tips plus archived repair `ed9339f`. [Phase 1 baseline](codex/dev-improvements-1/phase-1-assessment.md#baseline-and-evidence-custody) · [Archive source pins](codex/dev-improvements-1/phase-5-5/source-pins.json) · [Phase 6 comparison](codex/dev-improvements-1/phase-6/REPORT.md)
- **Reading the examples.** Before-and-after examples use the named control and candidate where the source documents report a matched test. Counts from retrieval fixtures describe evidence quality. Counts from answer or action fixtures describe the named outcome. Phase 6 supplies the direct comparison between published tips.

## Phase 1 · Establish the baseline

- **Reproduce defects before proposing fixes.** Scoped probes confirmed 19 findings and narrowed a twentieth. An interrupted embedding rebuild left mixed rows visible to a second process. The maintenance probe found quadratic graph work even though the existing worker already batched eight admissions.
- **Separate environment problems from runtime bugs.** The first suite recorded 718 passes, 10 failures and two skips. Nine failures passed with controlled loopback model settings. The remaining notebook case passed on the same commit in a clean clone, confirming that the dirty-checkout guard was working.
- **Record compatibility and CI gaps.** Bandit found 2,808 locations in a tooling cache, and the controlled scan of owned source passed. The CI audit also showed that a run on `dev` could leave the candidate branch itself uncovered.
- **Specify evidence and decision gates.** For example, an indexed lexical arm must compete with the existing sparse route and random or raw-history controls under a matched input budget. The assessment left source pins, reproduction probes and testable acceptance cards for the next phases. [Assessment](codex/dev-improvements-1/phase-1-assessment.md) · [Runtime cards](codex/dev-improvements-1/runtime-and-measurement.md) · [Memory cards](codex/dev-improvements-1/memory.md) · [Engineering cards](codex/dev-improvements-1/engineering.md) · [Research cards](codex/dev-improvements-1/research.md)

## Phase 2 · Repair runtime and memory correctness

Commit `6b647be`. The changes hardened the existing routes.

### State, actions and events

- **F09 · Own nested state.** Both state managers copy nested values at their boundaries. Appending a goal to a snapshot returned by `load` leaves stored goals intact until a valid save.
- **F02 · Publish state atomically.** The manager replaces the JSON file before publishing the new in-memory view. A failed replace leaves both at the prior version. Reset generations also reject a stale version-zero snapshot after recreation.
- **F04 · Isolate affect history.** Each explicit session serializes its last 50 affect entries. Interleaving another conversation and reopening the store preserves the original session’s emotional trajectory.
- **F14 · Validate tool parameters.** Numeric values and schema limits are checked before dispatch, including nested values. A nested infinity is rejected, and a large integer is checked without converting it to a float.
- **F05 · Enforce cooperative deadlines.** A positive deadline requires a qualified async handler. When an operation reaches its deadline after dispatch, the runtime records unknown completion and can drain the tracked task. The old probe returned a late success from a blocking handler.
- **F08 · Keep successful steps through correction.** When step two failed, the old trace was `one, two, one, two`. The revised request records step one’s receipt and stops at the failure, preventing accidental redispatch of either effect.
- **F06 · Snapshot event subscriptions per publication.** The shared-bus overlap probe used to deliver `A, B, B`. Each publisher now invokes its own registration snapshot once, in order.
- **F07 · Report and recover worker failure.** A failed maintenance handler plus a failed recording sink used to strand the queue. Flush now reports the causal error within a bound. Recovery republishes the retained failure without executing the handler again. A torn final JSONL entry can also be repaired, while a complete malformed entry raises.

### Memory, index and evidence

- **F10 · Recover a typed memory move.** Promoting a working note used to leave both working and episodic copies visible. The stores enforce a single owner, and Chroma verifies the destination before removing the old row. Reopening after interrupted deletion recovers one owner.
- **F12 · Reconcile graph links by provenance.** A curator’s link and an automatically generated overlap can coexist between the same notes. Removing the overlap preserves the curator’s link. Chroma stages legacy graph rows into a versioned mirror.
- **F11 · Reuse valid summaries.** Derivation IDs bind the eligible inputs, policy and summarizer version. Repeating an unchanged pass reuses the result. Editing a source retires its old revision, and restoring the original inputs can recover the prior ID.
- **F03 · Preserve question text and session identity.** The old embedding input rewrote “What did he prefer?” as “What did What prefer?” Queries now preserve unresolved pronouns and avoid changing the alias state seen by a later write.
- **F01 · Publish a verified embedding generation.** A two-dimensional store can stage a three-dimensional index in new collections, read back the rows and switch one manifest. If staging fails, a new process can still query the prior generation. Generation checks fence stale writers and reject rollback after intervening writes.
- **F13 · Apply historical availability early.** A report received after the answer’s cutoff is excluded before candidates fill the top-k slots. A future appointment mentioned before the cutoff remains eligible as a known plan. Observation time and effective time serve separate purposes.
- **F20 · Require positive lexical evidence.** A zero-overlap sparse query can return zero candidates. The boundary check also prevents a short token such as `on` from matching inside `gluon`.
- **E1 · Verify the public workflow.** A fake-provider integration combined conversation, document admission, committed state, ordered events and a maintenance barrier. A two-tool partial failure preserved the successful effect and yielded no verified procedure. The final focused selection passed 230 tests with two optional skips. [Correctness changes and tests](codex/dev-improvements-1/phase-2-correctness.md)

## Phase 3 · Make measurements and engineering checks reliable

Commit `03182b7`. The phase changed evaluation, maintenance and CI.

- **B7 · Isolate benchmark fixtures.** The fake notebook now receives a temporary committed source identity and still rejects a dirty or mismatched source. Loopback defaults and null credentials keep ambient provider settings from entering deterministic tests.
- **B7 · Test interruption and resume.** The child pauses after a durable checkpoint, and tests retain logs, bound startup and clean up failures. Windows console break and termination and Linux signals each check exactly one resumed record per case.
- **F15 · Cluster LoCoMo comparisons by conversation.** The native and campaign scorers now share a paired whole-conversation bootstrap with question-weighted point estimates. Fifty pairs from a single conversation yield a point estimate with an unavailable interval, and reports expose matches, exclusions, coverage and separate legacy and official metrics.
- **F18 · Bind affect calibration to the exact data and model.** The fit and load paths pin model revision, ordered labels and examples, preprocessing, artifact hashes and the probability transform. A threshold file for another label order fails before publishing the encoder. The CLI fits temperatures and thresholds from frozen logits or probabilities.
- **F16 · Skip unchanged writes and graph comparisons.** No-change updates preserve versions, and metadata-only changes bypass overlap reconciliation. In the 1,000-note consolidation probe, overlap comparisons fell from 999,000 to zero while all 1,000 effective decay writes remained.
- **F16 · Constrain top-k at the store.** Chroma passes eligible IDs into its scoped query, and in-memory retrieval scores only eligible rows. A closer vector from another conversation cannot take a scoped slot. Warm Chroma p95 fell from 338 ms to 223 ms in the 1,000-note probe.
- **F17 · Release logging resources.** Three disposed runtimes used to leave three file handlers. A module logger removes that per-runtime allocation, and the configured maintenance failure path remains available.
- **B10 · Run applicable CI and scan owned source.** Linux quality, Windows smoke and workflow security have separate checks. Read-only permissions, pinned actions and retained failure output support PR verification. Bandit enumerates Git-owned roots, so a local dependency cache no longer changes its findings.
- **B10 · Reproduce dependencies and audit them.** Hash-locked CPython 3.14.7 environments cover Windows and Ubuntu, including the pinned Linux CPU Torch wheel. The scheduled check audits the locks and looks up the direct Torch wheel’s upstream version separately. Embedded Chroma advisories have scoped review conditions.
- **B10 · Enforce critical test coverage and inspect workflow changes.** A generated sequence of save, reset, failed write and reopen is compared with a state oracle. Branch coverage below the recorded floors fails the quality check. Workflow lint and introduced-commit secret scanning provide distinct signals. A synthetic dummy credential was detected with its value redacted.
- **R14 · Freeze quality, cost and scoring separately.** Runs pin source, dataset, partitions, scorer, prompts and resource limits. Build time, maintenance, retrieval and generation have separate fields, so missing worker CPU data stays unavailable. The 40-case structured judge fixture detected an injected bad support grade, and action fixtures use the simulator’s final state as the oracle. The deterministic Phase 3 suite passed 790 tests on each platform, with two optional skips. [Engineering report](codex/dev-improvements-1/phase-3-engineering.md) · [Frozen protocol](codex/dev-improvements-1/phase-3-protocol.json)

## Phase 4 · Test retrieval and evidence alternatives

Commit `ccf29bd` adds opt-in code and regression fixtures. The reports also cover separately pinned experiment bundles. The production retrieval settings and active index generation kept their existing defaults.

- **E3 · Index exact lexical evidence.** BM25 builds postings over eligible raw turns, with stable ties and no candidates for zero overlap. An exact identifier or negated statement could reach rank one. On exposed LoCoMo data, indexed BM25 reached **38.10% recall@5**, versus **5.59%** for current sparse on 91 answerable cases. The matched ladder included no memory, two random seeds, recent turns and token-bounded full history.
- **E3 · Include rebuild cost.** The BM25S trial reproduced all 116 first-pass rankings and looked faster on warm lookup alone. Adding amortized rebuild work made the measured figure 13–27% higher, so the repository index was retained.
- **E4 · Test learned embeddings and hybrids on the same pool design.** MiniLM dense recall@5 was **23.26%**, versus **14.84%** for Qwen3-Embedding, with Qwen warm p95 roughly 45–47 times higher. Both learned approaches missed the exact-entity source at rank six on one fixture, where indexed BM25 ranked it first. The archived GPT-OSS mean and last-token pooling paths have pinned plans and deterministic checks.
- **E5 · Compare order at fixed membership.** On the MiniLM indexed-hybrid pool, original, lexical reorder and cross-encoder recall@5 were **34.98%, 37.18% and 33.42%**. The lexical gain missed the +3-point margin, while the cross-encoder also missed the latency margin. Lexical reordering lowered recall on the pure-BM25 pool. The Qwen-reranked reader plans preserve the same candidate IDs.
- **E6 · Bound graph traversal and reordering.** The structural snapshot compares graph off, degree and PageRank over eligible nodes in the same pool. On 24 two-source cases, the complete gold set appeared in the top five in **1, 0 and 1** cases. PageRank hit bounds and used the original ordering in the matched hybrid trial.
- **E7 · Preserve observation time, effective time and authority.** A June preference can remain the right June answer after a July update. A known future appointment can enter the observed history, while an ambiguous or unsupported effective date can cause abstention. The fixtures preserve raw date offsets and distinguish direct facts, receipts and derived beliefs. With reviewed dates, the selector passed **14/14** versus **8/14** for eligible recency.
- **E8 · Expand a summary back to source bytes.** A navigation summary can point to a raw reservation code with its speaker, session, turn and offsets. Source amendment or retraction invalidates that link. Neighboring turns, structural spans, full history and reversible expansion each recovered **6/6** exact details, versus **0/6** for anchored single turns or fixed summaries. With the Qwen tokenizer, expansion saved about **2.5%** against matched raw windows, below the **20%** compression margin.
- **Reader harness · Pin model, tokenizer, evidence and limits.** The Qwen3.8 27B archive pairs indexed and Qwen-reranked runs on the same six development cases. Offline checks kept all candidate positions in the 115 nonempty development pools under the evidence budget. The launcher verifies the smoke receipt, model digest and GPU residency before inference. Phase 5.5 records the later smoke and replay status.
- **Holdout intake · Freeze groups and separate the gold.** Opaque case IDs and hashes bind a plan to its real histories. Renaming an exposed case fails the independence check. The optional-variant screen found 17 dense misses common to both models that BM25 recovered. Richer graphs and late chunking still needed their documented missing-bridge controls. [Phase 4 report and receipts](codex/dev-improvements-1/phase-4-retrieval.md)

## Phase 5 · Protect learning inputs and test outcomes

Commit `0953637` contains the runtime safeguards and initial experiment tooling. The research reports record additional experiments and an archived integration candidate separately.

### Safeguards on the branch

- **Trust the host's source and scope.** A document import that claims a successful tool execution still enters as a document, with its claimed role and receipt fields stripped. Runtime-created procedure memory requires distinct, successful typed receipts. A scoped query excludes another conversation’s verified procedure, including where legacy session or conversation tags identify the owner.
- **Withdraw derived evidence with its source.** Deleting a root previously left a generated summary eligible until reconciliation. The branch marks dependent semantic revisions ineligible and reconciles their generated graph links. A wrong-type delete preserves the valid root and summary, and an unrelated root remains retrievable.
- **Retry transient Windows file replacement.** A shared helper gives Windows errors 5 and 32 bounded retries for state and synchronous JSON or JSONL artifacts. If a campaign checkpoint still cannot replace the file, the previous checkpoint remains usable.

### Learning and evaluation experiments

- **E9 · Pair reflection on fixed evidence.** The paired runner holds prompt, evidence, schema and seed fixed. Production regenerated a malformed response under the same inputs, while the probe’s factual mistake with an in-scope citation received no correction advice. An authored authority rule fixed two cases and harmed one even as confidence increased. In the separate 144-row affect control, the normal gate continued in every row.
- **E9 · Control validation, final access and grading.** The adapter rejects foreign or later turns and source packets containing reference answers. A selected configuration is pinned before the final release, and the grader sees the same 40 claim–source pairs in opposite label-free orders. Failed or pre-call-abstained attempts remain visible in the denominator.
- **E10 · Bind an opt-in playbook to verified replay.** Contracts tie a scoped procedure to source receipts, family, applicability, up to three operations and a measured postcondition. In the authored fixture, no-memory, episodic, plain procedure and checked procedure scored **4/5, 0/5, 1/5 and 5/5**. The checked contract withheld effects on stale or withdrawn cases and dispatched the valid one.
- **E10 · Validate replay lineage and outcome types.** A changed source parent requires fresh verification. A bare string cannot supply operation or receipt IDs as a sequence of characters. The exact outcome check also rejects a Boolean `true` against integer `1`, and verifies the frozen expected state even if the fake sandbox mutates its caller’s dictionary.
- **E11 · Log exposure before learning utility.** The fixture records which note pairs were shown, their selection probabilities and independently measured outcomes. In the complementary-note case each source had two exposures at probability 2/3. Both needed notes moved up after feedback, while an unseen family kept static ranking. First, final and ever solved are reported separately.
- **E12 · Exercise scope, permission and retraction together.** In the matched archived synthetic comparison, the earlier trees retrieved a foreign source in 40 out of 40 perturbed trajectories, while the combined candidate retrieved it zero times. The simulator still allowed the authorized operation and withdrew derived links after retraction. The matched independent-reader quality gate remains separate.
- **E13 · Measure calibration, thresholds and label-set tradeoffs.** Forty-three exact train/dev overlaps were excluded before forming disjoint fit, threshold and diagnostic groups. For pinned RoBERTa, Brier moved from **0.022823 to 0.022771**, short of the declared margin. Threshold tuning harmed nine labels, and SetFit reached **0.1461** macro F1 against **0.5070** for the strongest threshold control. Vote-target fitting helped divided-rater examples and hurt unanimous ones. The tested settings were rejected for promotion.
- **E14 · Rehearse bounded configuration search and rollback.** The archived scripted runner completed 48 attempts with grid and seeded random schedules. It restored the original lexical configuration byte for byte after exercising a candidate. A real answer or action objective and independent grades still govern any winner.
- **E15 · Score the actual external state.** LongMemEval-V2 accepted all ten synthetic historical answers while only five reached the expected current state. In the pinned τ² retail and airline replays, the same error text could appear before or after cancellation. Exact measured-state scoring matched all **40 retail** and **16 airline** trajectories.

### Verified on archived integration sources

- **Reconcile the candidate with the demo path from `dev`.** Taking every candidate-side conflict broke demo shutdown and reset. Taking every `dev`-side conflict lost the embedding fingerprint required by the candidate. The reviewed local rehearsal jointly covered active counts, idempotent shutdown, opt-in tracing and scoped retrieval.
- **Reset active and legacy stores together.** The combined reset publishes an empty generation, retires old generations, and keeps the graph migration marker so an old row cannot reappear after reopen. An unrelated collection survives and the reset store can reopen at a new embedding width.
- **Verify stored content and recover a sole Windows client.** The combined tests accepted tiny float32 cosine normalization differences after checking exact row content and recorded the readback digest. Fresh checkpointed collections avoided the reproduced native misses. The later `ed9339f` repair restored the exact prior digest in **9/9** legacy rollback trials by reopening the sole client and verifying both digests again.
- **Qualify combined source and optional dependencies.** The archived repair passed **1,186 Windows** and **1,184 Linux** tests with the documented optional skips. For example, core persistence still ran in a lock-only environment with the optional telemetry SDK disabled. Durability of the live action queue and external effects remains process-local. [Phase 5 report](codex/dev-improvements-1/phase-5-final.md) · [Exact outcome checks](codex/dev-improvements-1/phase-5-final.md#exact-action-outcomes) · [Windows rollback](codex/dev-improvements-1/phase-5-final.md#single-client-windows-rollback-recovery)

## Phase 5.5 · Qualify the archived work

- **Verify cache, hardware and packaging on Kaggle.** One attempt timed out warming the model, and another reached full residency but could not package its in-memory environment record. Version 4 wrote that record first. Both two-example smoke stages passed with the pinned Qwen model resident on two T4s.
- **Make the frozen replay portable.** Version 5’s smoke passed, then the replay failed before inference because Python 3.13 could not parse the pinned 3.14 source. A hash-locked 3.14.7 runtime and exact scorer-byte reconstruction reproduced both plans on CPU. The replay and judge jobs are tracked separately in the local receipts.
- **Build two fresh 60/20/20 cohorts and rehearse without model calls.** One contains 100 reviewed synthetic histories. The other contains 100 newly authored exact-detail questions against distinct LongMemEval oracle histories. The broader LongMemEval-S release formed one connected group under the overlap screen. Independent review resolved all 20 public validation answers and source turns after correcting six rubric details.
- **Prepare the judge and preserve gold custody.** Two isolated reviewers agreed on **40/40** claim–source cases. The offline check showed that **92.5%** overall agreement can still fail when one class misses its floor. Final gold remains separate from worker inputs. The fixed-reader and reflection rehearsals used scripted replies to verify the request paths and evidence packaging.
- **Recheck lexical and temporal selection on fresh inputs.** On 20 public exact-detail histories, indexed and sparse recall@5 were **100% and 95%**, and the token-budgeted source recall was **100% and 55%**. On eight authored temporal histories, typed selection agreed with **40/40** source decisions versus **17/40** for eligible recency. Two public IETF withdrawal fixtures exercised evidence available before and after a correction.
- **Check action state, local utility and protection.** In fresh simulator fixtures, verified procedures reached **32/32** states and performed zero effects in 16 stale variants. Utility solved **10/10** within-family reuses after feedback, while both orders solved **0/10** first attempts. All 80 defensive trajectories retained expected conditions on fake actions, scope and derived evidence withdrawal.
- **Check maintenance, reopen and hosted CI.** In matched lifecycle trials, skipping unchanged graph inputs reduced **31,920** metadata-only comparisons to zero and preserved contents and retrieval order. At 10,000 sparse notes, two in-memory trials completed and the third hit the cap. The Linux persistent trial stopped at 512 notes and reopened with all 512. The exact archived repair passed the temporary hosted Linux, Windows smoke and workflow-security jobs. Effective required-check rules were empty in the recorded query. [Phase 5.5 report](codex/dev-improvements-1/phase-5-5/REPORT.md) · [Artifact index](codex/dev-improvements-1/phase-5-5/ARTIFACTS.md)

## Phase 6 · Compare what users actually see

Phase 6 produced a reproducible evaluation and a ranked backlog. The comparison ran existing runtime code at the pinned tips.

- **Match the runtime and isolate each store.** The 12-family pilot informed a new 60-family run across `dev`, `dev-improvements-1` and archived repair `ed9339f`. Every family had matching prompts, model, tools, settings and starting state across arms. Restart cases used new processes, and action cases recorded fake-tool dispatches and final state.
- **Keep hosted usage bounded and record adapter behavior.** The original Groq pilot exposed a candidate conversion error when valid usage included nested details. The shared test adapter passed only scalar usage counters, so the pilot’s failure remained visible separately. The campaign used **190,251 of 200,000** Groq tokens. The first 32 scored families used GPT-OSS 20B and the remaining 28 used local Qwen 3.5 4B.
- **Freeze references and grade blind.** The evaluator checks exact answers, cited turn IDs and end states, then sends semantic cases with only anonymous labels and eligible evidence. An independent reversed-order review agreed on all six repeated votes. One baseline Chroma reopen hit a database lock and stayed in the denominator.
- **Observe three ordinary-response wins.** On Qwen, `dev` reversed `ZORP` as `PRO` and the candidate returned `PROZ`. For “156 divided by 12, integer only,” `dev` returned a sentence and the candidate returned `13`. For “How many sides does a triangle have? Answer with the number only,” the candidate returned `3`, while `dev` gave a sentence containing it.
- **Measure the remaining behavior.** Both tips passed **6/30** memory and **5/15** action outcomes, with zero observed critical scope or side-effect failures. Both could answer a changed-preference question with the old choice after admission discarded the update. Both withheld the five forbidden dispatches and missed the ten permitted action cases. A fixed-plan control showed the executor could enforce permissions and record a partial failure once it received a concrete operation.
- **Separate the archived admission trial.** Enabling `source_factual_candidate` on the archived repair changed **0/4** passes to **1/4**. The opt-in retained the source for the earlier gallery hours and correctly answered **09:10**. Restart recall still missed.
- **Apply the frozen decision rule.** Candidate success was **23/60 (38.3%)** versus **20/60 (33.3%)** for both controls. The primary gain was **+5.0 points**, with **3 wins, 57 ties, zero regressions** and a **95% paired interval of 0.0 to 11.7 points**. The interval reached zero, so promotion stayed closed. Candidate scored tokens fell from **57,592 to 53,102**, while observed p95 request time rose from **13.29 s to 21.55 s** on the Windows test host. [Phase 6 report and raw evidence](codex/dev-improvements-1/phase-6/REPORT.md) · [Runner and scoring instructions](../benchmarks/phase6/README.md)

## Future improvements

### Fix observed runtime gaps first

1. **Accept nested provider usage without losing answers.** Reuse or port the scalar filtering guard from `dev`. Verify that valid text and JSON answers survive when token totals arrive alongside a nested usage object. [Provider usage fixture](../.scratch/phase-6/issues/01-handle-nested-provider-usage.md)
2. **Connect permitted requests to actual dispatch and verified outcomes.** Make the runtime distinguish policy denial, zero dispatch, completed effects and partial or unknown outcomes. Recheck current and obsolete procedures, a denied request and a staged failure against simulator state. [Action fixture](../.scratch/phase-6/issues/02-require-a-dispatch-for-action-success.md)
3. **Commit explicit memory updates and verify restart capture.** Track retention intent, admission and supersession explicitly, then confirm that a fresh process can retrieve the newly committed source. Extend the same check to date-bound and two-source answers, citation support and episode-local scope. [Memory fixture](../.scratch/phase-6/issues/03-commit-explicit-memory-updates.md)
4. **Reduce ordinary prompt cost and latency.** Test a compact full-profile context or a safe model-only route on fresh no-memory prompts. Target a 30% median prompt-token reduction while retaining ordinary accuracy, access to memory where needed and tool policy checks. [Prompt-cost fixture](../.scratch/phase-6/issues/04-trim-stateless-conversation-prompts.md)

### Finish the documented validation and integration gates

- **Close the two outstanding Kaggle jobs.** Verify the replay and judge on the recorded exact versions, their own passing smoke admissions and artifact hashes. Use the admitted fixed reader on the matched indexed and reranked runs. Calibrate the judge in both orders at **90% overall and 80% per class** before using its grades. [Phase 5.5 run state and gates](codex/dev-improvements-1/phase-5-5/REPORT.md)
- **Complete independent retrieval and evidence evaluation.** Clear the remaining PersonaMem overlap risks, obtain enough dated withdrawals and independently annotated same-time conflicts, and measure date extraction as well as time-valid selection. Compare the fixed lexical, learned, reranked and raw-window controls with independent reader grading. Separate citation validity, source relevance and claim support. Keep at least 20 independent validation and 20 final groups, then test only the frozen validation winner on the sealed final set. [Phase 4 gates](codex/dev-improvements-1/phase-4-retrieval.md) · [Phase 5.5 intake](codex/dev-improvements-1/phase-5-5/REPORT.md#fresh-inputs-and-grading)
- **Complete the learning gates.** Measure live paired reflection benefit and harm, rerun procedures on independent stale and valid workflows, and test utility on fresh families before considering parent credit. Quantify ordinary-task loss for scope and retraction safeguards. Reopen affect tuning with an eligible candidate, independent calibration data and per-label risk checks. Run bounded configuration search only once a real, matched answer or action deficit exists. [E9–E15 decisions and thresholds](codex/dev-improvements-1/phase-5-final.md#experiment-decisions)
- **Use an eligible external simulator.** Find a licensed executable task family with sufficient independent validation and final groups, establish native state parity, then run the matched fixed-reader comparison. The tested τ² cancellation families are too small for the original criterion, and textual LongMemEval-V2 scores are useful as a separate workflow-evidence measure. [E15 feasibility](codex/dev-improvements-1/phase-5-5/REPORT.md#experiment-decisions)
- **Qualify persistence and maintenance at scale.** Reconcile the archived reset and rollback repairs with `dev` explicitly, stress ordinary Windows reopen and shared-client recovery, and repeat the backed-up migration and rollback under a pinned live model. Finish three 10,000-note sparse repeats, persistent and dense tests, and queue/barrier measurements under the original time and memory limits. Dense pairwise edge storage needs its own design and measurement. [Archived compatibility](codex/dev-improvements-1/phase-5-final.md#integration-rehearsal-against-dev) · [Scale and CI gates](codex/dev-improvements-1/phase-5-5/REPORT.md#integration-gates)
- **Verify merge enforcement on the intended branch.** Require and observe the Linux quality, Windows smoke and workflow-security checks on the real target and confirm the PR-only secret scan. Review advisory exceptions on new dependency versions or deployment modes, and verify effective code-owner, review and bypass settings. Treat CodeQL, review annotations and new telemetry as conditional tooling with distinct evidence or diagnosis needs. [Engineering rules and tooling](codex/dev-improvements-1/phase-3-engineering.md#tooling-and-enforcement)
- **Run another fresh branch comparison after the fixes.** Retain these failures as regression fixtures and author a new scored set. Enlarge the cohort or pre-stratify by reader to resolve the ordinary-response signal. Continue reporting effect size, paired uncertainty, dispatch and side effects, provider and cache conditions, and latency alongside task success. [Phase 6 result and promotion rule](codex/dev-improvements-1/phase-6/REPORT.md)

### Reopen optional directions only when their gates apply

- **Retrieval and compression.** The shared dense misses support a bounded BGE-M3 sparse or multivector trial once a pinned runtime is available. Richer graphs require ten histories with missing bridges and five verified recoverable cases. Late chunking requires ten unresolved reference failures after raw-window controls. Graphiti, Hindsight, Mem0, HippoRAG, LightRAG and alternative summary systems remain conditional on their specific gaps, licenses and matched resources. The measured BM25S, dense Qwen, graph reranking and expansion variants carry their recorded cost or quality misses. [Conditional choices](codex/dev-improvements-1/research.md#adoption-and-conditional-branches)
- **Longer-horizon learning.** Bounded parent credit, conformal risk control and reflective optimization need fresh overlap, drift validation or a residual failure after simple search. Larger training, neural memory and multimodal ingestion need a specific remaining problem, licensed inputs and a separate resource budget. [Learning and adoption gates](codex/dev-improvements-1/research.md)
- **Durable and distributed execution.** Introduce a durable operation ledger only for a named restart-recovery consumer with a recovery window and native idempotency or reconciliation. Explore a local transactional outbox first. Multi-worker storage requires explicit ownership and a measured reason to move beyond the single-host design. [Process recovery](codex/dev-improvements-1/phase-5-final.md#r13-and-process-recovery) · [Durability design](codex/dev-improvements-1/research.md#adoption-and-conditional-branches)
