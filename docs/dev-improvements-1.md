# PRIMA development improvements across five phases

## Request pipeline

**Color key** · 🔵 Existing · ⚪ Phase 1 assessment · 🟢 Phase 2 correctness · 🩵 Phase 3 engineering · 🟣 Phase 4 retrieval experiments · 🟠 Phase 5 local changes and experiments.

```mermaid
flowchart TD
    request["Existing · Typed request and profile<br/>Example · What drink did I prefer in June?"] --> state["Existing · Load state and select route"]
    state --> model["Model only<br/>Call the model directly"]
    state --> rag["Simple RAG<br/>Retrieve and pack evidence"]
    state --> full["PRIMA full<br/>Affect, evidence, planning, simulation and uncertainty"]
    state --> ingest["Ingestion only<br/>Encode and index a document"]
    state --> affect["Affect only<br/>Return emotion labels and state"]
    state --> replay["Historical replay<br/>Admit timestamped prior turns"]
    rag --> gen["Existing · Generate and validate answer"]
    model --> gen
    full --> gate{"Existing · Execution decision"}
    gate -->|answer| gen
    gate -->|eligible tools| tool["Existing · Policy-gated action and receipts"]
    gate -->|insufficient evidence or denied action| result["Existing · Shape reply, abstention or action result"]
    gen -.->|when advised| correction["Existing · Bounded correction"]
    correction -.->|regenerate| gen
    correction -.->|seek more evidence where routed| rag
    gen --> result
    tool --> result
    ingest --> result
    affect --> result
    replay --> result
    result --> commit["Existing · Commit state and eligible memory<br/>Enqueue maintenance where routed"]
    p2state["P2 · Owned state and per-session affect history"] -.-> state
    p2retrieval["P2 · Observation cutoff and positive sparse match"] -.-> rag & full
    p2tool["P2 · Cooperative deadlines and preserved receipts"] -.-> tool
    p2commit["P2 · Atomic state and bounded worker recovery"] -.-> commit
    p3work["P3 · Cheaper maintenance and scoped top-k"] -.-> commit & rag
    p4["P4 · Opt-in BM25, reranking, time and raw-span trials"] -.-> rag & full
    p5["P5 · Local provenance and retraction<br/>Opt-in reflection and replay checks"] -.-> gen & commit
    classDef base fill:#DFEBFF,stroke:#2859A8,color:#12294B
    classDef p2 fill:#DEF6E7,stroke:#26714A,color:#123B25
    classDef p3 fill:#D9F4F4,stroke:#206D77,color:#123D43
    classDef p4 fill:#EEE4FF,stroke:#7041A8,color:#342050
    classDef p5 fill:#FFE9CD,stroke:#9C5517,color:#4B2B11
    class request,state,model,rag,full,ingest,affect,replay,gen,gate,tool,result,commit,correction base
    class p2state,p2retrieval,p2tool,p2commit p2
    class p3work p3
    class p4 p4
    class p5 p5
```

- **Question.** Suppose a June message says “I drink peppermint tea” and a July update says “I switched to coffee.” Model-only has no memory evidence. Simple RAG can retrieve the June turn. PRIMA full can check sufficiency before answering. The Phase 4 time fixture adds explicit validity intervals, so a June query selects the earlier preference and a conflicting timeline can yield an abstention. This is an illustrative walkthrough.
- **Tool request.** For a host-authorized plan that reserves a room and sends a confirmation, the Phase 2 executor preserves the reservation receipt if sending fails. If the send times out after dispatch, its outcome is unknown and needs reconciliation. The tool route returns the action result directly.
- **Other routes.** Importing an FAQ returns a memory ID. Classifying “I’m relieved we made it” returns affect output without calling the answer generator. Historical replay admits the dated June message. Factual QA uses the three answer profiles while skipping automatic memory commit. [Canonical routes](../runtime/route_profiles.py)

## Architecture

```mermaid
flowchart LR
    api["Existing · PrimaRuntime<br/>Typed requests and route profiles"] --> bus["Existing · Workflow orchestrator and event bus"]
    bus --> state["Existing · Cognitive and emotional state"]
    bus --> retrieval["Existing · Evidence retrieval and context packing"]
    bus --> execution["Existing · LLM, reflection and tool execution"]
    bus --> maintenance["Existing · Memory admission and maintenance"]
    retrieval --> store["Existing · In-memory or Chroma store<br/>Notes, embeddings and graph"]
    maintenance --> store
    bench["Existing · Benchmark and campaign runners"] --> api
    p1["P1 · Reproduction probes and experiment cards"] -.-> p23
    p2s["P2 · State, event and tool correctness"] -.-> state & bus & execution
    p2m["P2 · Safe index generations, lineage and evidence eligibility"] -.-> store & retrieval
    p23["P3 · Locked installs, CI, clustered metrics and calibration identity"] -.-> bench
    p3m["P3 · Scoped top-k and incremental graph maintenance"] -.-> store & maintenance
    p4["P4 · Opt-in retrieval snapshots and reader harness"] -.-> retrieval & bench
    p5r["P5 · Opt-in replay, utility, calibration and evaluation"] -.-> bench
    p5m["P5 · Local scope, retraction and persistence integration"] -.-> store & bus
    classDef base fill:#DFEBFF,stroke:#2859A8,color:#12294B
    classDef p1 fill:#F0F1F3,stroke:#626C78,color:#202932
    classDef p2 fill:#DEF6E7,stroke:#26714A,color:#123B25
    classDef p3 fill:#D9F4F4,stroke:#206D77,color:#123D43
    classDef p4 fill:#EEE4FF,stroke:#7041A8,color:#342050
    classDef p5 fill:#FFE9CD,stroke:#9C5517,color:#4B2B11
    class api,bus,state,retrieval,execution,maintenance,store,bench base
    class p1 p1
    class p2s,p2m p2
    class p23,p3m p3
    class p4 p4
    class p5r,p5m p5
```

- **Comparison baseline.** The diagrams use the features already present at the common ancestor `4e08719`. `dev` at `ddbbe3b` also includes its own demo CLI and tracing changes. Phase 2 (`6b647be`) and Phase 3 (`03182b7`) are committed on `dev-improvements-1`. Phase 1 is assessment evidence. Phases 4 and 5 include local changes, opt-in runners and archived candidate trees. The Phase 5 reconciliation with `dev` was tested in disposable checkouts. [Phase 1 baseline](codex/dev-improvements-1/phase-1-assessment.md#baseline-and-evidence-custody) · [Phase 5 reconciliation](codex/dev-improvements-1/phase-5-final.md#integration-rehearsal-against-dev)
- **How to read the examples.** Before/after outcomes refer to the documented baseline and candidate controls. Prompt wording is illustrative unless the report records it verbatim. Benchmark figures refer to the named fixtures and splits.

## Phase 1 · Assessment and experiment design

- **Reproduced the correctness issues.** Probes reached the real controllers and reopened stores. For example, an interrupted rebuild left mixed embedding rows visible to a second process, and a corrected two-step tool plan replayed both steps. The phase confirmed 19 findings and narrowed the maintenance finding after confirming the runtime already batches eight admissions.
- **Separated test environment failures from product defects.** The first suite reported 718 passes, 10 failures and two skips. Nine failed cases passed with loopback settings and blank credentials. The fake Kaggle notebook passed in a clean clone because its source guard correctly rejected the dirty checkout. Both signal/resume tests passed in controlled reruns.
- **Established engineering baselines.** For example, Bandit reported 2,808 findings under the local tooling cache and passed with that cache excluded in a diagnostic control. The phase documented dependency reachability, install reproducibility and the gap between a configured CI trigger and an enforced merge check.
- **Specified experiments and promotion criteria.** For example, a lexical candidate must compare against current sparse, random eligible and raw-history controls under a matched evidence budget, then clear independent quality gates. The phase produced reproduction probes, owners and experiment cards. [Assessment](codex/dev-improvements-1/phase-1-assessment.md) · [Runtime cards](codex/dev-improvements-1/runtime-and-measurement.md) · [Memory cards](codex/dev-improvements-1/memory.md) · [Engineering](codex/dev-improvements-1/engineering.md) · [Research](codex/dev-improvements-1/research.md)

## Phase 2 · Runtime and memory correctness

### State, actions and events

- **F09 · Own nested state.** Appending an item to the goals list returned by `load` previously mutated stored state in both managers without a save. Input and output copies now isolate nested goals and metadata.
- **F02 · Publish JSON state atomically.** If replacing the state file fails, both the in-memory view and disk retain the previous committed value. Global and session reset generations reject a stale version-zero snapshot after reset and recreation.
- **F04 · Persist affect history by session.** Interleaving two sessions previously changed a reopened session’s emotional velocity. Each explicit session now resumes its own last 50 history entries. Legacy engine calls retain their separate history behavior.
- **F14 · Validate tool numbers and schema bounds.** A nested infinity is rejected before dispatch. Large native integers are compared without lossy float conversion, and invalid limits are rejected at registration.
- **F05 · Enforce an honest tool deadline.** An unqualified synchronous handler previously ran past a positive deadline. A positive deadline now requires a registered cooperative async handler and a managed event loop for bounded external effects. A timed-out dispatched handler reports unknown completion. Shutdown drains tracked tasks and stops maintenance. `None` or zero preserves the unbounded path.
- **F08 · Preserve executed steps across correction.** The old two-step regression called `one, two, one, two` after step two failed. The corrected workflow retains step one’s success, stops at the first failure, and avoids redispatch after a generic or uncertain failure. Independent executions get separate operation IDs.
- **F06 · Deliver events once per local registration.** Two wrappers sharing a bus produced `A, B, B` in the overlap probe. Each publication now snapshots and invokes its own registrations in order, with the shared error policy.
- **F07 · Recover maintenance failures and event history.** A failed handler plus a broken failure sink previously hid the worker’s death and stranded queued work. Flush now raises the causal failure within a bound. Recovery republishes the retained failure record or notification without rerunning the handler. The JSONL reader repairs a torn final line and still rejects a complete malformed record.

### Memory, graph and retrieval

- **F10 · Make promotion a recoverable move.** A working note and its episodic copy could share one ID after promotion. Chroma now journals the move, verifies the destination, and removes the source. Reopen after an interrupted delete exposes one episodic owner.
- **F12 · Reconcile graph relations by provenance.** A curated relation and a generated keyword overlap between the same notes previously collided. Both can now coexist. Removing the keyword overlap removes only its generated relation. Legacy rows are staged into a versioned graph mirror.
- **F11 · Reuse summaries for unchanged sources.** A second evolution pass previously absorbed an unrelated conversation’s parent or produced a redundant revision. The revised derivation uses eligible parents and a key bound to inputs, policy and summarizer identity. A source edit retires the old revision. Restoring the original input restores its prior revision ID.
- **F03 · Keep query text and identity observation separate.** “What did he prefer?” was observed as “What did What prefer?” in the embedding input. The query path now preserves the original text and leaves ambiguous pronouns unresolved. Alias observations come from their source utterance, so repeating a question cannot change a subsequent write.
- **F01 · Stage and verify embedding generations.** A two-dimensional store could be left mixed by a failed rebuild. A three-dimensional replacement now stages separately, is read back and verified, and is exposed by one manifest switch. A store lock and generation checks fence cooperating stale writers. If staging fails, the old generation remains readable. Rollback rejects intervening writes.
- **F13 · Apply observation cutoffs before candidate limits.** A report entered a historical result before its observation date. Dense, sparse, temporal, graph and the bounded-transcript comparator now apply the inclusive availability cutoff before limiting results. A future appointment already mentioned by the cutoff stays eligible. Its effective date is tracked separately.
- **F20 · Require a real sparse match.** An unrelated note could receive neutral constraint credit, and `on` could match inside `gluon`. Sparse admission now requires positive evidence and uses boundary-aware matching for short tokens, identifiers and date phrases. A zero-overlap query can return zero candidates.
- **E1 · Exercise the public runtime end to end.** A local fake-provider run covered conversation, document admission, state commit, ordered events, a maintenance barrier and a partial two-tool failure. It retained the completed effect and withheld a verified procedure. The final Phase 2 focused run passed 230 tests with two skips. [Phase 2 correctness](codex/dev-improvements-1/phase-2-correctness.md)

## Phase 3 · Benchmark reliability, performance and CI

- **B7 · Make benchmark tests independent of local settings.** Pytest uses loopback defaults and null credentials. The fake Kaggle notebook gets a temporary committed source and still refuses dirty files, wrong commits and mismatched fingerprints. Signal tests pause after the first durable checkpoint, capture child output, clean up on failure and verify exactly one record per case after resume. Windows tests console break and termination separately. Linux tests SIGINT and SIGTERM.
- **F15 · Compare LoCoMo runs by conversation.** Native and campaign reports now share a paired whole-conversation bootstrap with a question-weighted estimate. For example, fifty pairs from a single conversation produce an estimate with the interval marked unavailable. Reports expose matched IDs, exclusions, coverage, all-selected effectiveness and answered-case quality. Legacy F1 and exact-match fields keep their definitions, while official category-aware F1 and structured adversarial abstention have explicit fields.
- **F18 · Bind affect calibration to its inputs.** For example, a calibration file from a different model revision or label order used to load. The new loader verifies an independently pinned artifact, full model revision, ordered labels and development IDs, data bytes and preprocessing. A threshold artifact also binds its probability transform. A failed load leaves the encoder uninitialized on repeated calls. The training CLI fits from frozen ordered logits or probabilities.
- **F16 / E2 · Skip redundant maintenance work.** Identical flags, encodings and salience skip writes. A metadata-only update keeps graph inputs unchanged, so the 1,000-note consolidation probe went from 999,000 overlap comparisons to zero while retaining all 1,000 real decay writes. A changed note reconciles its own graph relations. Full synchronization remains available for repair.
- **F16 / E2 · Apply scope in the top-k query.** If another conversation has the nearest vector, it no longer takes a scoped result slot. Chroma passes eligible IDs to the storage query without fetching all vectors. The in-memory path scores eligible rows. Warm Chroma p95 in the 1,000-note probe fell from 338 ms to 223 ms. Initial graph construction still performs pairwise work.
- **F17 · Remove per-runtime logging handlers.** Three disposed runtimes previously left three open handlers. The module logger now uses application logging configuration. The supplied log path still controls the maintenance failure file.
- **F19 / B10 · Run CI across branch bases.** A push to `dev-improvements-1` now schedules Linux quality checks, Windows smoke and workflow security checks. Workflows use read-only tokens, pinned actions and failure logs while preserving the failing exit code. Bandit scans first-party Git roots, so installing tools under `.codex_deps` no longer changes the reported source findings. The published Phase 3 push passed all three jobs. Enforced required-check rules were still absent in the recorded branch checks.
- **B10 · Lock dependencies and keep audits visible.** A fresh Python 3.14.7 Windows or Ubuntu install can verify the platform wheel hashes. The Linux lock pins the CPU Torch wheel and the scheduled audit checks its upstream version separately. The Chroma scan reports four unique advisories covered by scoped, time-limited exceptions for embedded stores.
- **B10 · Guard high-risk branches and workflow changes.** A state-machine test compares save, reset, failed publication and reopen to a dictionary model. A drop below the critical branch floors fails CI. Workflow linting and redacted introduced-commit secret scanning have distinct checks. A seeded dummy credential triggered the scanner while its value stayed redacted. The Phase 3 deterministic suite passed 790 tests on each platform with two skips.
- **R14 · Freeze evaluation inputs and expose costs.** The protocol binds source, data, partitions, model, prompt, scorer and resource caps. It separates build, maintenance barrier, retrieval and generation timing. For example, a report can show the last retrieval stage and provider retries while marking unmeasured worker CPU unavailable. A structured judge fixture scored 40/40 constructed claim–source pairs, and an injected false support judgment appeared in the confusion counts. Action fixtures grade measured end state alongside the reported result. [Phase 3 engineering](codex/dev-improvements-1/phase-3-engineering.md) · [Frozen protocol](codex/dev-improvements-1/phase-3-protocol.json)

## Phase 4 · Retrieval and evidence experiments

- **E3 · Add opt-in indexed BM25.** An inverted index serves exact case-folded words, identifiers, dates and negation from eligible raw turns, with stable ties and zero-overlap rejection. In the exact-term fixture it ranked all five positive sources first and returned zero unrelated candidates. In LoCoMo development, recall@5 was 38.10% versus 5.59% for current sparse on 91 annotated answerable questions. The full ladder also ran no-memory, seeded random, recent-turn and budgeted full-history controls. The indexed lane earned exploratory validation.
- **E3 · Compare build-inclusive cost.** BM25S reproduced all 116 first-pass rankings and the same recall. Its warm lookup was faster, but lookup plus amortized rebuild cost was 13–27% higher. The trial kept the repository index and added no dependency.
- **E4 · Compare learned dense and hybrid retrieval.** With the same candidate depth, raw turns and token budget, MiniLM and Qwen3-Embedding dense recall@5 were 23.26% and 14.84%. Qwen’s warm p95 was about 45–47 times MiniLM’s. Indexed BM25 beat both indexed hybrids in this run. The earlier GPT-OSS hidden-state mean versus last-token pooling comparison produced executable plans and deterministic checks, with live measurements unresolved.
- **E5 · Rerank the same candidate IDs.** On the fixed MiniLM hybrid pool, original order, lexical reorder and MiniLM cross-encoder reached 34.98%, 37.18% and 33.42% recall@5. The lexical gain fell below the +3-point gate and the cross-encoder missed both recall and latency gates. On the archived pure-BM25 pool, lexical reordering instead lowered recall@5 from 38.10% to 34.25%. These tests separate ranking from finding new candidates.
- **E6 · Compare bounded graph rankings.** The graph trial holds the pool fixed and compares graph off, degree and bounded PageRank. For the 24 two-hop cases, the full gold set reached the top five in 1, 0 and 1 cases respectively. The matched PageRank run hit its bounds and reverted to the original order, so the tested graph reorderings stayed experimental.
- **E7 · Separate when evidence was observed from when it was true.** “What did I drink in June?” can return the June preference after a July update. A later-observed statement stays out of an earlier as-of view. Explicit date spans must match the source, and conflicting or unresolved effective dates can cause abstention. Receipts, direct statements, derived beliefs and unsupported claims carry distinct roles. Corrections and retractions invalidate dependent views. The annotated fixture rose from 8/14 with eligible recency to 14/14 with effective-time rules.
- **E8 · Recover exact detail from raw spans.** A navigation summary may say “reservation code provided.” Expanding its verified link can restore the literal code with speaker, turn and offset. A source edit or retraction invalidates the link. Neighbor windows, structural spans, expansion and full history each recovered 6/6 exact details, versus 0/6 for a single anchored turn or fixed summary. Expansion saved only 2.5% versus neighboring windows with the Qwen tokenizer, below the 20% margin.
- **Reader harness · Pin the model, evidence and budget.** The Qwen3.8 27B plans replay the same six cases and candidates with and without same-pool Qwen reranking. For example, offline packing kept every candidate position in all 115 nonempty pools within the 1,024-token evidence cap on the broader development selection. The packaged runner verifies a smoke receipt, pinned model digest, GPU residency and budgets before live calls. CPU cache staging finished. The named T4 smoke was canceled with no inference artifacts. The earlier GPT-OSS reader remains archived.
- **Independent intake and conditional variants.** The holdout handoff pins opaque case IDs, history hashes and source families with separate gold custody. For example, renaming an exposed conversation cannot make it independent. BM25 recovered gold turns in 17 cases missed by both dense models, which cleared a screen for a future sparse or multivector trial. Richer graph and late-chunking experiments still lack the required independently diagnosed residual failures. The default runtime retrieval and active store generation continue to use the existing configuration. [Phase 4 retrieval](codex/dev-improvements-1/phase-4-retrieval.md)

## Phase 5 · Learning experiments and integration

### Experiments and evaluation

- **E9 · Compare reflection on fixed evidence.** The opt-in runner pairs identical evidence, prompt, schema and seed with reflection off and on, then joins blinded independent judgments. A malformed scripted response can regenerate under the same inputs. A factual error with an in-scope citation emitted no production correction advice. An authored authority rule fixed two cases and harmed one even as confidence increased. In a separate probe the execution gate continued in all 144 rows, and high current affect suppressed downstream reflection triggers in the pre-admitted reflection control. These controls leave live net benefit unmeasured.
- **E9 · Qualify validation, final release and judging.** The validation adapter refuses later or foreign turns and a reference-answer field in the prompt packet. The run retains failed attempts in its denominator and requires complete blind grades. The final handoff pins one selected configuration after passing live validation, holds final gold separately and refuses release reuse even after a partial run. The two judge packets reverse the order of the same 40 claim–source pairs and classify support, contradiction, unrelated evidence and wrong attribution. Synthetic packets exercised the checks. Real independent grades are pending.
- **E10 · Bind procedures to verified replay.** An opt-in contract pins the scope, family, prerequisite version, receipt IDs, up to three operations, expected end state and failure conditions. A stale, closed, retracted or unknown case produced no action in the authored fixture. The checked contract passed five of five cases versus four for no memory, zero for episodic recall and one for plain procedure recall. A replay that misses its postcondition remains a hypothesis. Verified outcomes are bound to the contract fingerprint.
- **E10 · Check ancestry and guard against stale actions.** Changing a procedure’s source parent now requires fresh replay. Operations and receipt IDs must be typed sequences, so a bare string cannot become a list of one-character operations. In the airline simulator, a plain procedure returned success on an already-canceled reservation and doubled the ledger entries. The replay contract and a simple status guard each withheld the stale call and preserved the ledger.
- **E10/E11 · Score exact measured state.** Python equality previously let Boolean `true` satisfy an integer postcondition of `1`. The scorer now checks JSON types. Replay compares with the frozen contract, so a sandbox that mutates the caller’s expected state cannot turn its own wrong result into a verified replay.
- **E11 · Log exposure before ranking by utility.** A two-note policy records which candidates were shown, their selection probability and independently measured outcomes. On the authored complementary-pair fixture, both necessary notes rose after feedback and an unknown family fell back to static order. In the airline replay, transferring retail scores and directly verifying ambiguous state both made 8/8 correct reports with four state reads. The tie left parent-credit propagation gated. Reports distinguish first, final and ever solved from performance on a fresh task.
- **E12 · Compare clean and perturbed trajectories.** In 40 perturbed synthetic trajectories, Phase 1 and Phase 3 each retrieved the foreign source 40 times. The combined candidate retrieved it zero times, retained the current preference and completed the allowlisted action. All three branches blocked the unauthorized fake action. On the combined persistent runs, all 80 trajectories withdrew the root, summary and affected graph links, including interrupted deletion followed by reopen and reconciliation.
- **E13 · Diagnose calibration and label-set tradeoffs.** The classical baseline and pinned RoBERTa used disjoint fit, threshold and diagnostic groups after excluding 43 train/dev text overlaps. For RoBERTa, temperature reduced Brier from 0.022823 to 0.022771, below the 0.01 gate. Tuned thresholds improved aggregate macro F1 but harmed nine labels. Tuned SetFit scored 0.1461 macro F1 versus 0.5070 for the strongest threshold control. A five-label rule had 7.8% pooled omission, with date-stratum intervals extending past 10%. Vote-target fitting improved divided-rater cases and worsened unanimous ones. The tested variants stayed experimental.
- **E14 · Rehearse bounded config search and rollback.** Grid and seeded random schedules evaluate fixed candidates under the same limits. The scripted run completed 48 attempts and restored the lexical baseline byte for byte after selecting a hybrid config. It admitted zero validation candidates without independent outcome evidence. Reflective optimization remains conditional on a measured deficit after these simple searches.
- **E15 · Distinguish a correct description from a successful action.** The LongMemEval-V2 scorer accepted the historical answer in all ten synthetic traces, while five reached the correct current end state. In τ² retail and airline, an identical error receipt could occur before or after cancellation. Transcript-only scoring could misclassify either outcome. The measured-state scorer agreed with all 40 retail and 16 airline trajectories. This supports local simulator scoring. The independent fixed-reader comparison remains open.
- **Holdout custody and R13 recovery boundary.** A synthetic 100-group inventory produced a reproducible 60/20/20 split and rejected shared families and renamed exposed histories. PersonaMem source mapping and overlap screening produced a steward review packet, with zero real split assignments. Shared LongMemEval-S sessions also need grouping before a split. Replay identity and the queue operate within a process. An unconfirmed external effect after process loss still needs reconciliation. A durable execution ledger remains conditional on a named consumer and replay requirement. [Phase 5 decisions and partitions](codex/dev-improvements-1/phase-5-final.md#source-and-partitions)

### Runtime changes and tested local integration

- **Trusted provenance and scope.** A document that claims a tool role or a successful receipt now enters as `document_ingestion`, with its claimed authority fields stripped. Workflow-created procedures require distinct successful typed receipts and receive the host’s conversation scope. If a procedure was learned in session A, session B’s scoped query returns zero results for it. Legacy conversation and session tags are respected, and dated replay and Hotpot source metadata retain their normalized provenance.
- **Immediate source retraction.** Phase 3 could delete a source while its derived summary remained searchable until reconciliation. The local fix withdraws affected semantic revisions and generated graph links before removing the root. A wrong-type delete preserves the root and summary, and a corrected preference rooted elsewhere remains retrievable.
- **Shared atomic file replacement.** On Windows, transient replacement errors 5 or 32 now retry against the already-written temporary file for state and synchronous JSON/JSONL benchmark artifacts. A persistent error raises and preserves the previous snapshot. For example, an interrupted artifact replacement can leave the prior JSONL checkpoint usable for resume.
- **Reconcile demo persistence with generation-based storage.** The local integration preserved active counts, idempotent shutdown and opt-in retrieval tracing alongside the candidate’s scope rules. Simply taking the candidate side of every conflict previously broke demo shutdown and reset. Taking the `dev` side broke creation of a manifest with the required embedding fingerprint.
- **Reset active and legacy memory together.** After the reset publishes an empty generation, a fresh process opens an empty session, refuses rollback and can finish retiring the old generations after an interruption. The graph migration marker survives so a legacy row cannot reappear. An unrelated collection survives, and the reset store can reopen under a different embedding width.
- **Validate Chroma embeddings and recover Windows rollback.** The integrated validator accepts tiny float32 cosine normalization differences after checking shape and exact row contents, then stores the verified readback digest. The Windows candidate checkpoints fresh collections before readback. If a legacy warm rollback hits the native reader error, the sole-client recovery reopens the client once under the lock and checks both digests again. A competing client can still leave the operation blocked, with the manifest preserved.
- **Decouple tests from optional demo dependencies.** The integration fixtures now specify the model explicitly, and real Langfuse SDK tests run when the optional SDK is installed. For example, the default lock-only Linux run skips those SDK cases while still exercising core persistence and the other checks.
- **Verify the combined tree and expose the scale limit.** The documented `e4c4acd` tree passed 1,176 Windows tests and 1,174 Linux tests, with six and eight skips respectively, and the critical coverage floors passed. The separate frozen source with the sole-client rollback repair passed 1,186 Windows and 1,184 Linux tests. Two 10,000-note sparse in-memory repeats built zero edges and still made 49,995,000 overlap comparisons each. The third repeat hit the wall-time cap. These are local candidate results. Hosted verification of the combined changes, live Qwen replay and independent held-out promotion remain open. [Corrections](codex/dev-improvements-1/phase-5-final.md#corrections-compatibility-and-rollback) · [Integration evidence](codex/dev-improvements-1/phase-5-final.md#integration-evidence-and-completion-gates) · [Scale probe](codex/dev-improvements-1/phase-5-final.md#sparse-maintenance-at-10000-notes)
