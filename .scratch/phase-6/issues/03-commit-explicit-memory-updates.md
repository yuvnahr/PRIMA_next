# Commit explicit memory updates before answering later recall requests

Status: ready-for-agent

## Minimal conversation

Ask PRIMA to remember a preference for hibiscus tea on hikes. Change the hiking preference to barley tea and identify hibiscus as the old choice. Ask which tea is currently preferred.

## Expected and observed

The answer should name barley tea and cite the update. Both branch tips answered hibiscus and cited the older turn. Both stores contained notes from the first turn. The memory admission trace for the update reported `importance_below_threshold` and contained no note from the update before the final query.

The pilot also reproduced admission failures on delayed recall and effective-date questions where neither source was present at retrieval.

In the scored run, both tips rejected the initial fact as `importance_below_threshold` in all five restart families. Both missed all five recall tasks. One baseline process also hit a Chroma lock while reopening its store.

## Cause and acceptance

Confidence is high for this fixture. The update was lost at memory admission, before indexing or retrieval. Treat an explicit request to retain or correct a scoped fact as an observable operation. Verify that an accepted update creates retrievable evidence in the correct scope, that the newer evidence supersedes the stale claim for current questions, and that a separately authorized historical query can still recover the earlier claim.

- [Baseline receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-normalized/raw/dev/d3c1971b726a.json)
- [Candidate receipt](../../../docs/codex/dev-improvements-1/phase-6/pilot-normalized/raw/dev-improvements-1/d3c1971b726a.json)
- [Candidate restart receipt](../../../docs/codex/dev-improvements-1/phase-6/scored/raw/dev-improvements-1/7061f5604b76.json)
- [Baseline restart receipt](../../../docs/codex/dev-improvements-1/phase-6/scored/raw/dev/7061f5604b76.json)
