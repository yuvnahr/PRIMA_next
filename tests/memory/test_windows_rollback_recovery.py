"""Windows Chroma rollback must revalidate both digests after a native read retry."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
from chromadb.errors import InternalError

from memory import embedding_rebuild
from memory.embedding_backend import EmbeddingBackendConfig
from memory.embedding_pipeline import CanonicalEmbeddingPipeline, use_embedding_pipeline
from memory.memory_note import MemoryNote
from memory.memory_repository import ChromaMemoryRepository

NATIVE_MISS = "Error creating hnsw segment reader: Nothing found on disk"


@pytest.mark.parametrize(
    ("fault", "error_type", "message", "refresh"),
    [
        ("one-time", None, "", True),
        ("persistent", InternalError, "Nothing found on disk", True),
        ("active-changed", ValueError, "No unchanged generation", True),
        ("prior-changed", ValueError, "Prior generation failed validation", True),
        ("unrelated", InternalError, "unrelated native error", False),
        ("non-windows", InternalError, "Nothing found on disk", False),
    ],
)
def test_warm_rollback_reopens_only_for_native_reader_failure(
    tmp_path, monkeypatch, fault, error_type, message, refresh
):
    prior = EmbeddingBackendConfig("stable", "stable-hash", 2)
    active = replace(prior, dimensions=3)
    pipe = CanonicalEmbeddingPipeline()
    monkeypatch.setattr("memory.memory_note._context_nlp", lambda: None)
    with use_embedding_pipeline(pipe, prior):
        repo = ChromaMemoryRepository(str(tmp_path))
        previous_row = repo.add(MemoryNote.create("alpha tea", note_id="a"))
        previous_rows = [note.to_record() for note in repo.list()]
        previous_generation = repo.generation
    try:
        with use_embedding_pipeline(pipe, active):
            assert embedding_rebuild.rebuild_embeddings(repo) == 1
            if fault == "active-changed":
                repo.add(MemoryNote.create("beta plum", note_id="b"))
            if fault == "prior-changed":
                collection = repo.open_collections(previous_generation)[previous_row.memory_type]
                collection.update(ids=["a"], documents=["changed prior document"], embeddings=[list(previous_row.embedding)])
        original_manifest = repo.metadata_path.read_bytes()
        original_client = repo.client
        original_list = repo.list
        attempts = 0

        def fail_native_read_once(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if fault == "unrelated":
                raise InternalError("unrelated native error")
            if fault == "persistent" or attempts == 1:
                raise InternalError(NATIVE_MISS)
            return original_list(*args, **kwargs)

        with monkeypatch.context() as patch, use_embedding_pipeline(pipe, prior):
            patch.setattr(embedding_rebuild, "platform", "linux" if fault == "non-windows" else "win32")
            patch.setattr(repo, "list", fail_native_read_once)
            expected = pytest.raises(error_type, match=message) if error_type else nullcontext()
            with expected:
                embedding_rebuild.rollback_embeddings(repo)

        assert (repo.client is not original_client) == refresh
        assert attempts == (2 if refresh else 1)
        if error_type:
            assert repo.metadata_path.read_bytes() == original_manifest
        else:
            assert repo.generation == previous_generation
            assert [note.to_record() for note in repo.list()] == previous_rows
    finally:
        repo.close()
