"""Integration regressions for demo reset over versioned content and graph storage."""

from dataclasses import replace

import pytest

from memory import embedding_rebuild
from memory.embedding_backend import EmbeddingBackendConfig
from memory.embedding_pipeline import CanonicalEmbeddingPipeline, use_embedding_pipeline
from memory.embedding_rebuild import rebuild_embeddings, rollback_embeddings
from memory.memory_index import MemoryIndex
from memory.memory_metadata import encode_metadata
from memory.memory_note import MemoryNote
from memory.memory_repository import ChromaMemoryRepository


def collections(client):
    return {getattr(collection, "name", str(collection)) for collection in client.list_collections()}


@pytest.mark.parametrize("interrupt_cleanup", [False, True])
def test_owned_reset_discards_history_and_is_recoverable(tmp_path, monkeypatch, interrupt_cleanup):
    pipeline = CanonicalEmbeddingPipeline()
    old = EmbeddingBackendConfig("stable", "stable-hash", 2)
    rebuilt = replace(old, dimensions=3)
    rebound = replace(old, dimensions=4)
    with use_embedding_pipeline(pipeline, old):
        writer = ChromaMemoryRepository(str(tmp_path))
        writer.add(MemoryNote.create("synthetic legacy note", note_id="old"))
        legacy = writer.client.create_collection(name="graph_index")
        legacy.add(ids=["legacy"], documents=["old"], embeddings=[[0.0] * 8],
                   metadatas=[encode_metadata({"record_type": "node", "node_id": "legacy",
                                               "memory_id": "old", "labels": []})])
        writer.client.create_collection(name="unrelated_collection")
    with use_embedding_pipeline(pipeline, rebuilt):
        assert rebuild_embeddings(writer) == 1
        repository = ChromaMemoryRepository(str(tmp_path))
        index = MemoryIndex.for_repository(repository)
        assert "legacy" in index.graph_repository.nodes
        assert repository.count() == 1 and repository.repository_metadata.get("previous")
        retired = collections(repository.client) - {"graph_index", "graph_index_v2", "unrelated_collection"}
        with pytest.raises(ValueError, match="owning"):
            MemoryIndex(repository, visible_ids=frozenset()).clear()
        assert repository.count() == 1
        if interrupt_cleanup:
            original = repository.client.delete_collection

            def fail_retired(name):
                if name in retired:
                    raise OSError("simulated collection cleanup interruption")
                return original(name)

            with monkeypatch.context() as patch:
                patch.setattr(repository.client, "delete_collection", fail_retired)
                with pytest.raises(OSError, match="cleanup interruption"):
                    index.clear()
            assert repository.count() == 0 and not index.graph_repository.nodes
            assert retired & collections(repository.client)
            index.clear()
        else:
            index.clear()
        assert repository.count() == 0 and not index.graph_repository.nodes
        assert not (retired & collections(repository.client))
        assert "graph_index" not in collections(repository.client)
        assert "unrelated_collection" in collections(repository.client)
        assert set(index.graph_repository.collection.get(include=[])["ids"]) == {"prima_graph_copy_complete"}
        with pytest.raises(ValueError, match="No unchanged generation"):
            rollback_embeddings(repository)
        cleared_generation = repository.generation
        index.close()
        writer.close()
    with use_embedding_pipeline(pipeline, rebound):
        reopened = MemoryIndex.for_repository(ChromaMemoryRepository(str(tmp_path)))
        try:
            assert reopened.repository.generation != cleared_generation
            assert reopened.count() == 0 and not reopened.graph_repository.nodes
            note = reopened.add(MemoryNote.create("synthetic post-reset content", note_id="new"))
            assert len(note.embedding) == 4 and reopened.count() == 1
        finally:
            reopened.close()


@pytest.mark.parametrize("corruption", [{"content": "changed text"}, {"embedding": [1.0, 0.0, 0.0]}])
def test_chroma_rebuild_refuses_corrupted_generation(tmp_path, monkeypatch, corruption):
    pipeline = CanonicalEmbeddingPipeline()
    backend = EmbeddingBackendConfig("stable", "stable-hash", 2)
    with use_embedding_pipeline(pipeline, backend):
        repository = ChromaMemoryRepository(str(tmp_path))
        repository.add(MemoryNote.create("synthetic legacy note", note_id="old"))
        original_generation = repository.generation
    read_generation = embedding_rebuild._read_generation

    def corrupt_readback(repo, generation):
        (row,) = read_generation(repo, generation)
        return [replace(row, **corruption)]

    monkeypatch.setattr(embedding_rebuild, "_read_generation", corrupt_readback)
    try:
        with use_embedding_pipeline(pipeline, replace(backend, dimensions=3)):
            with pytest.raises(ValueError, match="Staged generation failed row validation"):
                rebuild_embeddings(repository)
        with use_embedding_pipeline(pipeline, backend):
            assert repository.generation == original_generation
            assert repository.count() == 1 and repository.list()[0].content == "synthetic legacy note"
    finally:
        repository.close()
