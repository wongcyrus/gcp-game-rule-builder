from __future__ import annotations

from pathlib import Path

import pytest

from agents import task_dedup
from agents.gcp_task_idea_agent import GcpTaskConcept, TaskVariation


def test_extract_tf_fingerprint_and_service_coverage() -> None:
    counts = task_dedup.compute_service_coverage(
        {"c1": {"gcp_services": ["storage", "pubsub"]}},
        extra_task_roots=(),
    )
    assert counts["storage"] == 1
    assert counts["pubsub"] == 1
    underrep = task_dedup.pick_underrepresented_services(counts, limit=3)
    assert "storage" not in underrep
    assert len(underrep) == 3


def test_extract_tf_fingerprint_from_files(tmp_path: Path) -> None:
    task_dir = tmp_path / "010_pubsub_gcs"
    task_dir.mkdir()
    (task_dir / "setup.tf").write_text("", encoding="utf-8")
    (task_dir / "answer.tf").write_text(
        'resource "google_pubsub_topic" "t" {\n  name = "{{topic_name}}"\n}\n'
        'resource "google_storage_bucket" "b" {\n  name = "{{bucket_name}}"\n  force_destroy = true\n}\n',
        encoding="utf-8",
    )
    rtypes, services = task_dedup.extract_tf_fingerprint(task_dir)
    assert rtypes == ["google_pubsub_topic", "google_storage_bucket"]
    assert services == ["pubsub", "storage"]


def test_cosine_similarity_and_embedding_store(tmp_path: Path) -> None:
    assert task_dedup.cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert task_dedup.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert task_dedup.cosine_similarity([], []) == 0.0

    class FakeEmbedder:
        def embed(self, text: str) -> list[float]:
            return [1.0, 0.0]

    store_path = tmp_path / "task_embeddings.json"
    store = task_dedup.EmbeddingStore(store_path=store_path)
    vec = store.get_or_compute("Concept A", "text a", FakeEmbedder())
    assert vec == [1.0, 0.0]

    loaded = task_dedup.EmbeddingStore(store_path=store_path)
    assert loaded.get_or_compute("Concept A", "text a", None) == [1.0, 0.0]


def test_allocate_unique_task_ids_avoids_collisions() -> None:
    concept = GcpTaskConcept(
        concept="Cloud Run Revision Traffic",
        tags=["run"],
        description="Split traffic.",
        variations=[
            TaskVariation(
                task_id="010_run_beginner",
                difficulty="BEGINNER",
                title="t1",
                objective="o1",
                key_skills=["run"],
                estimated_time=15,
            ),
            TaskVariation(
                task_id="011_run_intermediate",
                difficulty="INTERMEDIATE",
                title="t2",
                objective="o2",
                key_skills=["run"],
                estimated_time=25,
            ),
        ],
    )
    updated = task_dedup.allocate_unique_task_ids(
        concept,
        used_ids={"010_run_beginner"},
    )
    assert updated.variations[0].task_id != "010_run_beginner"
    assert updated.variations[0].task_id.startswith("011_") or updated.variations[0].task_id.startswith("012_")


def test_evaluate_concept_novelty_with_mocked_embedder(tmp_path: Path) -> None:
    class FakeEmbedder:
        model_id = "gemini-embedding-001"

        def embed(self, text: str) -> list[float]:
            if "Pub/Sub" in text:
                return [1.0, 0.0]
            return [0.0, 1.0]

    store = task_dedup.EmbeddingStore(store_path=tmp_path / "emb.json")
    existing_entries = {
        "Pub/Sub Dead-Letter Topic": {
            "concept": "Pub/Sub Dead-Letter Topic",
            "tags": ["pubsub"],
            "description": "Configure DLQ",
        }
    }

    dup_concept = GcpTaskConcept(
        concept="Pub/Sub Dead-Letter Topic",
        tags=["pubsub"],
        description="Configure DLQ",
        variations=[
            TaskVariation(
                task_id="020_pubsub",
                difficulty="BEGINNER",
                title="DLQ",
                objective="DLQ",
                key_skills=["pubsub"],
                estimated_time=15,
            )
        ],
    )
    dup_res = task_dedup.evaluate_concept_novelty(
        dup_concept,
        existing_entries=existing_entries,
        embedder=FakeEmbedder(),
        embedding_store=store,
    )
    assert dup_res.is_novel is False

    novel_concept = GcpTaskConcept(
        concept="Firestore Composite Index Query",
        tags=["firestore"],
        description="Create composite index",
        variations=[
            TaskVariation(
                task_id="021_firestore",
                difficulty="BEGINNER",
                title="Firestore Index",
                objective="Index",
                key_skills=["firestore"],
                estimated_time=15,
            )
        ],
    )
    novel_res = task_dedup.evaluate_concept_novelty(
        novel_concept,
        existing_entries=existing_entries,
        embedder=FakeEmbedder(),
        embedding_store=store,
    )
    assert novel_res.is_novel is True
