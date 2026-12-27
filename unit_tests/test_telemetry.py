from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workflow import telemetry


def test_extract_detailed_usage_handles_adk_events_with_cache_and_thoughts() -> None:
    ev1 = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            cached_content_token_count=800,
            candidates_token_count=150,
            thoughts_token_count=50,
            total_token_count=1200,
        )
    )
    ev2 = SimpleNamespace(
        usage_metadata={
            "prompt_token_count": 500,
            "cached_content_token_count": 0,
            "candidates_token_count": 100,
            "thoughts_token_count": 0,
            "total_token_count": 600,
        }
    )

    details = telemetry.extract_detailed_usage([ev1, ev2])
    assert details["input_tokens"] == 700  # (1000 - 800) + 500
    assert details["cache_read_tokens"] == 800
    assert details["thoughts_tokens"] == 50
    assert details["output_tokens"] == 300  # (150 + 50) + 100
    assert details["total_tokens"] == 1800
    assert details["cycles"] == 2

    # Also verify dict wrapper {"events": [...]} (e.g. Reviewer return payload)
    dict_wrapped = telemetry.extract_detailed_usage({"events": [ev1, ev2], "final_text": "{}"})
    assert dict_wrapped == details

    # Prefer model_usage when cycles > 0 (no double-counting with events)
    preferred = telemetry.extract_detailed_usage(
        SimpleNamespace(
            model_usage={
                "input_tokens": 100,
                "output_tokens": 50,
                "thoughts_tokens": 10,
                "cache_read_tokens": 20,
                "cache_write_tokens": 0,
                "total_tokens": 170,
                "cycles": 1,
            },
            events=[ev1, ev2],
        )
    )
    assert preferred["total_tokens"] == 170
    assert preferred["cycles"] == 1


def _make_fake_sku(description: str, usd_per_1m: float, regions: tuple[str, ...] = ("global",)):
    nanos = int(round((usd_per_1m / 1_000_000.0) * 1e9))
    return SimpleNamespace(
        description=description,
        service_regions=list(regions),
        pricing_info=[
            SimpleNamespace(
                pricing_expression=SimpleNamespace(
                    tiered_rates=[
                        SimpleNamespace(unit_price=SimpleNamespace(units=0, nanos=nanos))
                    ]
                )
            )
        ],
    )


def test_load_gemini_price_table_and_usage_tracker_cost_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.cloud import billing_v1

    fake_skus = [
        _make_fake_sku("Gemini 3.8 Flash Text Input - Predictions (Global)", 0.15),
        _make_fake_sku("Gemini 3.8 Flash Text Output - Predictions (Global)", 0.60),
        _make_fake_sku("Gemini 4 Carbon Text Input - Predictions (Global)", 1.25),
        _make_fake_sku("Gemini 4 Carbon Text Output - Predictions (Global)", 10.00),
        _make_fake_sku("Gemini 4 Carbon Text Input Caching (Global)", 0.125),
        _make_fake_sku("Gemini 4 Carbon Batch Text Input - Predictions (Global)", 99.00),
        _make_fake_sku("Large Text Embedding Model - Predictions (Global)", 0.006),
    ]

    class FakeCatalogClient:
        def list_skus(self, parent: str):
            assert parent == telemetry.VERTEX_AI_BILLING_SERVICE
            return fake_skus

    monkeypatch.setattr(billing_v1, "CloudCatalogClient", FakeCatalogClient)

    table = telemetry.load_gemini_price_table(
        ["gemini-3.8-flash", "gemini-4-carbon", "gemini-embedding-001"],
        strict=True,
        location="global",
    )
    assert table["gemini-4-carbon"].input_per_1m == pytest.approx(1.25)
    assert table["gemini-4-carbon"].output_per_1m == pytest.approx(10.00)
    assert table["gemini-4-carbon"].cache_read_per_1m == pytest.approx(0.125)
    assert table["gemini-embedding-001"].input_per_1m == pytest.approx(0.006)

    with pytest.raises(RuntimeError, match="missing Vertex AI pricing"):
        telemetry.load_gemini_price_table(["unknown-model-xyz"], strict=True)

    class FailingCatalogClient:
        def list_skus(self, parent: str):
            raise RuntimeError("catalog API unreachable")

    monkeypatch.setattr(billing_v1, "CloudCatalogClient", FailingCatalogClient)
    with pytest.raises(RuntimeError, match="Live Cloud Billing Catalog API pricing lookup failed"):
        telemetry.load_gemini_price_table(["gemini-4-carbon"], strict=True)

    fallback_table = telemetry.load_gemini_price_table(["gemini-4-carbon"], strict=False)
    assert "gemini-4-carbon" in fallback_table

    tracker = telemetry.UsageTracker(price_per_million=table, strict_pricing=True)
    # 1M uncached input ($1.25) + 1M cached input ($0.125) + 1M output+thoughts ($10.00) = $11.375
    rec = tracker.record_agent_result(
        task_id="t1",
        role="generator",
        phase="generate",
        attempt=1,
        model_id="gemini-4-carbon",
        result={
            "input_tokens": 1_000_000,
            "cache_read_tokens": 1_000_000,
            "output_tokens": 1_000_000,
            "thoughts_tokens": 200_000,
            "total_tokens": 3_000_000,
        },
    )
    assert rec.estimated_usd == pytest.approx(11.375, rel=1e-6)
    assert tracker.budget_usd_subtotal() == pytest.approx(11.375, rel=1e-6)

    emb_rec = tracker.record_embedding_call(
        task_id="t1",
        model_id="gemini-embedding-001",
        input_tokens=1_000_000,
    )
    assert emb_rec.estimated_usd == pytest.approx(0.006, rel=1e-6)


def test_usage_tracker_fails_fast_on_unpriced_billed_tokens() -> None:
    tracker = telemetry.UsageTracker(price_per_million={}, strict_pricing=True)
    with pytest.raises(RuntimeError, match="Unpriced Vertex AI model"):
        tracker.record_agent_result(
            task_id="t1",
            role="generator",
            phase="generate",
            attempt=1,
            model_id="unknown-model",
            result={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )


def test_live_progress_tracer_writes_jsonl_and_progress_json(tmp_path: Path) -> None:
    tracer = telemetry.LiveProgressTracer(
        tmp_path,
        workflow_started_at="2026-12-26T00:00:00Z",
        max_iterations=3,
    )
    tracer.emit("phase_start", iteration=1, task_id="task_a", phase="generate", role="generator")
    tracer.emit("tool_start", tool="write_file")
    tracer.emit("agent_usage", total_tokens=500, estimated_usd=0.0025)
    tracer.emit("iteration_success", task_id="task_a")
    tracer.emit("workflow_end", status="completed", reason="done")

    progress = json.loads((tmp_path / "reports" / "live_progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "completed"
    assert progress["completed_tasks"] == ["task_a"]
    assert progress["cumulative_tokens"] == 500
    assert progress["cumulative_usd"] == pytest.approx(0.0025)

    lines = (tmp_path / "reports" / "trace_events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
