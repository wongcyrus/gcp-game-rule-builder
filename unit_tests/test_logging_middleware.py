from __future__ import annotations

from types import SimpleNamespace

from agents.logging_middleware import AdkToolGuardMiddleware, LoggingToolHooks


def _tool(name: str):
    return SimpleNamespace(name=name)


def test_logging_tool_hooks_alias() -> None:
    assert LoggingToolHooks is AdkToolGuardMiddleware


def test_pre_write_research_cap_blocks_then_allows_after_write() -> None:
    events: list[tuple[str, dict]] = []
    guard = AdkToolGuardMiddleware(
        max_tool_calls=20,
        max_pre_write_research_calls=2,
        event_callback=lambda et, data: events.append((et, data)),
    )

    assert guard.before_tool_callback(_tool("read_file"), {"path": "a"}, None) is None
    assert guard.before_tool_callback(_tool("search_documents"), {"query": "gcs"}, None) is None

    blocked = guard.before_tool_callback(_tool("get_documents"), {"id": "1"}, None)
    assert blocked is not None and "Research budget reached" in blocked["error"]
    assert any(et == "tool_cancelled" for et, _ in events)

    assert guard.before_tool_callback(_tool("write_file"), {"path": "x.tf"}, None) is None
    # After a write, research calls are permitted again
    assert guard.before_tool_callback(_tool("read_file"), {"path": "b"}, None) is None


def test_noop_edit_file_and_identical_call_guard_and_invalidation() -> None:
    guard = AdkToolGuardMiddleware(max_tool_calls=20, max_identical_calls=2)

    noop = guard.before_tool_callback(
        _tool("edit_file"),
        {"edits": [{"oldText": "abc", "newText": "abc"}]},
        None,
    )
    assert noop is not None and "No-op edit_file blocked" in noop["error"]

    args = {"path": "answer.tf"}
    assert guard.before_tool_callback(_tool("read_file"), args, None) is None
    assert guard.before_tool_callback(_tool("read_file"), args, None) is None
    third = guard.before_tool_callback(_tool("read_file"), args, None)
    assert third is not None and "Repeated identical tool call blocked" in third["error"]

    # Mutating tool invalidates state-sensitive read signatures
    guard.after_tool_callback(_tool("write_file"), {"path": "answer.tf"}, None, {"ok": True})
    assert guard.before_tool_callback(_tool("read_file"), args, None) is None


def test_max_tool_calls_and_doc_payload_offloading() -> None:
    guard = AdkToolGuardMiddleware(
        max_tool_calls=2,
        max_doc_result_chars=100,
        doc_preview_chars=30,
    )

    assert guard.before_tool_callback(_tool("search_documents"), {"q": "1"}, None) is None
    big_doc = "X" * 250
    offloaded = guard.after_tool_callback(_tool("search_documents"), {"q": "1"}, None, big_doc)
    assert offloaded is not None
    assert offloaded["offloaded"] is True
    assert offloaded["total_chars"] == 250
    assert len(offloaded["preview"]) == 30
    assert guard.get_offloaded_payload(offloaded["offload_id"]) == big_doc

    assert guard.before_tool_callback(_tool("search_documents"), {"q": "2"}, None) is None
    exceeded = guard.before_tool_callback(_tool("search_documents"), {"q": "3"}, None)
    assert exceeded is not None and "Tool call limit (2) reached" in exceeded["error"]

    guard.reset_turn_counters()
    assert guard.get_offloaded_payload(offloaded["offload_id"]) is None
    assert guard.before_tool_callback(_tool("search_documents"), {"q": "4"}, None) is None


def test_after_model_callback_accumulates_and_resets_model_usage() -> None:
    events: list[tuple[str, dict]] = []
    guard = AdkToolGuardMiddleware(
        event_callback=lambda et, data: events.append((et, data)),
    )

    resp1 = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            cached_content_token_count=400,
            candidates_token_count=150,
            thoughts_token_count=50,
            total_token_count=1200,
        )
    )
    resp2 = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=500,
            cached_content_token_count=0,
            candidates_token_count=100,
            thoughts_token_count=0,
            total_token_count=600,
        )
    )

    assert guard.after_model_callback(None, resp1) is None
    assert guard.after_model_callback(None, resp2) is None

    assert guard.model_usage == {
        "input_tokens": 1100,  # (1000 - 400) + 500
        "output_tokens": 300,  # (150 + 50) + 100
        "thoughts_tokens": 50,
        "cache_read_tokens": 400,
        "cache_write_tokens": 0,
        "total_tokens": 1800,
        "cycles": 2,
    }
    model_events = [data for et, data in events if et == "model_turn"]
    assert len(model_events) == 2
    assert model_events[0]["cycles"] == 1

    guard.reset_turn_counters()
    assert guard.model_usage["cycles"] == 0
    assert guard.model_usage["total_tokens"] == 0


def test_run_skill_script_is_blocked_and_read_skill_tools_allowed() -> None:
    guard = AdkToolGuardMiddleware(max_tool_calls=10)
    blocked = guard.before_tool_callback(_tool("run_skill_script"), {"skill_name": "x"}, None)
    assert blocked is not None and "error" in blocked

    assert guard.before_tool_callback(_tool("list_skills"), {}, None) is None
    assert guard.before_tool_callback(_tool("load_skill"), {"skill_name": "gcp-game-tf"}, None) is None
    assert (
        guard.before_tool_callback(
            _tool("load_skill_resource"),
            {"skill_name": "gcp-game-tf", "resource_path": "references/guide.md"},
            None,
        )
        is None
    )
