from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from workflow import runner
from workflow.web_ui import create_web_ui_app


def test_web_ui_endpoints_progress_and_events(tmp_path: Path) -> None:
    app = create_web_ui_app(tmp_path, max_cost_usd=25.0)
    client = TestClient(app)

    # 1. Dashboard HTML
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "GCP Game Rule Builder" in html_resp.text
    assert "/api/progress" in html_resp.text
    assert "/api/events" in html_resp.text

    # 2. Default progress before live_progress.json exists
    empty_prog = client.get("/api/progress").json()
    assert empty_prog["status"] == "starting"
    assert empty_prog["max_cost_usd"] == 25.0

    # 3. Populated live_progress.json and trace_events.jsonl
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "live_progress.json").write_text(
        json.dumps(
            {
                "status": "running",
                "current_iteration": 2,
                "max_iterations": 5,
                "current_task_id": "002_pubsub_dlq",
                "cumulative_usd": 1.23,
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "trace_events.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"event": "phase_start", "phase": "generate"}),
                "not-valid-json",
                json.dumps({"event": "model_turn", "total_tokens": 500}),
                json.dumps({"event": "tool_start", "tool": "write_file"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    prog = client.get("/api/progress").json()
    assert prog["status"] == "running"
    assert prog["current_task_id"] == "002_pubsub_dlq"
    assert prog["cumulative_usd"] == 1.23
    assert prog["max_cost_usd"] == 25.0

    ev_resp = client.get("/api/events?limit=2").json()
    assert len(ev_resp["events"]) == 2
    assert [e["event"] for e in ev_resp["events"]] == ["model_turn", "tool_start"]


def test_web_ui_cli_flags_and_adk_app_export() -> None:
    default_args = runner.parse_args([])
    assert default_args.web_ui is True
    assert default_args.web_port == 8080

    custom_args = runner.parse_args(["--no-web-ui", "--web-port", "9090"])
    assert custom_args.web_ui is False
    assert custom_args.web_port == 9090

    from adk_app.gcp_rule_builder import root_agent

    assert root_agent.name == "gcp_rule_builder_workflow"
    assert len(root_agent.sub_agents) == 6
    assert [a.name for a in root_agent.sub_agents] == [
        "GcpCurriculumPlannerAgent",
        "GcpTaskIdeaAgent",
        "GcpTaskNoveltyJudgeAgent",
        "GcpTaskGeneratorAgent",
        "GcpTaskFairnessReviewerAgent",
        "GcpTaskFixerAgent",
    ]


@pytest.mark.asyncio
async def test_adk_workflow_agent_streams_state_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from google.genai import types
    import adk_app.gcp_rule_builder.agent as agent_mod

    async def fake_run_workflow(cfg):
        assert cfg.iterations == 2
        assert cfg.max_cost_usd == 5.0
        assert cfg.web_ui is False
        assert cfg.progress_callback is not None

        cfg.progress_callback(
            {"event": "phase_start", "phase": "generate", "role": "generator"},
            {"current_phase": "generate", "current_role": "generator", "cumulative_usd": 0.0, "completed_tasks": []},
        )
        cfg.progress_callback(
            {"event": "model_turn", "total_tokens": 500},
            {"current_phase": "generate", "cumulative_usd": 0.12, "completed_tasks": []},
        )
        cfg.progress_callback(
            {"event": "phase_end", "phase": "verify"},
            {"current_phase": "verify", "cumulative_usd": 0.25, "completed_tasks": ["001_gcs"]},
        )
        return {"completed": ["001_gcs"], "failed": [], "total_usd": 0.25}

    monkeypatch.setattr(agent_mod, "run_workflow", fake_run_workflow)

    wf_agent = agent_mod.GcpRuleBuilderWorkflowAgent(
        name="gcp_rule_builder_workflow",
        description="test",
    )
    ctx = SimpleNamespace(
        invocation_id="inv-1",
        user_content=types.Content(role="user", parts=[types.Part(text="iterations=2 max_cost_usd=5.0")]),
    )
    events = [ev async for ev in wf_agent._run_async_impl(ctx)]
    assert len(events) >= 3
    deltas = [ev.actions.state_delta for ev in events if getattr(ev, "actions", None) and ev.actions.state_delta]
    assert any(d.get("current_phase") == "generate" for d in deltas)
    assert any(d.get("cumulative_usd") == 0.12 for d in deltas)
    assert any(d.get("completed_tasks") == ["001_gcs"] for d in deltas)
    assert any(ev.author == "GcpTaskGeneratorAgent" for ev in events)
