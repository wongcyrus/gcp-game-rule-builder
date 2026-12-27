from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from agents.config import GcpTargetConfig
from workflow import tf_lifecycle
from workflow.models import SessionExpiredError


def test_deploy_tf_phase_stages_tfvars_and_parses_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TF_PLUGIN_CACHE_DIR", str(tmp_path / "tf-cache"))
    monkeypatch.setattr(tf_lifecycle, "_tf_root_dir", lambda: tmp_path / "tf-work")

    task_dir = tmp_path / "task_01"
    task_dir.mkdir()
    tf_file = task_dir / "answer.tf"
    tf_file.write_text('variable "project_id" {}\nvariable "gcp_region" {}\n', encoding="utf-8")

    commands: list[list[str]] = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout, check):
        commands.append(cmd)
        if cmd[1] == "output":
            return subprocess.CompletedProcess(
                cmd, 0, stdout='{"bucket_name": {"value": "my-bucket"}}', stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(tf_lifecycle.subprocess, "run", fake_run)

    cfg = GcpTargetConfig(
        target_project_id="proj-b",
        target_region="us-central1",
        target_impersonate_sa="grader@proj-b.iam.gserviceaccount.com",
    )
    res = tf_lifecycle.deploy_tf_phase(
        tf_file,
        seed="seed_123",
        phase="answer",
        project_id="proj-b",
        gcp_region="us-central1",
        extra_vars={"bucket_name": "b-123"},
        target_config=cfg,
    )
    assert res.success is True
    assert res.status == "APPLY_COMPLETE"
    assert res.outputs == {"bucket_name": "my-bucket"}
    assert [c[1] for c in commands] == ["init", "apply", "output"]

    state_dir = Path(res.state_dir)
    tfvars = json.loads((state_dir / "terraform.tfvars.json").read_text(encoding="utf-8"))
    assert tfvars["project_id"] == "proj-b"
    assert tfvars["gcp_region"] == "us-central1"
    assert tfvars["bucket_name"] == "b-123"


def test_deploy_answer_update_setup_and_wrong_seed_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tf_lifecycle, "_tf_root_dir", lambda: tmp_path / "tf-work")
    task_dir = tmp_path / "task_02"
    task_dir.mkdir()
    (task_dir / "setup.tf").write_text("# setup", encoding="utf-8")
    (task_dir / "answer.tf").write_text("# answer", encoding="utf-8")
    (task_dir / "wrong_answer.tf").write_text("# wrong", encoding="utf-8")

    captured_calls: list[tuple[str, str, str]] = []

    def fake_deploy(tf_file, *, seed, phase, project_id, gcp_region, **kwargs):
        captured_calls.append((tf_file.name, seed, phase))
        return tf_lifecycle.TfDeployResult(
            success=True,
            state_dir=str(tmp_path / "tf-work" / seed / phase),
            status="APPLY_COMPLETE",
            reason="ok",
        )

    monkeypatch.setattr(tf_lifecycle, "deploy_tf_phase", fake_deploy)

    json_input = {
        "project_id": "proj-b",
        "gcp_region": "us-central1",
        "seed": "s1",
        "wrong_seed": "s1_wrong",
        "answer_mode": "update_setup",
    }
    tf_lifecycle.deploy_setup(task_dir, json_input)
    tf_lifecycle.deploy_answer(task_dir, json_input, wrong_answer=False)
    tf_lifecycle.deploy_answer(task_dir, json_input, wrong_answer=True)

    assert captured_calls == [
        ("setup.tf", "s1", "setup"),
        ("answer.tf", "s1", "setup"),
        ("wrong_answer.tf", "s1_wrong", "setup"),
    ]


def test_run_tf_cmd_raises_session_expired_on_auth_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_run(cmd, cwd, env, capture_output, text, timeout, check):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="google: Unable to impersonate SA: UNAUTHENTICATED"
        )

    monkeypatch.setattr(tf_lifecycle.subprocess, "run", fake_run)
    with pytest.raises(SessionExpiredError):
        tf_lifecycle._run_tf_cmd(["apply"], cwd=tmp_path, env={})


def test_destroy_task_infra_destroys_and_cleans_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tf_lifecycle, "_tf_root_dir", lambda: tmp_path / "tf-work")
    sdir = tf_lifecycle.resolve_state_dir("s1", "answer")
    sdir.mkdir(parents=True)
    (sdir / "terraform.tfstate").write_text("{}", encoding="utf-8")
    (sdir / ".terraform").mkdir()

    monkeypatch.setattr(
        tf_lifecycle.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="destroyed", stderr=""),
    )
    ok, _msg = tf_lifecycle.destroy_task_infra(
        {"project_id": "proj-b", "gcp_region": "us-central1", "seed": "s1"}
    )
    assert ok is True
    assert not sdir.exists()
