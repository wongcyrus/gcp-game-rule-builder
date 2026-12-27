from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.config import AdkModelConfig, GcpTargetConfig
from workflow import preflight
from workflow.models import SessionExpiredError


def test_is_auth_expired_error() -> None:
    class RefreshError(Exception):
        pass

    assert preflight.is_auth_expired_error(RefreshError("bad")) is True
    assert preflight.is_auth_expired_error(RuntimeError("Token has been expired or revoked")) is True
    assert preflight.is_auth_expired_error(RuntimeError("Unable to impersonate SA")) is True
    assert preflight.is_auth_expired_error(RuntimeError("random network error")) is False


def test_ensure_task_not_quarantined(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unsuccessful_game_root = tmp_path / "unsuccessful" / "game01"
    unsuccessful_game_root.mkdir(parents=True)
    monkeypatch.setattr(
        preflight,
        "PATHS",
        SimpleNamespace(unsuccessful_game_root=unsuccessful_game_root, game_name="game01"),
    )

    preflight.ensure_task_not_quarantined(tmp_path / "tests" / "game01" / "task_ok")

    quarantined = tmp_path / "environment_failed" / "game01" / "task_bad"
    quarantined.mkdir(parents=True)
    with pytest.raises(preflight.QuarantinedTaskError):
        preflight.ensure_task_not_quarantined(tmp_path / "tests" / "game01" / "task_bad")


def test_run_gcp_preflight_check_rejects_bad_region() -> None:
    bad_target = GcpTargetConfig(target_project_id="proj-b", target_region="asia-south99")
    adk_cfg = AdkModelConfig(project_id="proj-a")
    with pytest.raises(preflight.GcpConnectivityError, match="Unsupported GCP target region"):
        preflight.run_gcp_preflight_check(target_config=bad_target, adk_config=adk_cfg)


def test_run_gcp_preflight_check_success_with_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_cfg = GcpTargetConfig(
        target_project_id="proj-b",
        target_region="us-central1",
        target_impersonate_sa="grader@proj-b.iam.gserviceaccount.com",
    )
    adk_cfg = AdkModelConfig(project_id="proj-a", location="global")

    monkeypatch.setattr(preflight, "_verify_vertex_project_a", lambda cfg: None)
    monkeypatch.setattr(GcpTargetConfig, "create_credentials", lambda self: ("fake-creds", "proj-b"))
    monkeypatch.setattr(preflight, "_verify_target_billing", lambda creds, proj: True)
    monkeypatch.setattr(
        preflight,
        "_verify_and_enable_curriculum_apis",
        lambda creds, proj, auto_enable=False: ("storage.googleapis.com", "pubsub.googleapis.com"),
    )
    monkeypatch.setattr(preflight, "sweep_orphaned_game_resources", lambda creds, proj: (2, 1))

    info = preflight.run_gcp_preflight_check(
        target_config=target_cfg,
        adk_config=adk_cfg,
        auto_enable_apis=False,
        sweep_orphans=True,
    )
    assert info.vertex_project_id == "proj-a"
    assert info.target_project_id == "proj-b"
    assert info.impersonate_sa == "grader@proj-b.iam.gserviceaccount.com"
    assert info.billing_enabled is True
    assert info.swept_vpcs == 2
    assert info.swept_service_accounts == 1


def test_run_gcp_preflight_check_raises_session_expired_on_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_cfg = GcpTargetConfig(target_project_id="proj-b", target_region="us-central1")
    adk_cfg = AdkModelConfig(project_id="proj-a")

    monkeypatch.setattr(preflight, "_verify_vertex_project_a", lambda cfg: None)
    monkeypatch.setattr(
        GcpTargetConfig,
        "create_credentials",
        lambda self: (_ for _ in ()).throw(RuntimeError("Unable to impersonate SA")),
    )

    with pytest.raises(SessionExpiredError):
        preflight.run_gcp_preflight_check(target_config=target_cfg, adk_config=adk_cfg)


def test_verify_and_enable_curriculum_apis_allows_missing_apis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.cloud import service_usage_v1

    class FakeServiceUsageClient:
        def __init__(self, credentials=None):
            pass

        def batch_get_services(self, request=None, **kwargs):
            req = request or kwargs
            parent = req["parent"]
            assert req["names"]
            svc_enabled = SimpleNamespace(
                name=f"{parent}/services/storage.googleapis.com",
                config=SimpleNamespace(name="storage.googleapis.com"),
                state=service_usage_v1.State.ENABLED,
            )
            svc_disabled = SimpleNamespace(
                name=f"{parent}/services/pubsub.googleapis.com",
                config=SimpleNamespace(name="pubsub.googleapis.com"),
                state=service_usage_v1.State.DISABLED,
            )
            return SimpleNamespace(services=[svc_enabled, svc_disabled])

    monkeypatch.setattr(service_usage_v1, "ServiceUsageClient", FakeServiceUsageClient)
    enabled = preflight._verify_and_enable_curriculum_apis(
        "fake-creds", "proj-b", auto_enable=False
    )
    assert enabled == ("storage.googleapis.com",)
