from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from agents import config


def test_paths_properties() -> None:
    paths = config.Paths(
        tests_root=Path("/tmp/gcp-tests"),
        game_name="game07",
        pytest_rootdir=Path("/tmp/gcp-root"),
        gcp_docs_root=Path("/tmp/gcp-docs"),
        unsuccessful_root=Path("/tmp/gcp-unsuccessful"),
        extra_memory_roots=(Path("/tmp/extra1"), Path("/tmp/extra2")),
    )
    assert paths.game_root == Path("/tmp/gcp-tests/game07")
    assert paths.unsuccessful_game_root == Path("/tmp/gcp-unsuccessful/game07")
    assert paths.unsuccessful_game_name == "unsuccessful/game07"
    assert paths.reports_root == Path("/tmp/gcp-root")
    assert len(paths.extra_memory_roots) == 2


def test_adk_model_config_roles_and_vertex_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)

    cfg = config.AdkModelConfig(
        project_id="proj-a",
        location="global",
        idea_model_id="gemini-3.8-flash",
        generator_model_id="gemini-4-carbon",
        fixer_model_id="gemini-4-neon",
        reviewer_model_id="gemini-4-carbon",
        thinking_level="MEDIUM",
    )
    cfg.validate_vertex_env()
    assert os.environ["GOOGLE_GENAI_USE_VERTEXAI"] == "TRUE"
    assert os.environ["GOOGLE_CLOUD_PROJECT"] == "proj-a"
    assert os.environ["GOOGLE_CLOUD_LOCATION"] == "global"

    assert cfg.get_model_id_for_role("idea") == "gemini-3.8-flash"
    assert cfg.get_model_id_for_role("generator") == "gemini-4-carbon"
    assert cfg.get_model_id_for_role("fixer") == "gemini-4-neon"
    assert cfg.get_model_id_for_role("reviewer") == "gemini-4-carbon"
    assert cfg.get_max_tokens_for_role("idea") == 32768
    assert cfg.get_max_tokens_for_role("generator") == 32768
    assert cfg.get_temperature_for_role("idea") == 0.5
    assert cfg.get_temperature_for_role("generator") == 0.2

    gen_cfg = cfg.get_generate_content_config_for_role("generator")
    assert gen_cfg.max_output_tokens == 32768
    assert gen_cfg.temperature == 0.2
    assert gen_cfg.thinking_config is not None

    with pytest.raises(ValueError):
        cfg.get_model_id_for_role("unknown")
    with pytest.raises(ValueError):
        cfg.get_max_tokens_for_role("unknown")
    assert cfg.get_temperature_for_role("unknown") == 0.2


def test_adk_model_config_rejects_ai_studio() -> None:
    bad_cfg = config.AdkModelConfig(project_id="proj-a", use_vertexai=False)
    with pytest.raises(RuntimeError, match="AI Studio is disabled"):
        bad_cfg.validate_vertex_env()

    missing_proj = config.AdkModelConfig(project_id="", use_vertexai=True)
    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT"):
        missing_proj.validate_vertex_env()


def test_gcp_target_config_credentials_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_source_creds = object()
    captured: dict[str, object] = {}

    def fake_default(scopes=None):
        captured["default_scopes"] = scopes
        return fake_source_creds, "ignored-proj"

    class FakeImpersonatedCreds:
        def __init__(self, source_credentials, target_principal, target_scopes):
            self.source_credentials = source_credentials
            self.target_principal = target_principal
            self.target_scopes = target_scopes

    import google.auth
    import google.auth.impersonated_credentials

    monkeypatch.setattr(google.auth, "default", fake_default)
    monkeypatch.setattr(
        google.auth.impersonated_credentials,
        "Credentials",
        FakeImpersonatedCreds,
    )

    direct = config.GcpTargetConfig(target_project_id="proj-b", target_region="us-east1")
    creds, proj = direct.create_credentials()
    assert creds is fake_source_creds
    assert proj == "proj-b"
    assert direct.to_env_dict() == {
        "GCP_TARGET_PROJECT_ID": "proj-b",
        "GCP_TARGET_REGION": "us-east1",
        "GOOGLE_PROJECT": "proj-b",
        "GOOGLE_REGION": "us-east1",
    }

    imp = config.GcpTargetConfig(
        target_project_id="proj-b",
        target_region="us-central1",
        target_impersonate_sa="grader@proj-b.iam.gserviceaccount.com",
        lab_sa_email="lab@proj-b.iam.gserviceaccount.com",
    )
    imp_creds, imp_proj = imp.create_credentials()
    assert isinstance(imp_creds, FakeImpersonatedCreds)
    assert imp_creds.target_principal == "grader@proj-b.iam.gserviceaccount.com"
    assert imp_proj == "proj-b"
    env = imp.to_env_dict()
    assert env["GOOGLE_IMPERSONATE_SERVICE_ACCOUNT"] == "grader@proj-b.iam.gserviceaccount.com"
    assert env["GCP_LAB_SA_EMAIL"] == "lab@proj-b.iam.gserviceaccount.com"


def test_split_extra_roots_and_dotenv_value() -> None:
    roots = config._split_extra_roots(f"/tmp/a{os.pathsep}/tmp/b,/tmp/c")
    assert roots == (Path("/tmp/a"), Path("/tmp/b"), Path("/tmp/c"))
    assert config._split_extra_roots("   ") == ()
    assert config._parse_dotenv_value("'hello'", 1) == "hello"
    assert config._parse_dotenv_value("plain # comment", 2) == "plain"
    with pytest.raises(RuntimeError):
        config._parse_dotenv_value("'unclosed", 3)
