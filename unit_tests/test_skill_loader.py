from __future__ import annotations

import asyncio
import json
from pathlib import Path, PurePosixPath

import pytest
from google.adk.tools.skill_toolset import SkillDiscoveryMode, SkillToolset

from agents.skill_loader import (
    DEFAULT_OFFICIAL_GCP_SKILLS,
    build_agent_skills_bundle,
    create_load_skill_tool,
    create_read_skill_reference_tool,
    discover_skill_directories,
    prepare_agent_skills,
    select_skills_for_tags,
)
from scripts import sync_google_skills


def test_discover_and_load_skills_and_traversal_guard(tmp_path: Path) -> None:
    local_dir = tmp_path / "skills"
    tf_skill = local_dir / "gcp-game-tf"
    (tf_skill / "references").mkdir(parents=True)
    (tf_skill / "SKILL.md").write_text("# TF Skill\nUse force_destroy = true", encoding="utf-8")
    (tf_skill / "references" / "notes.md").write_text("Reference note", encoding="utf-8")

    ext_dir = tmp_path / "external"
    (ext_dir / "gcp-extra").mkdir(parents=True)
    (ext_dir / "gcp-extra" / "SKILL.md").write_text("# Extra", encoding="utf-8")

    skill_dirs, local_names, official_names = discover_skill_directories(
        local_skills_dir=local_dir,
        search_dirs=[ext_dir],
        official_allowlist=["gcp-extra", "missing-skill"],
    )
    assert local_names == ["gcp-game-tf"]
    assert official_names == ["gcp-extra"]
    assert set(skill_dirs) == {"gcp-game-tf", "gcp-extra"}

    load_tool = create_load_skill_tool(skill_dirs)
    ref_tool = create_read_skill_reference_tool(skill_dirs)

    assert "Use force_destroy = true" in load_tool("gcp-game-tf")
    assert "Unknown skill" in load_tool("nope")
    assert ref_tool("gcp-game-tf", "references/notes.md") == "Reference note"
    assert "path traversal is not allowed" in ref_tool("gcp-game-tf", "../secret.txt")
    assert "path traversal is not allowed" in ref_tool("gcp-game-tf", "/etc/passwd")


def test_build_and_prepare_repo_skills() -> None:
    bundle = build_agent_skills_bundle(enabled=True)
    assert "gcp-game-tf" in bundle.local_skill_names
    assert "gcp-game-vpc" in bundle.local_skill_names
    assert "<available_skills>" in bundle.instructions_prompt
    assert isinstance(bundle.toolset, SkillToolset)
    assert bundle.tools == [bundle.toolset]

    toolset_tools = asyncio.run(bundle.toolset.get_tools())
    tool_names = {t.name for t in toolset_tools}
    assert tool_names == {"list_skills", "load_skill", "load_skill_resource"}
    assert "run_skill_script" not in tool_names

    disabled = build_agent_skills_bundle(enabled=False)
    assert disabled.tools == []
    assert disabled.toolset is None
    assert disabled.instructions_prompt == ""

    tools, resolved = prepare_agent_skills(["existing_tool"], skills_bundle=bundle)
    assert tools[0] == "existing_tool"
    assert len(tools) == 2
    assert tools[1] is bundle.toolset
    assert resolved is bundle


def test_select_skills_for_tags(tmp_path: Path) -> None:
    skill_dirs = {
        "gcp-game-tf": tmp_path / "gcp-game-tf",
        "gcp-game-vpc": tmp_path / "gcp-game-vpc",
        "google-cicd-terraform": tmp_path / "google-cicd-terraform",
        "google-cloud-recipe-auth": tmp_path / "google-cloud-recipe-auth",
        "google-cloud-storage-basics": tmp_path / "google-cloud-storage-basics",
        "google-cloud-storage-bucket-architect": tmp_path / "google-cloud-storage-bucket-architect",
        "bigquery-basics": tmp_path / "bigquery-basics",
    }
    selected = select_skills_for_tags(
        skill_dirs,
        tags=["storage"],
        local_names=("gcp-game-tf", "gcp-game-vpc"),
    )
    assert set(selected) == {
        "gcp-game-tf",
        "gcp-game-vpc",
        "google-cicd-terraform",
        "google-cloud-recipe-auth",
        "google-cloud-storage-basics",
        "google-cloud-storage-bucket-architect",
    }
    assert "bigquery-basics" not in selected


def test_sync_google_skills_guards_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("../secret.txt", "refs/../../etc/passwd", "/abs/path", "bad\x00path"):
        with pytest.raises(ValueError):
            sync_google_skills._validate_rel_path(bad)

    assert sync_google_skills._should_download_file(PurePosixPath("SKILL.md")) is True
    assert sync_google_skills._should_download_file(PurePosixPath("references/guide.md")) is True
    assert sync_google_skills._should_download_file(PurePosixPath("scripts/exploit.sh")) is False

    index_payload = {
        "skills": [
            {
                "name": "google-cloud-storage-basics",
                "path": "skills/google-cloud-storage-basics",
                "files": ["SKILL.md", "references/guide.md", "scripts/run.sh"],
            }
        ]
    }
    skill_md = (
        "---\n"
        "name: google-cloud-storage-basics\n"
        "description: Google Cloud Storage basics.\n"
        "---\n\n"
        "# Storage Basics\n"
    ).encode("utf-8")

    def fake_fetch(url: str, timeout: int = 30) -> bytes:
        if url.endswith("index.json"):
            return json.dumps(index_payload).encode("utf-8")
        if url.endswith("SKILL.md"):
            return skill_md
        if url.endswith("references/guide.md"):
            return b"# Guide\n"
        raise AssertionError(f"Unexpected fetch URL: {url}")

    monkeypatch.setattr(sync_google_skills, "_fetch_bytes", fake_fetch)

    result = sync_google_skills.sync_skills(
        skill_names=("google-cloud-storage-basics",),
        dest_dir=tmp_path,
        clean=True,
    )
    assert result == {"synced": ["google-cloud-storage-basics"], "skipped": [], "failed": []}
    assert (tmp_path / "google-cloud-storage-basics" / "SKILL.md").is_file()
    assert (tmp_path / "google-cloud-storage-basics" / "references" / "guide.md").is_file()
    assert not (tmp_path / "google-cloud-storage-basics" / "scripts").exists()


def test_terraform_style_guide_skill_and_hashicorp_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "terraform-style-guide" in DEFAULT_OFFICIAL_GCP_SKILLS
    skill_dirs = {
        "gcp-game-tf": tmp_path / "gcp-game-tf",
        "gcp-game-vpc": tmp_path / "gcp-game-vpc",
        "google-cicd-terraform": tmp_path / "google-cicd-terraform",
        "google-cloud-recipe-auth": tmp_path / "google-cloud-recipe-auth",
        "terraform-style-guide": tmp_path / "terraform-style-guide",
        "bigquery-basics": tmp_path / "bigquery-basics",
    }
    selected = select_skills_for_tags(
        skill_dirs,
        tags=["terraform"],
        local_names=("gcp-game-tf", "gcp-game-vpc"),
    )
    assert "terraform-style-guide" in selected
    assert "google-cicd-terraform" in selected
    assert "bigquery-basics" not in selected

    prefix = sync_google_skills.HASHICORP_OFFICIAL_SKILLS["terraform-style-guide"]
    tree_payload = {
        "tree": [
            {"type": "blob", "path": f"{prefix}/SKILL.md"},
            {"type": "blob", "path": f"{prefix}/references/naming.md"},
            {"type": "blob", "path": f"{prefix}/scripts/unsafe.sh"},
        ]
    }
    skill_md = (
        "---\n"
        "name: terraform-style-guide\n"
        "description: HashiCorp Terraform style guide.\n"
        "---\n\n"
        "# Terraform Style Guide\n"
    ).encode("utf-8")

    def fake_fetch(url: str, timeout: int = 30) -> bytes:
        if url == sync_google_skills.HASHICORP_TREE_API_URL:
            return json.dumps(tree_payload).encode("utf-8")
        if url.endswith("/SKILL.md"):
            return skill_md
        if url.endswith("/references/naming.md"):
            return b"# Naming\n"
        raise AssertionError(f"Unexpected fetch URL: {url}")

    monkeypatch.setattr(sync_google_skills, "_fetch_bytes", fake_fetch)

    result = sync_google_skills.sync_skills(
        skill_names=("terraform-style-guide",),
        dest_dir=tmp_path,
        clean=True,
    )
    assert result == {"synced": ["terraform-style-guide"], "skipped": [], "failed": []}
    assert (tmp_path / "terraform-style-guide" / "SKILL.md").is_file()
    assert (tmp_path / "terraform-style-guide" / "references" / "naming.md").is_file()
    assert not (tmp_path / "terraform-style-guide" / "scripts").exists()
