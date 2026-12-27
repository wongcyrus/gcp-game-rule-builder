from __future__ import annotations

from pathlib import Path

from agents.skill_loader import (
    build_agent_skills_bundle,
    create_load_skill_tool,
    create_read_skill_reference_tool,
    discover_skill_directories,
    prepare_agent_skills,
)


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
    assert len(bundle.tools) == 2

    disabled = build_agent_skills_bundle(enabled=False)
    assert disabled.tools == []
    assert disabled.instructions_prompt == ""

    tools, resolved = prepare_agent_skills(["existing_tool"], skills_bundle=bundle)
    assert tools[0] == "existing_tool"
    assert len(tools) == 3
    assert resolved is bundle
