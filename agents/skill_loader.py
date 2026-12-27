"""Portable hybrid AgentSkills discovery and reference reader for Google ADK agents."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_LOCAL_SKILLS_DIR = REPO_ROOT / "skills"
SYNCED_OFFICIAL_SKILLS_DIR = REPO_ROOT / ".gcp-skills"

DEFAULT_OFFICIAL_GCP_SKILLS: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentSkillsBundle:
    """Resolved skill directories, ADK function tools, and prompt index."""

    tools: list[Any] = field(default_factory=list)
    skill_dirs: dict[str, Path] = field(default_factory=dict)
    local_skill_names: list[str] = field(default_factory=list)
    official_skill_names: list[str] = field(default_factory=list)
    instructions_prompt: str = ""


def _has_skill_markdown(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(
            entry.is_file() and entry.name.lower() == "skill.md"
            for entry in path.iterdir()
        )
    except OSError:
        return False


def _read_skill_markdown(skill_dir: Path) -> str | None:
    for entry in skill_dir.iterdir():
        if entry.is_file() and entry.name.lower() == "skill.md":
            return entry.read_text(encoding="utf-8")
    return None


def _split_dir_list(raw: str) -> list[Path]:
    dirs: list[Path] = []
    for chunk in raw.split(os.pathsep):
        for piece in chunk.split(","):
            cleaned = piece.strip()
            if cleaned:
                dirs.append(Path(cleaned).expanduser())
    return dirs


def default_official_skills_search_dirs(
    extra_dirs: Sequence[Path] = (),
    *,
    env_dirs: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> list[Path]:
    """Return deduplicated, portable candidate directories for external GCP skills."""
    raw_env = os.environ.get("GCP_SKILLS_DIRS", "") if env_dirs is None else env_dirs
    home = Path.home()
    candidates: list[Path] = [
        *_split_dir_list(raw_env),
        *(Path(p).expanduser() for p in extra_dirs),
        repo_root / ".gcp-skills",
        home / ".gemini" / "config" / "skills",
        home / ".claude" / "skills",
        home / ".agents" / "skills",
        home / ".agent" / "skills",
    ]
    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normpath(str(candidate))
        if key not in seen:
            seen.add(key)
            deduped.append(candidate)
    return deduped


def parse_official_skills_allowlist(raw: str | None) -> tuple[str, ...]:
    """Parse GCP_OFFICIAL_SKILLS env string into a deduplicated tuple of skill names."""
    if raw is None or not raw.strip():
        return DEFAULT_OFFICIAL_GCP_SKILLS
    names: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            names.append(cleaned)
    return tuple(names)


def discover_skill_directories(
    *,
    local_skills_dir: Path | None = REPO_LOCAL_SKILLS_DIR,
    search_dirs: Sequence[Path] | None = None,
    env_dirs: str | None = None,
    extra_dirs: Sequence[Path] = (),
    official_allowlist: Sequence[str] | None = None,
    allowlist_raw: str | None = None,
) -> tuple[dict[str, Path], list[str], list[str]]:
    """Discover repo-local skills and allowlisted external GCP skill directories."""
    skill_dirs: dict[str, Path] = {}
    local_names: list[str] = []
    official_names: list[str] = []

    if local_skills_dir is not None and local_skills_dir.is_dir():
        for entry in sorted(local_skills_dir.iterdir(), key=lambda p: p.name):
            if _has_skill_markdown(entry):
                skill_dirs[entry.name] = entry
                local_names.append(entry.name)

    resolved_search_dirs = (
        list(search_dirs)
        if search_dirs is not None
        else default_official_skills_search_dirs(extra_dirs=extra_dirs, env_dirs=env_dirs)
    )
    allowlist = (
        tuple(official_allowlist)
        if official_allowlist is not None
        else parse_official_skills_allowlist(allowlist_raw)
    )

    for skill_name in allowlist:
        if skill_name in skill_dirs:
            continue
        for base_dir in resolved_search_dirs:
            direct_match = base_dir.name == skill_name and _has_skill_markdown(base_dir)
            candidate = base_dir if direct_match else (base_dir / skill_name)
            if _has_skill_markdown(candidate):
                skill_dirs[skill_name] = candidate
                official_names.append(skill_name)
                break

    logger.info(
        "Discovered %d repo-local skill(s) (%s) and %d external skill(s) (%s).",
        len(local_names),
        ", ".join(local_names) or "none",
        len(official_names),
        ", ".join(official_names) or "none",
    )
    return skill_dirs, local_names, official_names


def create_load_skill_tool(
    skill_dirs: Mapping[str, Path],
    *,
    max_chars: int = 32_000,
) -> Any:
    """Create a read-only ADK tool to load SKILL.md for an available skill."""
    resolved_roots = {name: Path(path).resolve() for name, path in skill_dirs.items()}

    def load_skill(skill_name: str) -> str:
        """Load the SKILL.md playbook for a registered skill name.

        Args:
            skill_name: Registered skill name from <available_skills>.
        """
        if not isinstance(skill_name, str) or skill_name not in resolved_roots:
            available = ", ".join(sorted(resolved_roots)) or "none"
            return f"Error: Unknown skill '{skill_name}'. Available skills: {available}."
        text = _read_skill_markdown(resolved_roots[skill_name])
        if text is None:
            return f"Error: SKILL.md not found in '{skill_name}'."
        if len(text) > max_chars:
            return text[:max_chars] + f"\n\n... [truncated; total {len(text)} chars]"
        return text

    return load_skill


def create_read_skill_reference_tool(
    skill_dirs: Mapping[str, Path],
    *,
    max_chars: int = 32_000,
) -> Any:
    """Create a traversal-safe read-only ADK tool for reading bundled skill references."""
    resolved_roots = {name: Path(path).resolve() for name, path in skill_dirs.items()}

    def read_skill_reference(skill_name: str, relative_path: str) -> str:
        """Read a bundled markdown or text resource inside an Agent Skill.

        Args:
            skill_name: Registered skill name from <available_skills>.
            relative_path: Relative file path inside that skill directory (no '..').
        """
        if not isinstance(skill_name, str) or skill_name not in resolved_roots:
            available = ", ".join(sorted(resolved_roots)) or "none"
            return f"Error: Unknown skill '{skill_name}'. Available skills: {available}."

        if not isinstance(relative_path, str) or not relative_path.strip() or "\x00" in relative_path:
            return "Error: relative_path must be a non-empty relative path."

        normalized_rel = relative_path.strip().replace("\\", "/")
        rel_obj = Path(normalized_rel)
        if rel_obj.is_absolute() or normalized_rel.startswith("/") or ".." in rel_obj.parts:
            return f"Error: Unsafe relative_path '{relative_path}'; path traversal is not allowed."

        skill_root = resolved_roots[skill_name]
        try:
            target = (skill_root / rel_obj).resolve()
        except OSError as exc:
            return f"Error: Invalid path '{relative_path}': {exc}"

        if not target.is_relative_to(skill_root) or target == skill_root:
            return f"Error: Path '{relative_path}' resolves outside skill '{skill_name}'."

        if not target.is_file():
            return f"Error: Reference file not found in '{skill_name}': {relative_path}"

        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: Reference file '{relative_path}' is not UTF-8 text."
        except OSError as exc:
            return f"Error: Failed to read '{relative_path}': {exc}"

        if len(text) > max_chars:
            remaining = len(text) - max_chars
            return (
                text[:max_chars]
                + f"\n\n... [truncated {remaining} chars; total {len(text)} chars]"
            )
        return text

    return read_skill_reference


def _format_available_skills_prompt(skill_dirs: Mapping[str, Path]) -> str:
    if not skill_dirs:
        return ""
    lines = ["<available_skills>"]
    for name in sorted(skill_dirs):
        lines.append(f"  <skill name=\"{name}\" />")
    lines.append("</available_skills>")
    lines.append(
        "Use `load_skill(skill_name=...)` to load a skill's instructions before authoring, "
        "and `read_skill_reference(skill_name, relative_path)` for bundled references."
    )
    return "\n".join(lines)


def build_agent_skills_bundle(
    *,
    enabled: bool = True,
    local_skills_dir: Path | None = REPO_LOCAL_SKILLS_DIR,
    search_dirs: Sequence[Path] | None = None,
    env_dirs: str | None = None,
    extra_dirs: Sequence[Path] = (),
    official_allowlist: Sequence[str] | None = None,
    allowlist_raw: str | None = None,
) -> AgentSkillsBundle:
    """Discover skills and build an ADK-compatible tools + prompt bundle."""
    if not enabled:
        return AgentSkillsBundle()

    skill_dirs, local_names, official_names = discover_skill_directories(
        local_skills_dir=local_skills_dir,
        search_dirs=search_dirs,
        env_dirs=env_dirs,
        extra_dirs=extra_dirs,
        official_allowlist=official_allowlist,
        allowlist_raw=allowlist_raw,
    )
    if not skill_dirs:
        return AgentSkillsBundle(
            skill_dirs=skill_dirs,
            local_skill_names=local_names,
            official_skill_names=official_names,
        )

    load_tool = create_load_skill_tool(skill_dirs)
    ref_tool = create_read_skill_reference_tool(skill_dirs)
    return AgentSkillsBundle(
        tools=[load_tool, ref_tool],
        skill_dirs=skill_dirs,
        local_skill_names=local_names,
        official_skill_names=official_names,
        instructions_prompt=_format_available_skills_prompt(skill_dirs),
    )


def prepare_agent_skills(
    base_tools: Sequence[Any],
    *,
    default_enabled: bool = True,
    enable_skills: bool | None = None,
    skills_bundle: AgentSkillsBundle | None = None,
    env_dirs: str | None = None,
    allowlist_raw: str | None = None,
) -> tuple[list[Any], AgentSkillsBundle]:
    """Resolve AgentSkills and merge its tools for an ADK LlmAgent."""
    resolved = (
        skills_bundle
        if skills_bundle is not None
        else build_agent_skills_bundle(
            enabled=default_enabled if enable_skills is None else enable_skills,
            env_dirs=env_dirs,
            allowlist_raw=allowlist_raw,
        )
    )
    tools = [*base_tools, *resolved.tools]
    return tools, resolved
