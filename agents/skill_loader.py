"""Portable hybrid AgentSkills discovery and native ADK SkillToolset loader."""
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

DEFAULT_OFFICIAL_GCP_SKILLS: tuple[str, ...] = (
    "google-cicd-terraform",
    "google-cloud-recipe-auth",
    "google-cloud-waf-security",
    "google-cloud-waf-reliability",
    "cloud-run-basics",
    "cloud-run-alert-configuration",
    "google-cloud-storage-basics",
    "google-cloud-storage-bucket-architect",
    "google-cloud-storage-diagnostic",
    "google-cloud-solution-event-driven-decoupling",
    "iam-helper-for-policy-management",
    "iam-helper-for-troubleshooting",
    "cloud-logging-configuration-basics",
    "cloud-monitoring-alert-configuration",
    "bigquery-basics",
    "bigquery-troubleshooting",
    "artifact-registry-troubleshooting",
    "google-cloud-global-frontend-configuration",
    "terraform-style-guide",
)

_CORE_OFFICIAL_SKILLS: tuple[str, ...] = (
    "google-cicd-terraform",
    "google-cloud-recipe-auth",
    "terraform-style-guide",
)

SERVICE_TO_OFFICIAL_SKILLS: dict[str, tuple[str, ...]] = {
    "terraform": ("google-cicd-terraform", "terraform-style-guide"),
    "run": ("cloud-run-basics", "cloud-run-alert-configuration"),
    "storage": (
        "google-cloud-storage-basics",
        "google-cloud-storage-bucket-architect",
        "google-cloud-storage-diagnostic",
    ),
    "gcs": (
        "google-cloud-storage-basics",
        "google-cloud-storage-bucket-architect",
        "google-cloud-storage-diagnostic",
    ),
    "pubsub": ("google-cloud-solution-event-driven-decoupling",),
    "messaging": ("google-cloud-solution-event-driven-decoupling",),
    "iam": ("iam-helper-for-policy-management", "iam-helper-for-troubleshooting"),
    "security": (
        "iam-helper-for-policy-management",
        "iam-helper-for-troubleshooting",
        "google-cloud-waf-security",
    ),
    "logging": ("cloud-logging-configuration-basics",),
    "monitoring": ("cloud-monitoring-alert-configuration", "cloud-run-alert-configuration"),
    "alert": ("cloud-monitoring-alert-configuration", "cloud-run-alert-configuration"),
    "bigquery": ("bigquery-basics", "bigquery-troubleshooting"),
    "bq": ("bigquery-basics", "bigquery-troubleshooting"),
    "artifact": ("artifact-registry-troubleshooting",),
    "registry": ("artifact-registry-troubleshooting",),
    "vpc": ("google-cloud-global-frontend-configuration", "google-cloud-waf-reliability"),
    "network": ("google-cloud-global-frontend-configuration", "google-cloud-waf-reliability"),
    "cdn": ("google-cloud-global-frontend-configuration",),
    "armor": ("google-cloud-waf-security", "google-cloud-waf-reliability"),
    "lb": ("google-cloud-global-frontend-configuration", "google-cloud-waf-reliability"),
    "waf": ("google-cloud-waf-security", "google-cloud-waf-reliability"),
}


@dataclass(frozen=True)
class AgentSkillsBundle:
    """Resolved skill directories, native ADK SkillToolset, and prompt index."""

    tools: list[Any] = field(default_factory=list)
    skill_dirs: dict[str, Path] = field(default_factory=dict)
    local_skill_names: list[str] = field(default_factory=list)
    official_skill_names: list[str] = field(default_factory=list)
    loaded_skill_names: list[str] = field(default_factory=list)
    toolset: Any | None = None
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
    env_val = os.environ.get("GCP_OFFICIAL_SKILLS", "") if raw is None else raw
    if not env_val.strip():
        return DEFAULT_OFFICIAL_GCP_SKILLS
    names: list[str] = []
    seen: set[str] = set()
    for item in env_val.split(","):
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


def select_skills_for_tags(
    skill_dirs: Mapping[str, Path],
    tags: Sequence[str] | None = None,
    local_names: Sequence[str] = (),
) -> dict[str, Path]:
    """Select repo-local + core official skills, narrowed by service/domain tags when provided."""
    if not tags:
        return dict(skill_dirs)

    cleaned_tags = [str(t).strip().lower() for t in tags if str(t).strip()]
    if not cleaned_tags:
        return dict(skill_dirs)

    selected_names: set[str] = set(local_names) | set(_CORE_OFFICIAL_SKILLS)
    for tag in cleaned_tags:
        for keyword, mapped_skills in SERVICE_TO_OFFICIAL_SKILLS.items():
            if keyword in tag or tag in keyword:
                selected_names.update(mapped_skills)
        for skill_name in skill_dirs:
            if tag in skill_name.lower():
                selected_names.add(skill_name)

    return {name: path for name, path in skill_dirs.items() if name in selected_names}


def create_load_skill_tool(
    skill_dirs: Mapping[str, Path],
    *,
    max_chars: int = 32_000,
) -> Any:
    """Create a read-only ADK tool to load SKILL.md for an available skill (compat helper)."""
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
    """Create a traversal-safe read-only ADK tool for reading bundled skill references (compat helper)."""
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


def _format_available_skills_prompt(skill_names: Sequence[str]) -> str:
    if not skill_names:
        return ""
    lines = ["<available_skills>"]
    for name in sorted(skill_names):
        lines.append(f'  <skill name="{name}" />')
    lines.append("</available_skills>")
    lines.append(
        "Use ADK `load_skill` / `load_skill_resource` to consult `gcp-game-tf`, "
        "`gcp-game-vpc`, `terraform-style-guide`, and relevant official Google Cloud skills. "
        "Repo-local `gcp-game-tf` single-file `setup.tf`/`answer.tf`/`wrong_answer.tf` rules "
        "ALWAYS take precedence over `terraform-style-guide`'s multi-file layout and official "
        "skills' `gcloud` CLI examples: keep student `instruction.md` Google Cloud Console-only "
        "and `test_05_check.py` pure Python `google-cloud-*` SDKs."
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
    tags: Sequence[str] | None = None,
) -> AgentSkillsBundle:
    """Discover skills, load via ADK load_skill_from_dir, and build a read-only SkillToolset bundle."""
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
    selected_dirs = select_skills_for_tags(skill_dirs, tags=tags, local_names=local_names)
    if not selected_dirs:
        return AgentSkillsBundle(
            skill_dirs=selected_dirs,
            local_skill_names=local_names,
            official_skill_names=official_names,
        )

    from google.adk.skills import load_skill_from_dir
    from google.adk.tools.skill_toolset import SkillDiscoveryMode, SkillToolset

    loaded_skills: list[Any] = []
    loaded_names: list[str] = []
    for name, path in selected_dirs.items():
        try:
            loaded_skills.append(load_skill_from_dir(path))
            loaded_names.append(name)
        except Exception as exc:
            logger.warning("Skipping invalid skill directory '%s' (%s): %s", name, path, exc)

    if not loaded_skills:
        return AgentSkillsBundle(
            skill_dirs=selected_dirs,
            local_skill_names=local_names,
            official_skill_names=official_names,
        )

    toolset = SkillToolset(
        skills=loaded_skills,
        discovery_mode=SkillDiscoveryMode.LAZY,
        tool_filter=["list_skills", "load_skill", "load_skill_resource"],
    )
    return AgentSkillsBundle(
        tools=[toolset],
        skill_dirs=selected_dirs,
        local_skill_names=local_names,
        official_skill_names=official_names,
        loaded_skill_names=loaded_names,
        toolset=toolset,
        instructions_prompt=_format_available_skills_prompt(loaded_names),
    )


def prepare_agent_skills(
    base_tools: Sequence[Any],
    *,
    default_enabled: bool = True,
    enable_skills: bool | None = None,
    skills_bundle: AgentSkillsBundle | None = None,
    env_dirs: str | None = None,
    allowlist_raw: str | None = None,
    tags: Sequence[str] | None = None,
) -> tuple[list[Any], AgentSkillsBundle]:
    """Resolve AgentSkills and merge its SkillToolset for an ADK LlmAgent."""
    resolved = (
        skills_bundle
        if skills_bundle is not None
        else build_agent_skills_bundle(
            enabled=default_enabled if enable_skills is None else enable_skills,
            env_dirs=env_dirs,
            allowlist_raw=allowlist_raw,
            tags=tags,
        )
    )
    tools = [*base_tools, *resolved.tools]
    return tools, resolved
