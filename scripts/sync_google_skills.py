"""Sync curated official Google Cloud AgentSkills from github.com/google/skills."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.skill_loader import DEFAULT_OFFICIAL_GCP_SKILLS, SYNCED_OFFICIAL_SKILLS_DIR

RAW_BASE_URL = "https://raw.githubusercontent.com/google/skills/main"
INDEX_URL = f"{RAW_BASE_URL}/index.json"
HASHICORP_RAW_BASE_URL = "https://raw.githubusercontent.com/hashicorp/agent-skills/main"
HASHICORP_TREE_API_URL = (
    "https://api.github.com/repos/hashicorp/agent-skills/git/trees/main?recursive=1"
)
HASHICORP_OFFICIAL_SKILLS: dict[str, str] = {
    "terraform-style-guide": "plugins/terraform/skills/terraform-style-guide",
}
_SAFE_REL_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "gcp-game-rule-builder-skill-sync/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _validate_rel_path(rel_path: str) -> PurePosixPath:
    clean = str(rel_path or "").strip().replace("\\", "/")
    if not clean or clean.startswith("/") or "\x00" in clean:
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    if not _SAFE_REL_RE.fullmatch(clean):
        raise ValueError(f"Invalid characters in path: {rel_path!r}")
    posix = PurePosixPath(clean)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Path traversal not allowed: {rel_path!r}")
    return posix


def _should_download_file(rel_posix: PurePosixPath) -> bool:
    """Download SKILL.md, references/, and assets/; skip scripts/ for defense-in-depth."""
    if not rel_posix.parts:
        return False
    top = rel_posix.parts[0].lower()
    if top == "scripts":
        return False
    return rel_posix.name.lower() == "skill.md" or top in {"references", "assets"}


def _fetch_hashicorp_skill_files(skill_rel_dir: str) -> list[str]:
    """List relative files inside a HashiCorp agent-skills directory via GitHub tree API."""
    prefix = skill_rel_dir.strip("/") + "/"
    try:
        tree_data = json.loads(_fetch_bytes(HASHICORP_TREE_API_URL).decode("utf-8"))
        tree = tree_data.get("tree")
        if isinstance(tree, list):
            files = [
                str(item["path"])[len(prefix) :]
                for item in tree
                if isinstance(item, dict)
                and item.get("type") == "blob"
                and str(item.get("path", "")).startswith(prefix)
            ]
            if files:
                return files
    except Exception as exc:
        print(f"[warn] HashiCorp tree API fallback for {skill_rel_dir}: {exc}", file=sys.stderr)
    return ["SKILL.md"]


def sync_skills(
    *,
    skill_names: tuple[str, ...],
    dest_dir: Path,
    clean: bool = False,
) -> dict[str, list[str]]:
    """Fetch index.json from google/skills (and HashiCorp agent-skills) and sync requested skills."""
    need_google = any(n not in HASHICORP_OFFICIAL_SKILLS for n in skill_names)
    by_name: dict[str, dict] = {}
    if need_google:
        index_data = json.loads(_fetch_bytes(INDEX_URL).decode("utf-8"))
        skills_list = index_data.get("skills")
        if not isinstance(skills_list, list):
            raise RuntimeError("Invalid index.json from google/skills: missing 'skills' array")

        by_name = {
            str(entry.get("name")): entry
            for entry in skills_list
            if isinstance(entry, dict) and entry.get("name")
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        wanted = set(skill_names)
        for existing in dest_dir.iterdir():
            if existing.is_dir() and existing.name not in wanted:
                shutil.rmtree(existing)

    from google.adk.skills import load_skill_from_dir

    synced: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for name in skill_names:
        if name in HASHICORP_OFFICIAL_SKILLS:
            raw_base = HASHICORP_RAW_BASE_URL
            skill_path = _validate_rel_path(HASHICORP_OFFICIAL_SKILLS[name])
            files = _fetch_hashicorp_skill_files(skill_path.as_posix())
        else:
            entry = by_name.get(name)
            if not entry:
                skipped.append(name)
                continue
            raw_base = RAW_BASE_URL
            raw_path = entry.get("path")
            if not raw_path:
                ep = str(entry.get("entrypoint") or "")
                prefix = f"{RAW_BASE_URL}/"
                if ep.startswith(prefix) and ep.lower().endswith("/skill.md"):
                    raw_path = ep[len(prefix) : -len("/skill.md")]
                else:
                    raw_path = f"skills/{name}"
            skill_path = _validate_rel_path(str(raw_path))
            files = entry.get("files") or ["SKILL.md"]

        target_dir = dest_dir / name
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = target_dir.resolve()

        try:
            for raw_rel in files:
                rel_posix = _validate_rel_path(str(raw_rel))
                if not _should_download_file(rel_posix):
                    continue
                out_file = (target_dir / Path(*rel_posix.parts)).resolve()
                if not out_file.is_relative_to(dest_resolved):
                    raise ValueError(f"Path escapes destination: {raw_rel!r}")
                out_file.parent.mkdir(parents=True, exist_ok=True)
                url = f"{raw_base}/{skill_path.as_posix().strip('/')}/{rel_posix.as_posix()}"
                out_file.write_bytes(_fetch_bytes(url))

            load_skill_from_dir(target_dir)
            synced.append(name)
        except Exception as exc:
            print(f"[warn] Failed to sync/validate skill '{name}': {exc}", file=sys.stderr)
            failed.append(name)

    return {"synced": synced, "skipped": skipped, "failed": failed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync official Google Cloud AgentSkills from github.com/google/skills."
    )
    parser.add_argument(
        "--skills",
        default="",
        help="Comma-separated skill names to sync (defaults to DEFAULT_OFFICIAL_GCP_SKILLS).",
    )
    parser.add_argument(
        "--dest",
        default=str(SYNCED_OFFICIAL_SKILLS_DIR),
        help="Destination directory for synced skills (default: .gcp-skills).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove skill directories in --dest not in the requested list.",
    )
    args = parser.parse_args(argv)

    skill_names = (
        tuple(s.strip() for s in args.skills.split(",") if s.strip())
        if args.skills.strip()
        else DEFAULT_OFFICIAL_GCP_SKILLS
    )
    summary = sync_skills(
        skill_names=skill_names,
        dest_dir=Path(args.dest),
        clean=args.clean,
    )
    print(
        f"Google Skills sync complete: synced={len(summary['synced'])} "
        f"skipped={len(summary['skipped'])} failed={len(summary['failed'])}"
    )
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
