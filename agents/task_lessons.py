"""Crash-atomic cross-task lessons memory for reducing repeat Terraform/pytest failures."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile

from agents.config import PATHS

logger = logging.getLogger(__name__)

_DEFAULT_BASELINE_LESSONS: tuple[tuple[str, str], ...] = (
    (
        "validation",
        "ALWAYS call validate_task_local(task_directory) after writing files and verify every "
        "student-facing variable in session.json appears in instruction.md.",
    ),
    (
        "serverless",
        "Prefer google_cloud_run_v2_service with lightweight pre-built container images for fast (~15-20s) "
        "serverless tasks; if using google_cloudfunctions2_function, clean up side-effect gcf-v2-sources-* "
        "buckets and Artifact Registry images in test_06_cleanup.py.",
    ),
    (
        "wrong_answer",
        "wrong_answer.tf MUST deploy cleanly in GCP (pass validate_tf_local) "
        "with the same resource names as answer.tf, changing only a property asserted by test_05_check.py.",
    ),
    (
        "deletion_flags",
        "Always set force_destroy = true on google_storage_bucket (never retention_policy { is_locked = true }), "
        "delete_contents_on_destroy = true on google_bigquery_dataset, deletion_protection = false on "
        "google_sql_database_instance, and allow_stopping_for_update = true on google_compute_instance.",
    ),
    (
        "firestore",
        "Always use a randomized named database on google_firestore_database (name = \"{{database_id}}\", "
        "deletion_policy = \"DELETE\") — NEVER name = \"(default)\" or deletion_policy = \"ABANDON\"; "
        "set skip_wait = true on google_firestore_field to avoid 10+ min backend waits.",
    ),
    (
        "timeout",
        "Prefer fast-provisioning GCP services (<90s Terraform apply/destroy); avoid slow "
        "google_sql_database_instance or google_container_cluster (GKE) in BEGINNER tasks.",
    ),
    (
        "iam",
        "NEVER use google_project_iam_policy, google_project_iam_binding, or Cloud KMS "
        "keyrings/keys in reused Project B. Use additive *_iam_member bindings and task-scoped "
        "google_service_account (account_id 6-30 lowercase [a-z0-9-]). Enable required task APIs "
        "in setup.tf via google_project_service with disable_on_destroy = false and disable_dependent_services = false.",
    ),
    (
        "instruction",
        "instruction.md MUST be a 3-section Google Cloud Console guide (## Overview or ## Diagnosis, "
        "## Step-by-Step Guide (Google Cloud Console), ## Verify Before Submitting) with 0 copy-paste "
        "gcloud CLI solutions, and NEVER tell students to write/deploy Terraform unless teaching Terraform.",
    ),
    (
        "archetypes",
        "Use `modify`/`debug` archetypes when pre-creating broken GCP resources: put initial resources in "
        "setup.tf, poll readiness in test_02_ready.py, set \"answer_mode\": \"update_setup\" in session.json, "
        "and use optional test_04_challenge.py (live trigger) before test_05_check.py.",
    ),
    (
        "vpc",
        "NEVER touch the default VPC; always set auto_create_subnetworks = false on google_compute_network, "
        "use google_compute_firewall with priority/direction/target_tags, delete firewalls/routes/subnets before "
        "deleting google_compute_network in test_06_cleanup.py, and NEVER emit if __name__ == '__main__' blocks.",
    ),
)


@dataclass
class LessonEntry:
    """Single generalized engineering pitfall persisted across rule-builder runs."""

    category: str
    text: str
    hits: int = 1
    pinned: bool = False
    last_seen: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def distill_lessons_from_failure(
    stage: str, reason: str, raw_output: str = ""
) -> list[tuple[str, str]]:
    """Extract compact generalizable lessons from a failure signature ($0 deterministic)."""
    combined = f"{reason}\n{raw_output}"
    extracted: list[tuple[str, str]] = []

    if "variable placeholder" in combined or "instruction.md missing" in combined:
        extracted.append(
            (
                "instruction",
                "Ensure instruction.md includes every session.json variable placeholder "
                "using exact {{var_name}} Jinja syntax and specifies all graded attributes.",
            )
        )
    if "falsely PASSED on wrong_answer.tf" in combined:
        extracted.append(
            (
                "wrong_answer",
                "test_05_check.py MUST inspect the specific misconfigured property in wrong_answer.tf "
                "using google-cloud-* Python SDKs so weak/incorrect student configurations always fail.",
            )
        )
    if "timed out" in combined.lower() or "timeout" in combined.lower():
        extracted.append(
            (
                "timeout",
                "Avoid slow >300s provisioning resources (such as Cloud SQL or GKE clusters) "
                "that exceed automated grader waits.",
            )
        )
    if "forbidden" in combined.lower() and (".tf" in combined.lower() or "test_" in combined.lower()):
        extracted.append(
            (
                "instruction",
                "Keep instruction.md strictly student-facing: NEVER mention test_01..test_06, "
                "setup.tf, answer.tf, wrong_answer.tf, session.json, or pytest.",
            )
        )
    if "gcloud" in combined.lower() and "cli" in combined.lower():
        extracted.append(
            (
                "instruction",
                "instruction.md MUST be a Google Cloud Console step-by-step guide with ZERO copy-paste "
                "gcloud CLI solution commands; test_*.py MUST use pure google-cloud-* Python SDKs.",
            )
        )
    if (
        "google_project_iam_policy" in combined
        or "google_project_iam_binding" in combined
        or "google_kms_" in combined
    ):
        extracted.append(
            (
                "iam",
                "NEVER use google_project_iam_policy, google_project_iam_binding, "
                "or Cloud KMS keyrings/keys in reused Project B; use additive *_iam_member bindings only.",
            )
        )
    if "google_project_service" in combined and "disable_on_destroy" in combined:
        extracted.append(
            (
                "iam",
                "Every google_project_service in setup.tf MUST set disable_on_destroy = false "
                "and disable_dependent_services = false so terraform destroy never disables APIs on a reused project.",
            )
        )
    if (
        "terraform validate" in combined.lower()
        or "terraform fmt" in combined.lower()
        or "hcl2" in combined.lower()
        or "unused variable" in combined.lower()
    ):
        extracted.append(
            (
                "terraform",
                "Run validate_tf_local on answer.tf, wrong_answer.tf, and setup.tf "
                "to eliminate Terraform syntax, fmt, schema, and policy errors before finishing.",
            )
        )
    if (
        "test_06_cleanup" in combined
        or "Error deleting" in combined
        or "BucketNotEmpty" in combined
        or "already exists" in combined.lower()
        or "in use by another resource" in combined.lower()
    ):
        extracted.append(
            (
                "cleanup",
                "Ensure test_06_cleanup.py follows strict 3-stage Terraform-first idempotent ordering: "
                "pre-destroy data clear -> destroy_task_infra(json_input) -> post-destroy google-cloud-* SDK cleanup "
                "(ignoring NotFound) for all create-task student resources and VPC firewalls/routes/subnets.",
            )
        )
    if (
        "hardcodes static" in combined
        or "cross-task" in combined.lower()
        or "terraform_remote_state" in combined.lower()
        or "randomization" in combined.lower()
    ):
        extracted.append(
            (
                "independence",
                "Parameterize every GCP physical resource name via lowercase [a-z0-9-] randomized "
                "session.json {{variables}} ({{random_name()}}-{{random_number(100,999)}}) with zero "
                "hardcoded project IDs/regions/zones or cross-task references.",
            )
        )
    if (
        "auto_create_subnetworks" in combined
        or "default vpc" in combined.lower()
        or "if __name__ == '__main__'" in combined
        or "strictundefined" in combined.lower()
    ):
        extracted.append(
            (
                "vpc",
                "Always set auto_create_subnetworks = false on google_compute_network, never touch the "
                "default VPC, store randomized resource names (not runtime self-links) in session.json, "
                "and never emit if __name__ == '__main__' sample blocks in test_*.py.",
            )
        )
    return extracted


class TaskLessonsMemory:
    """Crash-atomic persistent store of concise cross-task pitfalls."""

    def __init__(self, memory_file: Path | str | None = None, *, max_lessons: int = 15) -> None:
        self.memory_file = Path(memory_file) if memory_file else (PATHS.game_root / "task_lessons.json")
        self.max_lessons = max_lessons
        self.lessons: list[LessonEntry] = []
        self._load()
        self._ensure_baselines()

    def _load(self) -> None:
        if not self.memory_file.exists():
            return
        try:
            payload = json.loads(self.memory_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = self.memory_file.with_name(f"{self.memory_file.name}.corrupt.{stamp}")
            try:
                shutil.copy2(self.memory_file, backup)
                logger.warning("Backed up corrupted lessons memory to %s (%s)", backup, exc)
            except OSError:
                pass
            return
        except OSError:
            return
        raw_items = payload.get("lessons", []) if isinstance(payload, dict) else []
        loaded: list[LessonEntry] = []
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("text"):
                continue
            loaded.append(
                LessonEntry(
                    category=str(item.get("category", "general")),
                    text=_normalize_text(str(item["text"])),
                    hits=int(item.get("hits", 1)),
                    pinned=bool(item.get("pinned", False)),
                    last_seen=str(item.get("last_seen", datetime.now(timezone.utc).isoformat())),
                )
            )
        self.lessons = loaded

    def _ensure_baselines(self) -> None:
        changed = False
        existing_keys = {entry.text.lower() for entry in self.lessons}
        for cat, text in _DEFAULT_BASELINE_LESSONS:
            norm = _normalize_text(text)
            if norm.lower() not in existing_keys:
                self.lessons.append(LessonEntry(category=cat, text=norm, hits=1, pinned=True))
                existing_keys.add(norm.lower())
                changed = True
        if changed:
            self._prune()
            self.save()

    def _prune(self) -> None:
        if len(self.lessons) <= self.max_lessons:
            return
        pinned = [entry for entry in self.lessons if entry.pinned]
        dynamic = sorted(
            (entry for entry in self.lessons if not entry.pinned),
            key=lambda e: (e.hits, e.last_seen),
            reverse=True,
        )
        keep_dynamic = max(0, self.max_lessons - len(pinned))
        self.lessons = (pinned[: self.max_lessons] + dynamic[:keep_dynamic])[: self.max_lessons]

    def save(self) -> None:
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "lessons": [asdict(entry) for entry in self.lessons],
        }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.memory_file.parent),
                prefix=f".{self.memory_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(payload, tmp, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.memory_file)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def record_lesson(self, category: str, text: str, *, save: bool = True) -> LessonEntry:
        norm = _normalize_text(text)
        now = datetime.now(timezone.utc).isoformat()
        for entry in self.lessons:
            if entry.text.lower() == norm.lower():
                entry.hits += 1
                entry.last_seen = now
                if save:
                    self.save()
                return entry
        new_entry = LessonEntry(category=category, text=norm, hits=1, pinned=False, last_seen=now)
        self.lessons.append(new_entry)
        self._prune()
        if save:
            self.save()
        return new_entry

    def record_from_failure(
        self, stage: str, reason: str, raw_output: str = ""
    ) -> list[LessonEntry]:
        """Distill and persist generalizable lessons from a failure."""
        extracted = distill_lessons_from_failure(stage, reason, raw_output)
        recorded: list[LessonEntry] = []
        for cat, lesson in extracted:
            recorded.append(self.record_lesson(cat, lesson, save=False))
        if recorded:
            self.save()
        return recorded

    def format_for_prompt(self, limit: int = 10) -> str:
        """Render top lessons as a concise prompt section for Generator/Fixer agents."""
        if not self.lessons:
            return ""
        pinned = [e for e in self.lessons if e.pinned]
        dynamic = sorted(
            (e for e in self.lessons if not e.pinned),
            key=lambda e: (e.hits, e.last_seen),
            reverse=True,
        )
        selected = (pinned + dynamic)[:limit]
        lines = [f"- [{entry.category}] {entry.text}" for entry in selected]
        return "=== LEARNED PITFALLS (AVOID REPEATING THESE) ===\n" + "\n".join(lines)
