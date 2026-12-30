"""Task deduplication, Terraform HCL resource fingerprinting, curriculum balancing, and Vertex AI embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, Any

import hcl2

if TYPE_CHECKING:
    from agents.gcp_task_idea_agent import GcpTaskConcept

logger = logging.getLogger(__name__)

CURRICULUM_SERVICES: tuple[str, ...] = (
    "storage",
    "pubsub",
    "run",
    "compute",
    "dns",
    "cloudbuild",
    "firestore",
    "secretmanager",
    "scheduler",
    "eventarc",
    "logging",
    "monitoring",
    "vpc",
    "iam",
    "artifactregistry",
    "bigquery",
    "cloudtasks",
    "workflows",
)

_VPC_COMPUTE_RESOURCES = frozenset(
    {
        "google_compute_network",
        "google_compute_subnetwork",
        "google_compute_firewall",
        "google_compute_route",
        "google_compute_router",
        "google_compute_router_nat",
        "google_compute_address",
        "google_compute_global_address",
        "google_vpc_access_connector",
    }
)

_TF_RESOURCE_PREFIX_ALIASES: tuple[tuple[str, str], ...] = (
    ("google_storage_", "storage"),
    ("google_pubsub_", "pubsub"),
    ("google_cloud_run_", "run"),
    ("google_cloudfunctions2_", "cloudfunctions"),
    ("google_cloudfunctions_", "cloudfunctions"),
    ("google_firestore_", "firestore"),
    ("google_secret_manager_", "secretmanager"),
    ("google_cloud_scheduler_", "scheduler"),
    ("google_eventarc_", "eventarc"),
    ("google_logging_", "logging"),
    ("google_monitoring_", "monitoring"),
    ("google_service_account", "iam"),
    ("google_project_iam_", "iam"),
    ("google_artifact_registry_", "artifactregistry"),
    ("google_bigquery_", "bigquery"),
    ("google_cloud_tasks_", "cloudtasks"),
    ("google_workflows_", "workflows"),
    ("google_dns_", "dns"),
    ("google_cloudbuild_", "cloudbuild"),
    ("google_compute_", "compute"),
    ("google_sql_", "sql"),
)

_SERVICE_ALIASES = {
    "gcs": "storage",
    "cloudstorage": "storage",
    "cloudrun": "run",
    "functions": "cloudfunctions",
    "cloudfunction": "cloudfunctions",
    "cloudarmor": "compute",
    "armor": "compute",
    "gce": "compute",
    "clouddns": "dns",
    "build": "cloudbuild",
    "secretsmanager": "secretmanager",
    "cloudscheduler": "scheduler",
    "cloudlogging": "logging",
    "cloudmonitoring": "monitoring",
    "serviceaccount": "iam",
    "bq": "bigquery",
    "tasks": "cloudtasks",
}

_STOPWORDS = frozenset(
    {
        "gcp",
        "google",
        "cloud",
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "using",
        "use",
        "create",
        "configure",
        "setup",
        "set",
        "basic",
        "simple",
        "beginner",
        "intermediate",
        "advanced",
        "task",
        "game",
        "challenge",
        "terraform",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PREFIX_NUM_RE = re.compile(r"^(\d+)_")


def _tf_type_to_service(tf_type: str) -> str | None:
    if not tf_type.startswith("google_"):
        return None
    if tf_type in _VPC_COMPUTE_RESOURCES:
        return "vpc"
    for prefix, svc in _TF_RESOURCE_PREFIX_ALIASES:
        if tf_type.startswith(prefix):
            return svc
    parts = tf_type.split("_")
    if len(parts) >= 2:
        return _SERVICE_ALIASES.get(parts[1].lower(), parts[1].lower())
    return None


def extract_tf_fingerprint(task_dir: Path) -> tuple[list[str], list[str]]:
    """Extract sorted unique Terraform resource types and canonical GCP services from a task directory."""
    resource_types: set[str] = set()
    services: set[str] = set()

    for filename in ("setup.tf", "answer.tf"):
        tf_path = task_dir / filename
        if not tf_path.exists():
            continue
        raw = tf_path.read_text(encoding="utf-8")
        if not raw.strip():
            continue
        sanitized = re.sub(r"\{\{.*?\}\}", "placeholder", raw)
        sanitized = re.sub(r"\{%.*?%\}", "", sanitized)
        try:
            parsed = hcl2.loads(sanitized)
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        for res_block in parsed.get("resource") or []:
            if not isinstance(res_block, dict):
                continue
            for rtype in res_block.keys():
                if isinstance(rtype, str) and rtype:
                    clean_rtype = rtype.strip('"')
                    resource_types.add(clean_rtype)
                    mapped = _tf_type_to_service(clean_rtype)
                    if mapped:
                        services.add(mapped)

    return sorted(resource_types), sorted(services)


def format_concept_for_embedding(entry: dict[str, Any]) -> str:
    """Format a concept dictionary cleanly for embedding similarity comparison."""
    concept = str(entry.get("concept", ""))
    tags = ", ".join(str(t) for t in (entry.get("tags") or []))
    services = ", ".join(str(s) for s in (entry.get("gcp_services") or []))
    tf_types = ", ".join(str(r) for r in (entry.get("tf_resource_types") or []))
    description = str(entry.get("description", ""))
    variations = entry.get("variations") or []
    first_title = ""
    first_obj = ""
    if variations and isinstance(variations[0], dict):
        first_title = str(variations[0].get("title", ""))
        first_obj = str(variations[0].get("objective", ""))
    parts = [
        f"Concept: {concept}",
        f"Services: {services}" if services else "",
        f"Tags: {tags}" if tags else "",
        f"Terraform Resources: {tf_types}" if tf_types else "",
        f"Title: {first_title}" if first_title else "",
        f"Objective: {first_obj}" if first_obj else "",
        f"Description: {description}" if description else "",
    ]
    return "\n".join(p for p in parts if p)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors safely."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VertexEmbedder:
    """Vertex AI text embedder (Project A) defaulting to gemini-embedding-001."""

    def __init__(
        self,
        model_id: str | None = None,
        dimensions: int = 768,
        location: str | None = None,
    ) -> None:
        from agents.config import ADK_CONFIG

        self.model_id = model_id or ADK_CONFIG.embedding_model_id
        self.dimensions = dimensions
        resolved_loc = (location or ADK_CONFIG.location or "").strip()
        if not resolved_loc or resolved_loc.lower() == "global":
            resolved_loc = os.getenv("ADK_EMBEDDING_LOCATION", "us-central1").strip() or "us-central1"
        self.location = resolved_loc
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from agents.config import ADK_CONFIG

            self._client = genai.Client(
                vertexai=True,
                project=ADK_CONFIG.project_id,
                location=self.location,
            )
        return self._client

    def embed(
        self,
        text: str,
        *,
        usage_tracker: Any | None = None,
        task_id: str = "embedding",
    ) -> list[float] | None:
        """Return an embedding vector via Vertex AI google-genai, or None if text is empty."""
        if not text.strip():
            return None
        truncated = text[:8000]
        response = self._get_client().models.embed_content(
            model=self.model_id,
            contents=truncated,
        )
        if usage_tracker is not None and hasattr(usage_tracker, "record_embedding_call"):
            toks = max(1, len(truncated) // 4)
            usage_tracker.record_embedding_call(
                task_id=task_id, model_id=self.model_id, input_tokens=toks
            )
        embeddings = getattr(response, "embeddings", None) or []
        if embeddings and getattr(embeddings[0], "values", None):
            return [float(x) for x in embeddings[0].values]
        raise RuntimeError(
            f"Vertex AI embedding model '{self.model_id}' returned an invalid embedding payload."
        )


def _call_embed(
    embedder: Any,
    text: str,
    *,
    usage_tracker: Any | None = None,
    task_id: str = "embedding",
) -> list[float] | None:
    """Invoke embedder.embed while remaining compatible with 1-arg test stubs."""
    if usage_tracker is not None:
        try:
            return embedder.embed(text, usage_tracker=usage_tracker, task_id=task_id)
        except TypeError:
            pass
    return embedder.embed(text)


class EmbeddingStore:
    """Persistent SHA-256 keyed vector cache stored beside task_ideas_memory.json."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self._vectors: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._vectors = data
        except json.JSONDecodeError as exc:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = self.store_path.with_name(f"{self.store_path.name}.corrupt.{stamp}")
            try:
                shutil.copy2(self.store_path, backup)
                logger.warning("Backed up corrupted embedding store to %s (%s)", backup, exc)
            except OSError:
                pass
            self._vectors = {}
        except OSError:
            self._vectors = {}

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self._vectors, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.store_path.parent,
                prefix=f".{self.store_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.store_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_or_compute(
        self,
        key: str,
        text: str,
        embedder: Any,
        *,
        usage_tracker: Any | None = None,
        task_id: str = "embedding",
    ) -> list[float] | None:
        """Return cached embedding if text hash matches; otherwise compute via embedder and cache."""
        digest = self._text_hash(text)
        cached = self._vectors.get(key)
        if isinstance(cached, dict) and cached.get("hash") == digest:
            emb = cached.get("embedding")
            if isinstance(emb, list) and emb:
                return [float(x) for x in emb]

        if embedder is None:
            return None
        vector = _call_embed(embedder, text, usage_tracker=usage_tracker, task_id=task_id)
        if vector is not None:
            self._vectors[key] = {"hash": digest, "embedding": vector}
            self.save()
        return vector


def _normalize_service_token(raw: str) -> str:
    token = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    return _SERVICE_ALIASES.get(token, token)


def compute_service_coverage(
    generated_ideas: dict[str, dict[str, Any]],
    extra_task_roots: tuple[Path, ...] = (),
) -> dict[str, int]:
    """Count how many existing tasks cover each service in CURRICULUM_SERVICES."""
    counts: dict[str, int] = {svc: 0 for svc in CURRICULUM_SERVICES}

    def _credit_services(services: set[str]) -> None:
        for svc in services:
            norm = _normalize_service_token(svc)
            if norm in counts:
                counts[norm] += 1

    for entry in generated_ideas.values():
        if not isinstance(entry, dict):
            continue
        found: set[str] = set()
        for svc in entry.get("gcp_services") or []:
            found.add(str(svc))
        for rtype in entry.get("tf_resource_types") or []:
            mapped = _tf_type_to_service(str(rtype))
            if mapped:
                found.add(mapped)
        for tag in entry.get("tags") or []:
            norm_tag = _normalize_service_token(str(tag))
            if norm_tag in counts:
                found.add(norm_tag)
        _credit_services(found)

    for root in extra_task_roots:
        if not root.exists():
            continue
        candidate_dirs: list[Path] = []
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith((".", "__")):
                continue
            if (child / "session.json").exists():
                candidate_dirs.append(child)
            else:
                for nested in sorted(child.iterdir()):
                    if nested.is_dir() and (nested / "session.json").exists():
                        candidate_dirs.append(nested)
        for task_dir in candidate_dirs:
            _, svcs = extract_tf_fingerprint(task_dir)
            found = set(svcs)
            for tok in _TOKEN_RE.findall(task_dir.name.lower()):
                if tok in counts:
                    found.add(tok)
            _credit_services(found)

    return counts


def pick_underrepresented_services(coverage: dict[str, int], limit: int = 6) -> list[str]:
    """Return up to `limit` curriculum services sorted by lowest coverage count."""
    ordered = sorted(
        coverage.items(),
        key=lambda kv: (
            kv[1],
            CURRICULUM_SERVICES.index(kv[0]) if kv[0] in CURRICULUM_SERVICES else 999,
        ),
    )
    return [svc for svc, _ in ordered[:limit]]


def _extract_prefix_num(task_id: str) -> int | None:
    match = _PREFIX_NUM_RE.match(task_id.strip())
    return int(match.group(1)) if match else None


_SAFE_TASK_ID_RE = re.compile(r"^\d{3,}_[a-z0-9_]+$")


def _sanitize_task_slug(raw_task_id: str, difficulty: str) -> str:
    slug = re.sub(r"^\d+_+", "", raw_task_id.strip())
    slug = re.sub(r"[^a-z0-9_]+", "_", slug.lower()).strip("_")
    return slug or f"task_{difficulty.lower()}"


def allocate_unique_task_ids(concept: GcpTaskConcept, used_ids: set[str]) -> GcpTaskConcept:
    """Ensure every variation task_id uses a safe sanitized slug and an unused numeric prefix."""
    used_nums = {n for tid in used_ids if (n := _extract_prefix_num(tid)) is not None}

    candidate_ids = [v.task_id for v in concept.variations]
    candidate_nums = [_extract_prefix_num(tid) for tid in candidate_ids]
    all_safe = all(_SAFE_TASK_ID_RE.fullmatch(tid) for tid in candidate_ids)
    has_collision = (
        any(tid in used_ids for tid in candidate_ids)
        or any(num is not None and num in used_nums for num in candidate_nums)
        or len(set(candidate_ids)) != len(candidate_ids)
        or any(num is None for num in candidate_nums)
        or len(set(n for n in candidate_nums if n is not None)) != len(candidate_ids)
    )
    if not has_collision and all_safe:
        return concept

    next_num = max(used_nums, default=0) + 1
    updated = []
    for var, existing_num in zip(concept.variations, candidate_nums):
        slug = _sanitize_task_slug(var.task_id, var.difficulty)
        if not has_collision and existing_num is not None:
            new_id = f"{existing_num:03d}_{slug}"
        else:
            new_id = f"{next_num:03d}_{slug}"
            next_num += 1
        updated.append(var.model_copy(update={"task_id": new_id}))
    return concept.model_copy(update={"variations": updated})


def _normalize_title(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _concept_tokens(entry: dict[str, Any]) -> set[str]:
    parts: list[str] = [
        str(entry.get("concept", "")),
        " ".join(str(t) for t in (entry.get("tags") or [])),
        " ".join(str(s) for s in (entry.get("gcp_services") or [])),
    ]
    variations = entry.get("variations") or []
    if variations and isinstance(variations[0], dict):
        parts.append(str(variations[0].get("title", "")))
    tokens = set(_TOKEN_RE.findall(" ".join(parts).lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


@dataclass(frozen=True)
class NoveltyCheckResult:
    is_novel: bool
    reason: str
    matched_concept: str | None = None
    similarity_score: float = 0.0
    needs_judge: bool = False
    top_matches: tuple[dict[str, Any], ...] = ()


def _summarize_match_entry(existing_title: str, entry: dict[str, Any], sim: float) -> dict[str, Any]:
    variations = entry.get("variations") or []
    first_var = variations[0] if variations and isinstance(variations[0], dict) else {}
    return {
        "concept": existing_title,
        "similarity": round(float(sim), 4),
        "gcp_services": list(entry.get("gcp_services") or []),
        "tf_resource_types": list(entry.get("tf_resource_types") or []),
        "tags": list(entry.get("tags") or []),
        "title": str(first_var.get("title") or ""),
        "task_type": str(first_var.get("task_type") or ""),
        "objective": str(first_var.get("objective") or ""),
        "description": str(entry.get("description") or ""),
    }


def evaluate_concept_novelty(
    candidate: GcpTaskConcept,
    *,
    existing_entries: dict[str, dict[str, Any]],
    embedder: Any | None = None,
    embedding_store: EmbeddingStore | None = None,
    cosine_threshold: float = 0.92,
    gray_zone_low: float | None = None,
    top_k: int = 3,
    jaccard_threshold: float = 0.65,
    usage_tracker: Any | None = None,
    task_id: str = "embedding",
) -> NoveltyCheckResult:
    """Reject exact duplicates, high lexical-overlap ideas, or high cosine-similarity concepts.

    When ``gray_zone_low`` is provided (e.g. ``0.85`` with ``cosine_threshold=0.96``),
    candidates whose top-1 cosine falls in ``[gray_zone_low, cosine_threshold)`` return
    ``needs_judge=True`` along with ``top_matches`` (top-K nearest existing entries) for
    the ADK ``GcpTaskNoveltyJudgeAgent`` to decide.
    """
    if not existing_entries:
        return NoveltyCheckResult(is_novel=True, reason="No existing concepts in memory")

    candidate_dict = candidate.model_dump()
    cand_norm_title = _normalize_title(candidate.concept)
    cand_tokens = _concept_tokens(candidate_dict)

    for key, entry in existing_entries.items():
        if not isinstance(entry, dict):
            continue
        existing_title = str(entry.get("concept") or key)
        if _normalize_title(existing_title) == cand_norm_title:
            return NoveltyCheckResult(
                is_novel=False,
                reason=f"Duplicate concept name matches '{existing_title}'",
                matched_concept=existing_title,
                similarity_score=1.0,
            )

        existing_tokens = _concept_tokens(entry)
        if cand_tokens and existing_tokens:
            union = cand_tokens | existing_tokens
            jaccard = len(cand_tokens & existing_tokens) / len(union)
            if jaccard >= jaccard_threshold:
                return NoveltyCheckResult(
                    is_novel=False,
                    reason=(
                        f"High topic/keyword overlap ({jaccard:.2f} >= {jaccard_threshold:.2f}) "
                        f"with '{existing_title}'"
                    ),
                    matched_concept=existing_title,
                    similarity_score=jaccard,
                )

    scored_matches: list[tuple[float, str, dict[str, Any]]] = []
    if embedder is not None:
        cand_text = format_concept_for_embedding(candidate_dict)
        cand_vec = _call_embed(embedder, cand_text, usage_tracker=usage_tracker, task_id=task_id)
        if cand_vec is not None:
            for key, entry in existing_entries.items():
                if not isinstance(entry, dict):
                    continue
                existing_title = str(entry.get("concept") or key)
                existing_text = format_concept_for_embedding(entry)
                if embedding_store is not None:
                    try:
                        existing_vec = embedding_store.get_or_compute(
                            key,
                            existing_text,
                            embedder,
                            usage_tracker=usage_tracker,
                            task_id=task_id,
                        )
                    except TypeError:
                        existing_vec = embedding_store.get_or_compute(key, existing_text, embedder)
                else:
                    existing_vec = _call_embed(
                        embedder, existing_text, usage_tracker=usage_tracker, task_id=task_id
                    )
                if existing_vec is None:
                    continue
                sim = cosine_similarity(cand_vec, existing_vec)
                scored_matches.append((sim, existing_title, entry))

    scored_matches.sort(key=lambda item: item[0], reverse=True)
    max_sim = scored_matches[0][0] if scored_matches else 0.0
    max_match = scored_matches[0][1] if scored_matches else None
    top_matches = tuple(
        _summarize_match_entry(title, entry, sim)
        for sim, title, entry in scored_matches[: max(1, top_k)]
    )

    if max_match is not None and max_sim >= cosine_threshold:
        return NoveltyCheckResult(
            is_novel=False,
            reason=(
                f"Semantically too similar (cosine={max_sim:.2f} >= {cosine_threshold:.2f}) "
                f"to '{max_match}'"
            ),
            matched_concept=max_match,
            similarity_score=max_sim,
            needs_judge=False,
            top_matches=top_matches,
        )

    if (
        gray_zone_low is not None
        and max_match is not None
        and max_sim >= gray_zone_low
    ):
        return NoveltyCheckResult(
            is_novel=False,
            reason=(
                f"Borderline similarity (cosine={max_sim:.2f} in "
                f"[{gray_zone_low:.2f}, {cosine_threshold:.2f})) to '{max_match}'; "
                "requires NoveltyJudgeAgent review"
            ),
            matched_concept=max_match,
            similarity_score=max_sim,
            needs_judge=True,
            top_matches=top_matches,
        )

    return NoveltyCheckResult(
        is_novel=True,
        reason="Concept is sufficiently distinct",
        matched_concept=max_match,
        similarity_score=max_sim,
        needs_judge=False,
        top_matches=top_matches,
    )
