"""Task idea generation logic using Google ADK with semantic deduplication & coverage balancing."""
from __future__ import annotations

from collections.abc import Iterable
import inspect
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any
import uuid

from pydantic import ValidationError

from agents.gcp_curriculum_planner_agent import CurriculumSlot
from agents.gcp_task_idea_agent import (
    GcpTaskConcept,
    TaskIdeasMemory,
    clear_last_saved_concept,
    get_last_saved_concept,
)
from agents.gcp_task_novelty_judge_agent import (
    NoveltyJudgment,
    judge_concept_novelty,
)
from agents.task_dedup import (
    CURRICULUM_SERVICES,
    EmbeddingStore,
    allocate_unique_task_ids,
    compute_service_coverage,
    evaluate_concept_novelty,
    pick_underrepresented_services,
)

logger = logging.getLogger(__name__)


_VALID_ARCHETYPES: tuple[str, ...] = ("create", "modify", "debug")

_TOPIC_SYNONYMS: dict[str, tuple[str, ...]] = {
    "gcs": ("gcs", "cloud storage", "storage bucket", "gcs bucket"),
    "storage": ("gcs", "cloud storage", "storage bucket", "gcs bucket"),
    "pubsub": ("pubsub", "pub/sub", "pub-sub", "topic", "subscription", "dead-letter", "dlq"),
    "dlq": ("dlq", "dead-letter", "dead letter"),
    "run": ("cloud run", "cloudrun", "cloud_run", "cloud run service", "cloud run job"),
    "cloudfunctions": ("cloud functions", "cloudfunctions", "cloud function", "gcf", "gen 2"),
    "firestore": ("firestore", "cloud firestore", "native mode", "collection"),
    "secretmanager": ("secret manager", "secretmanager", "secret-manager", "secret"),
    "scheduler": ("cloud scheduler", "scheduler", "cron", "scheduled job"),
    "eventarc": ("eventarc", "eventarc trigger", "trigger"),
    "logging": ("cloud logging", "logging", "log sink", "log router", "log metric"),
    "monitoring": ("cloud monitoring", "monitoring", "alert policy", "uptime check"),
    "vpc": ("vpc", "subnet", "subnetwork", "firewall", "vpc route", "custom vpc"),
    "subnet": ("subnet", "subnetwork", "subnets", "vpc"),
    "firewall": ("firewall", "firewall rule", "vpc firewall", "ingress", "egress"),
    "iam": ("iam", "service account", "service-account", "custom role", "iam member"),
    "sa": ("service account", "service-account", "iam"),
    "artifactregistry": ("artifact registry", "artifactregistry", "gar", "docker repository"),
    "bq": ("bigquery", "bq", "dataset", "table"),
    "bigquery": ("bigquery", "bq", "dataset", "table"),
    "cloudtasks": ("cloud tasks", "cloudtasks", "task queue", "queue"),
    "workflows": ("workflows", "cloud workflows", "workflow"),
    "compute": ("compute engine", "cloud armor", "security policy", "instance template", "health check", "url map", "backend service"),
    "dns": ("cloud dns", "dns managed zone", "private dns", "dns record", "dns policy"),
    "cloudbuild": ("cloud build", "cloudbuild", "build trigger"),
}

_DIRECTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "access", "advanced", "also", "and", "any", "are", "avoid", "basic",
        "beginner", "build", "can", "challenge", "cloud", "concept", "concepts",
        "configuration", "configure", "create", "database", "debug", "direction",
        "directions", "each", "easy", "engaging", "except", "exclude", "exercise",
        "exercises", "fast", "feature", "features", "fix", "focus", "for", "from",
        "fun", "game", "gcp", "generate", "give", "google", "guided", "hands",
        "hard", "have", "how", "idea", "ideas", "initial", "interactive",
        "intermediate", "into", "lab", "labs", "learn", "learner", "like",
        "logging", "make", "management", "mission", "missions", "modify",
        "monitoring", "more", "must", "need", "networking", "never", "new", "not",
        "only", "please", "policy", "practice", "project", "real", "realistic",
        "related", "resource", "resources", "rule", "rules", "sandbox", "scenario",
        "scenarios", "security", "service", "services", "short", "should", "simple",
        "some", "storage", "strictly", "student", "students", "such", "task",
        "tasks", "terraform", "that", "the", "their", "them", "this", "topic",
        "topics", "troubleshoot", "troubleshooting", "use", "using", "want", "with",
        "without", "work", "you", "your",
    }
)

_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:avoid|exclude|excluding|without|never\s+use|do\s+not\s+(?:use|include|cover)|not|no)\s+"
    r"([a-z0-9][a-z0-9_-]*(?:\s+(?:or|and)\s+[a-z0-9][a-z0-9_-]*)*)",
    re.IGNORECASE,
)

_UNFEASIBLE_GCP_IDEA_RE = re.compile(
    r"\b(?:cloud\s*kms|kms\s+key\s*ring|crypto\s*key|organization\s+policy|org\s+policy|"
    r"folder\s+iam|billing\s+account|custom\s+domain|managed\s+ssl|dns\s+validation|"
    r"google_project_iam_policy|google_project_iam_binding|"
    r"direct\s+vpc(?:\s+egress)?|serverless\s+vpc\s+access)\b",
    re.IGNORECASE,
)


def parse_focus_services(raw: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse comma/semicolon-separated focus services/topics into a normalized unique tuple."""
    if raw is None:
        return ()
    parts: list[str] = []
    if isinstance(raw, str):
        raw_items = re.split(r"[,;\n]+", raw)
    else:
        raw_items = []
        for entry in raw:
            raw_items.extend(re.split(r"[,;\n]+", str(entry)))
    seen: set[str] = set()
    for item in raw_items:
        cleaned = re.sub(r"\s+", " ", item.strip().lower())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            parts.append(cleaned)
    return tuple(parts)


def _expand_topic_terms(term: str) -> tuple[str, ...]:
    norm = re.sub(r"\s+", " ", term.strip().lower())
    if not norm:
        return ()
    variants = {norm, norm.replace("-", " "), norm.replace("_", " "), norm.replace(" ", "")}
    singular = norm[:-1] if len(norm) > 3 and norm.endswith("s") and not norm.endswith("ss") else ""
    if singular:
        variants.add(singular)
    for key in (norm, norm.replace("-", " "), norm.replace("_", " "), singular):
        if key and key in _TOPIC_SYNONYMS:
            variants.update(_TOPIC_SYNONYMS[key])
    return tuple(sorted(v for v in variants if v))


def _candidate_search_blob(candidate: GcpTaskConcept) -> str:
    chunks: list[str] = [
        str(candidate.concept or ""),
        str(candidate.description or ""),
        " ".join(str(t) for t in (candidate.tags or [])),
    ]
    for var in (candidate.variations or [])[:1]:
        chunks.append(str(getattr(var, "task_id", "") or ""))
        chunks.append(str(getattr(var, "title", "") or ""))
        chunks.append(str(getattr(var, "objective", "") or ""))
        chunks.append(" ".join(str(s) for s in (getattr(var, "key_skills", None) or [])))
    return " ".join(chunks).lower()


def _candidate_primary_blob(candidate: GcpTaskConcept) -> str:
    """Narrow search blob (concept, tags, primary task_id & title) for hard-avoid service checks."""
    chunks: list[str] = [
        str(candidate.concept or ""),
        " ".join(str(t) for t in (candidate.tags or [])),
    ]
    for var in (candidate.variations or [])[:1]:
        chunks.append(str(getattr(var, "task_id", "") or ""))
        chunks.append(str(getattr(var, "title", "") or ""))
    return " ".join(chunks).lower()


def _term_matches_blob(term: str, blob: str) -> bool:
    norm = re.sub(r"\s+", " ", term.strip().lower())
    # Use strict curated synonyms when available so generic English tokens like "run"/"storage"/"route" never false-match.
    variants = _TOPIC_SYNONYMS.get(norm) or _expand_topic_terms(term)
    for variant in variants:
        if re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", blob):
            return True
    return False


def _extract_direction_keywords(direction: str) -> tuple[str, ...]:
    positive_text = _NEGATED_CLAUSE_RE.sub(" ", direction.lower())
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", positive_text)
    keywords: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 3 and tok not in {"sa", "bq"}:
            continue
        if tok in _DIRECTION_STOPWORDS or tok.isdigit():
            continue
        if tok not in seen:
            seen.add(tok)
            keywords.append(tok)
    return tuple(keywords)


def check_direction_alignment(
    candidate: GcpTaskConcept,
    *,
    focus_services: tuple[str, ...] = (),
    direction: str = "",
) -> tuple[bool, str]:
    """Verify candidate concept matches instructor focus services and direction keywords."""
    if not focus_services and not direction.strip():
        return True, ""
    blob = _candidate_search_blob(candidate)
    if focus_services:
        if not any(_term_matches_blob(svc, blob) for svc in focus_services):
            return (
                False,
                f"candidate '{candidate.concept}' does not cover any requested focus service/topic "
                f"({', '.join(focus_services)})",
            )
    if direction.strip():
        keywords = _extract_direction_keywords(direction)
        if keywords and not any(_term_matches_blob(kw, blob) for kw in keywords):
            return (
                False,
                f"candidate '{candidate.concept}' does not align with instructor direction keywords "
                f"({', '.join(keywords[:8])})",
            )
    return True, ""


def _infer_task_dir_archetype(task_dir: Path) -> str:
    meta_path = task_dir / "metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ttype = str(meta.get("task_type") or "").strip().lower()
            if ttype in _VALID_ARCHETYPES:
                return ttype
        except Exception:
            pass
    sess_path = task_dir / "session.json"
    if sess_path.exists():
        try:
            data = json.loads(sess_path.read_text(encoding="utf-8"))
            ttype = str(data.get("task_type") or "").strip().lower()
            if ttype in _VALID_ARCHETYPES:
                return ttype
            if str(data.get("answer_mode") or "").strip().lower() == "update_setup":
                return "debug" if (task_dir / "test_04_challenge.py").exists() else "modify"
        except Exception:
            pass
    return "create"


def _compute_archetype_coverage(
    generated_ideas: dict[str, dict[str, Any]],
    extra_task_roots: tuple[Path, ...] = (),
) -> dict[str, int]:
    """Count existing task variations across 'create', 'modify', and 'debug' archetypes."""
    counts = {"create": 0, "modify": 0, "debug": 0}
    for entry in generated_ideas.values():
        if not isinstance(entry, dict):
            continue
        variations = entry.get("variations") or []
        if variations and isinstance(variations[0], dict):
            ttype = str(variations[0].get("task_type") or "create").strip().lower()
            if ttype in counts:
                counts[ttype] += 1
            else:
                counts["create"] += 1
    seen_dirs: set[Path] = set()
    for root in extra_task_roots:
        if not root.is_dir():
            continue
        for pattern in ("*/session.json", "*/*/session.json"):
            for sess_path in root.glob(pattern):
                tdir = sess_path.parent.resolve()
                if tdir in seen_dirs:
                    continue
                seen_dirs.add(tdir)
                counts[_infer_task_dir_archetype(tdir)] += 1
    return counts


def compute_archetype_coverage(
    generated_ideas: dict[str, dict[str, Any]],
    extra_task_roots: tuple[Path, ...] = (),
) -> dict[str, int]:
    """Count existing task variations across 'create', 'modify', and 'debug' archetypes."""
    return _compute_archetype_coverage(generated_ideas, extra_task_roots)


def compute_next_archetype_batch(
    archetype_counts: dict[str, int],
    *,
    batch_size: int = 5,
    forced_task_type: str | None = None,
) -> list[str]:
    """Compute a balanced sequence of `batch_size` task_types starting from current counts."""
    clean_forced = (forced_task_type or "").strip().lower() or None
    if clean_forced is not None:
        if clean_forced not in _VALID_ARCHETYPES:
            raise ValueError(
                f"Invalid forced_task_type={forced_task_type!r}; expected one of {_VALID_ARCHETYPES}."
            )
        return [clean_forced] * max(1, batch_size)
    sim = {k: int(archetype_counts.get(k, 0)) for k in _VALID_ARCHETYPES}
    plan: list[str] = []
    for _ in range(max(1, batch_size)):
        next_type = min(_VALID_ARCHETYPES, key=lambda k: (sim[k], _VALID_ARCHETYPES.index(k)))
        plan.append(next_type)
        sim[next_type] += 1
    return plan


def _next_available_task_num(used_ids: set[str]) -> int:
    max_num = 0
    for tid in used_ids:
        m = re.match(r"^(\d+)_", str(tid).strip())
        if m:
            num = int(m.group(1))
            if num > max_num:
                max_num = num
    return max_num + 1


def _entry_matches_services(entry: dict[str, Any], target_services: set[str]) -> bool:
    if not target_services:
        return False
    svcs = {str(s).strip().lower() for s in (entry.get("gcp_services") or []) if str(s).strip()}
    if svcs & target_services:
        return True
    tags = {str(t).strip().lower().replace("-", "").replace("_", "") for t in (entry.get("tags") or [])}
    return bool(tags & target_services)


def _format_scoped_avoid_section(
    avoid_entries: dict[str, dict[str, Any]],
    *,
    scoped_services: set[str],
    compact_threshold: int = 35,
) -> str:
    """Keep full detail only for target service(s) and compact title-only index for all other tasks."""
    if not avoid_entries:
        return ""
    if len(avoid_entries) <= compact_threshold or not scoped_services:
        return (
            "\n\nDo NOT suggest or paraphrase these previously covered or permanently failed concepts:\n"
            + "\n".join(_format_avoid_summary(k, v) for k, v in avoid_entries.items())
        )

    detailed_lines: list[str] = []
    other_titles: list[str] = []
    for key, entry in avoid_entries.items():
        if not isinstance(entry, dict):
            continue
        if _entry_matches_services(entry, scoped_services):
            detailed_lines.append(_format_avoid_summary(key, entry))
        else:
            other_titles.append(str(entry.get("concept") or key).strip())

    parts: list[str] = []
    if detailed_lines:
        svc_label = ", ".join(sorted(scoped_services))
        parts.append(
            f"\n\nExisting covered/failed concepts for target service(s) [{svc_label}] "
            "(DO NOT duplicate or paraphrase any of these features/resources):\n"
            + "\n".join(detailed_lines)
        )
    if other_titles:
        parts.append(
            "\n\nOther already-covered concept titles across the campus (DO NOT duplicate):\n"
            + " | ".join(sorted(set(other_titles)))
        )
    return "".join(parts)


def _format_avoid_summary(key: str, entry: dict[str, Any]) -> str:
    concept = str(entry.get("concept") or key)
    details: list[str] = []
    svcs = entry.get("gcp_services") or []
    if svcs:
        details.append(f"services: {', '.join(str(s) for s in svcs)}")
    tf_types = entry.get("tf_resource_types") or []
    if tf_types:
        details.append(f"tf: {', '.join(str(r) for r in tf_types)}")
    variations = entry.get("variations") or []
    if variations and isinstance(variations[0], dict) and variations[0].get("objective"):
        details.append(f"objective: {str(variations[0]['objective'])[:120]}")
    if details:
        return f"- {concept} [{' ; '.join(details)}]"
    return f"- {concept}"


def _extract_candidate_curriculum_services(candidate: GcpTaskConcept) -> list[str]:
    """Identify canonical curriculum services mentioned by a candidate GcpTaskConcept."""
    blob = _candidate_search_blob(candidate)
    compact_tokens = {
        str(t).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        for t in (candidate.tags or [])
    }
    matched: list[str] = []
    for svc in CURRICULUM_SERVICES:
        if svc in compact_tokens or _term_matches_blob(svc, blob):
            matched.append(svc)
    return matched


def _callable_accepts_structured_output_model(agent: Any) -> bool:
    try:
        sig = inspect.signature(agent)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "structured_output_model":
            return True
    return False


def _parse_concept_from_text(text: str) -> GcpTaskConcept | None:
    """Parse a GcpTaskConcept from raw, fenced-markdown, or prose-wrapped JSON."""
    cleaned = text.strip()
    if not cleaned:
        return None

    candidates: list[str] = []
    # 1. Extract any fenced ```json ... ``` or ``` ... ``` blocks first
    for block in re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE):
        stripped = block.strip()
        if stripped:
            candidates.append(stripped)
    candidates.append(cleaned)

    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            return GcpTaskConcept.model_validate_json(cand)
        except Exception:
            pass
        # Scan for valid JSON objects using raw_decode so trailing text or multiple blocks don't break parsing
        idx = 0
        while idx < len(cand):
            brace = cand.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(cand, brace)
                if isinstance(obj, dict):
                    try:
                        return GcpTaskConcept.model_validate(obj)
                    except Exception:
                        pass
                idx = max(end_idx, brace + 1)
            except json.JSONDecodeError:
                idx = brace + 1
    return None


async def _run_adk_idea_agent(
    idea_agent: Any,
    prompt: str,
    *,
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[GcpTaskConcept | None, list[Any]]:
    """Run a Google ADK LlmAgent natively on parent_ctx or with a fresh InMemorySessionService."""
    from google.genai import types

    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    events: list[Any] = []
    final_texts: list[str] = []

    if parent_ctx is not None:
        from google.adk.utils.context_utils import Aclosing

        sub_ctx = parent_ctx.model_copy(update={"user_content": content})
        async with Aclosing(idea_agent.run_async(sub_ctx)) as agen:
            async for event in agen:
                events.append(event)
                if adk_event_callback is not None:
                    res = adk_event_callback(event)
                    if inspect.isawaitable(res):
                        await res
                ev_content = getattr(event, "content", None)
                parts = getattr(ev_content, "parts", None) or []
                for part in parts:
                    txt = getattr(part, "text", None)
                    if txt and not getattr(part, "thought", False):
                        final_texts.append(txt)
    else:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService

        session_service = InMemorySessionService()
        app_name = "gcp_game_rule_builder"
        user_id = "workflow"
        session_id = f"idea-{uuid.uuid4().hex[:12]}"
        await session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        runner = Runner(
            agent=idea_agent,
            app_name=app_name,
            session_service=session_service,
        )
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            events.append(event)
            ev_content = getattr(event, "content", None)
            parts = getattr(ev_content, "parts", None) or []
            for part in parts:
                txt = getattr(part, "text", None)
                if txt and not getattr(part, "thought", False):
                    final_texts.append(txt)

    for text in reversed(final_texts):
        parsed = _parse_concept_from_text(text)
        if parsed is not None and parsed.variations:
            return parsed, events

    if len(final_texts) > 1:
        parsed_joined = _parse_concept_from_text("\n".join(final_texts))
        if parsed_joined is not None and parsed_joined.variations:
            return parsed_joined, events

    saved = get_last_saved_concept()
    if saved is not None and saved.variations:
        return saved, events
    return None, events


async def _invoke_idea_agent_once(
    idea_agent: Any,
    prompt: str,
    *,
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[GcpTaskConcept | None, Any | None]:
    """Invoke an ADK LlmAgent (or mock callable/structured_output in unit tests) with fresh state."""
    clear_last_saved_concept()

    # Real Google ADK LlmAgent (has name & model / instruction, not a plain test callable)
    is_adk_agent = (
        hasattr(idea_agent, "model")
        and hasattr(idea_agent, "name")
        and not callable(idea_agent)
    )
    if is_adk_agent:
        try:
            concept, events = await _run_adk_idea_agent(
                idea_agent,
                prompt,
                parent_ctx=parent_ctx,
                adk_event_callback=adk_event_callback,
            )
        except ValidationError as exc:
            logger.warning(
                "ADK idea agent output_schema validation failed (likely truncated JSON); will retry: %s",
                exc,
            )
            guard = getattr(idea_agent, "tool_guard", None) or getattr(idea_agent, "tool_hooks", None)
            raw_mu = getattr(guard, "model_usage", None) if guard is not None else None
            model_usage = dict(raw_mu) if isinstance(raw_mu, dict) and raw_mu.get("cycles", 0) > 0 else None
            return None, SimpleNamespace(events=[], model_usage=model_usage)
        guard = getattr(idea_agent, "tool_guard", None) or getattr(idea_agent, "tool_hooks", None)
        raw_mu = getattr(guard, "model_usage", None) if guard is not None else None
        model_usage = dict(raw_mu) if isinstance(raw_mu, dict) and raw_mu.get("cycles", 0) > 0 else None
        return concept, SimpleNamespace(events=events, model_usage=model_usage)

    if callable(idea_agent):
        if _callable_accepts_structured_output_model(idea_agent):
            agent_resp = idea_agent(prompt, structured_output_model=GcpTaskConcept)
        else:
            agent_resp = idea_agent(prompt)
        if inspect.isawaitable(agent_resp):
            agent_resp = await agent_resp

        if isinstance(agent_resp, GcpTaskConcept) and agent_resp.variations:
            return agent_resp, None
        structured = getattr(agent_resp, "structured_output", None)
        if isinstance(structured, GcpTaskConcept) and structured.variations:
            return structured, agent_resp
        saved = get_last_saved_concept()
        if saved is not None and saved.variations:
            return saved, agent_resp
        return None, agent_resp

    if hasattr(idea_agent, "structured_output"):
        result = idea_agent.structured_output(GcpTaskConcept, prompt)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, GcpTaskConcept) and result.variations:
            return result, None
        return None, None

    raise TypeError("idea_agent must be an ADK LlmAgent, callable, or implement structured_output().")


async def generate_task_idea(
    idea_agent: Any,
    idea_memory: TaskIdeasMemory,
    *,
    max_attempts: int = 6,
    cosine_threshold: float = 0.92,
    gray_zone_low: float = 0.85,
    hard_reject_cosine: float = 0.96,
    jaccard_threshold: float = 0.65,
    embedder: Any | None = None,
    novelty_judge_agent: Any | None = None,
    novelty_judge_model_id: str = "",
    curriculum_slot: CurriculumSlot | None = None,
    used_task_ids: set[str] | None = None,
    extra_task_roots: tuple[Path, ...] = (),
    usage_tracker: Any | None = None,
    model_id: str = "",
    direction: str = "",
    focus_services: tuple[str, ...] | list[str] = (),
    forced_task_type: str | None = None,
    deprioritize_services: tuple[str, ...] | list[str] = (),
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> GcpTaskConcept:
    """Generate a unique GCP Terraform task concept verified against memory, direction, coverage, and embeddings."""
    clean_direction = (direction or "").strip()
    clean_services = parse_focus_services(focus_services)
    clean_forced_type = (forced_task_type or "").strip().lower() or None
    if clean_forced_type is not None and clean_forced_type not in _VALID_ARCHETYPES:
        raise ValueError(
            f"Invalid forced_task_type={forced_task_type!r}; expected one of {_VALID_ARCHETYPES}."
        )
    avoid_entries: dict[str, dict[str, Any]] = dict(idea_memory.generated_ideas)
    for key, entry in idea_memory.failed_ideas.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("permanent", True):
            avoid_entries.setdefault(key, entry)

    clean_deprioritized = parse_focus_services(deprioritize_services)
    coverage = compute_service_coverage(idea_memory.generated_ideas, extra_task_roots)
    hard_avoid_services: list[str] = list(clean_deprioritized)
    prompt_avoid_services: list[str] = list(clean_deprioritized)
    dup_service_counts: dict[str, int] = {}

    def _next_underrepresented() -> list[str]:
        avoid_set = set(prompt_avoid_services)
        filtered = {svc: cnt for svc, cnt in coverage.items() if svc not in avoid_set} or coverage
        return pick_underrepresented_services(filtered, limit=6)

    underrepresented = _next_underrepresented()
    archetype_counts = _compute_archetype_coverage(idea_memory.generated_ideas, extra_task_roots)
    min_arch_count = min(archetype_counts.values())
    max_arch_count = max(archetype_counts.values())
    if clean_forced_type is not None:
        eligible_types = [clean_forced_type]
        target_archetype = clean_forced_type
    else:
        eligible_types = sorted(k for k, v in archetype_counts.items() if v <= min_arch_count)
        if curriculum_slot is not None and (
            curriculum_slot.task_type in eligible_types or (max_arch_count - min_arch_count) < 2
        ):
            target_archetype = curriculum_slot.task_type
        else:
            target_archetype = eligible_types[0]
    combined_used_ids = set(used_task_ids or set()) | idea_memory.all_used_task_ids()
    next_id_num = _next_available_task_num(combined_used_ids)

    base_prompt = (
        "Suggest ONE new and unique Google Cloud (GCP) hands-on lab task scenario for a Terraform-graded GCP game. "
        "You MUST set `concept` to a specific 3-6 word scenario/feature name (e.g., 'Pub/Sub Dead-Letter Topic Redrive', "
        "'Cloud Run Concurrency Traffic Split', 'VPC Custom Firewall Egress Debug') — NEVER use a bare GCP service "
        "name like 'Cloud Storage', 'Pub/Sub', or 'Cloud Run'. "
        "Reusing an already-covered GCP service with a genuinely different feature, integration, or failure mode is encouraged."
    )
    if curriculum_slot is not None:
        base_prompt += "\n\n=== ASSIGNED CURRICULUM BLUEPRINT (FOLLOW CLOSELY) ==="
        base_prompt += f"\n- Primary service: {curriculum_slot.primary_service}"
        if curriculum_slot.secondary_service:
            base_prompt += (
                f"\n- Secondary service (cross-service integration): {curriculum_slot.secondary_service}"
            )
        if curriculum_slot.target_tf_resources:
            base_prompt += (
                "\n- Target Terraform resources: " + ", ".join(curriculum_slot.target_tf_resources)
            )
        base_prompt += f"\n- Suggested scenario angle: {curriculum_slot.feature_angle}"
        base_prompt += f"\n- Seed concept title: {curriculum_slot.concept_seed}"
        base_prompt += (
            "\nDesign a concrete, Console-solvable, cleanly-destroyable lab implementing this blueprint "
            "(unless a rejection below explicitly asks you to pivot)."
        )
    if clean_direction or clean_services:
        base_prompt += "\n\n=== INSTRUCTOR DIRECTION (MANDATORY — HIGHEST PRIORITY) ==="
        if clean_direction:
            base_prompt += f"\nDirection: {clean_direction}"
        if clean_services:
            base_prompt += (
                "\nRequired focus services/topics (your concept MUST directly center on at least one of these): "
                + ", ".join(clean_services)
            )
        base_prompt += (
            "\nStay strictly within this instructor direction and pick a specific, distinct scenario "
            "that does NOT duplicate any previously covered concept."
        )
    base_prompt += (
        f"\n\nYou MUST set variations[0].task_type to '{target_archetype}' "
        f"(eligible {'forced' if clean_forced_type else 'underrepresented'} archetypes: {', '.join(eligible_types)}; "
        f"current archetype distribution: create={archetype_counts['create']}, "
        f"modify={archetype_counts['modify']}, debug={archetype_counts['debug']})."
    )
    if underrepresented and not clean_direction and not clean_services and curriculum_slot is None:
        base_prompt += (
            "\n\nPrioritize ONE of these underrepresented GCP curriculum services (least covered so far): "
            + ", ".join(underrepresented)
        )
    if clean_deprioritized and not clean_services and not clean_direction and curriculum_slot is None:
        base_prompt += (
            "\n\nAvoid these services already attempted or failed in this run (pick a DIFFERENT GCP service): "
            + ", ".join(clean_deprioritized)
        )

    scoped_services: set[str] = set()
    if curriculum_slot is not None:
        scoped_services.add(curriculum_slot.primary_service)
        if curriculum_slot.secondary_service:
            scoped_services.add(curriculum_slot.secondary_service)
    elif clean_services:
        scoped_services.update(clean_services)
    elif underrepresented:
        scoped_services.update(underrepresented[:4])

    base_prompt += _format_scoped_avoid_section(
        avoid_entries,
        scoped_services=scoped_services,
    )
    base_prompt += (
        f"\n\nGenerate exactly 3 variations (BEGINNER, INTERMEDIATE, ADVANCED) with "
        f"task_id in format '###_concept_level' starting from unused ID prefix '{next_id_num:03d}' "
        f"(e.g., '{next_id_num:03d}_concept_basic', '{next_id_num + 1:03d}_concept_intermediate', "
        f"'{next_id_num + 2:03d}_concept_advanced')."
    )

    embedding_store = (
        EmbeddingStore(idea_memory.memory_file.parent / "task_embeddings.json")
        if embedder is not None
        else None
    )

    rejection_feedback = ""
    last_reason = "no valid concept produced"
    for attempt in range(1, max_attempts + 1):
        for attr in ("tool_guard", "tool_hooks"):
            guard = getattr(idea_agent, attr, None)
            if guard is not None and hasattr(guard, "reset_turn_counters"):
                guard.reset_turn_counters()
        prompt = base_prompt + rejection_feedback
        candidate, agent_resp = await _invoke_idea_agent_once(
            idea_agent,
            prompt,
            parent_ctx=parent_ctx,
            adk_event_callback=adk_event_callback,
        )
        if usage_tracker is not None and agent_resp is not None:
            usage_tracker.record_agent_result(
                task_id=candidate.variations[0].task_id if candidate and candidate.variations else "idea_generation",
                role="idea",
                phase="idea_generation",
                attempt=attempt,
                model_id=model_id,
                result=agent_resp,
            )
        if candidate is None or not candidate.variations:
            last_reason = "Idea agent returned empty or unparseable GcpTaskConcept"
            logger.warning(
                "Idea attempt %d/%d failed to produce a valid GcpTaskConcept with variations; retrying.",
                attempt,
                max_attempts,
            )
            rejection_feedback += (
                "\n- REJECTED: previous response was not a valid GcpTaskConcept JSON with 3 variations. "
                "Output ONLY valid JSON matching GcpTaskConcept (with concept, description, tags, and 3 variations)."
            )
            continue

        cand_blob = _candidate_search_blob(candidate)
        unfeasible_match = _UNFEASIBLE_GCP_IDEA_RE.search(cand_blob)
        if unfeasible_match is not None:
            last_reason = (
                f"unfeasible single-project GCP scenario requiring '{unfeasible_match.group(0)}' "
                "(permanent KMS retention, org/folder policy, or forbidden project-wide IAM/API resource)"
            )
            logger.warning(
                "Idea attempt %d/%d rejected unfeasible (%s): %s",
                attempt,
                max_attempts,
                candidate.concept,
                last_reason,
            )
            if not clean_services and not clean_direction:
                for svc in _extract_candidate_curriculum_services(candidate):
                    if svc not in prompt_avoid_services:
                        prompt_avoid_services.append(svc)
                    if svc not in hard_avoid_services:
                        hard_avoid_services.append(svc)
                underrepresented = _next_underrepresented()
            rejection_feedback += (
                f"\n- REJECTED unfeasible candidate '{candidate.concept}': {last_reason}. "
                "Do NOT propose Cloud KMS, Org/Folder policies, custom DNS domains, authoritative project IAM policies, "
                "or Cloud Run Direct VPC Egress / Serverless VPC Access (managed subnet leases block cleanup)."
            )
            if not clean_services and not clean_direction and underrepresented:
                rejection_feedback += (
                    f" Pick a DIFFERENT underrepresented GCP service from: {', '.join(underrepresented)}."
                )
            continue

        primary_blob = _candidate_primary_blob(candidate)
        slot_allows_primary = (
            curriculum_slot is not None
            and attempt == 1
            and _term_matches_blob(curriculum_slot.primary_service, primary_blob)
        )
        if (
            hard_avoid_services
            and not clean_services
            and not clean_direction
            and not slot_allows_primary
            and attempt < max_attempts
            and any(_term_matches_blob(svc, primary_blob) for svc in hard_avoid_services)
        ):
            matched_dep = [svc for svc in hard_avoid_services if _term_matches_blob(svc, primary_blob)]
            last_reason = (
                f"service(s) {', '.join(matched_dep)} already attempted/failed in this run; "
                "rotate to a different GCP curriculum service"
            )
            logger.warning(
                "Idea attempt %d/%d rejected repeated run service (%s): %s",
                attempt,
                max_attempts,
                candidate.concept,
                last_reason,
            )
            underrepresented = _next_underrepresented()
            rejection_feedback += (
                f"\n- REJECTED candidate '{candidate.concept}': {last_reason}. "
                f"Do NOT propose another {'/'.join(matched_dep)} task; pick a DIFFERENT underrepresented GCP service from: {', '.join(underrepresented)}."
            )
            continue

        primary_type = str(getattr(candidate.variations[0], "task_type", "create") or "create").strip().lower()
        archetype_mismatch = (
            (clean_forced_type is not None and primary_type != clean_forced_type)
            or (
                clean_forced_type is None
                and attempt < max_attempts
                and (max_arch_count - min_arch_count) >= 2
                and primary_type not in eligible_types
            )
        )
        if archetype_mismatch:
            last_reason = (
                f"primary variation task_type='{primary_type}' does not match forced task_type='{clean_forced_type}'"
                if clean_forced_type is not None
                else (
                    f"primary variation task_type='{primary_type}' is overrepresented "
                    f"(create={archetype_counts['create']}, modify={archetype_counts['modify']}, "
                    f"debug={archetype_counts['debug']})"
                )
            )
            logger.warning(
                "Idea attempt %d/%d rejected (%s): %s",
                attempt,
                max_attempts,
                candidate.concept,
                last_reason,
            )
            rejection_feedback += (
                f"\n- REJECTED candidate '{candidate.concept}': {last_reason}. "
                f"You MUST set variations[0].task_type to one of: {', '.join(eligible_types)}."
            )
            continue

        on_topic, topic_reason = check_direction_alignment(
            candidate,
            focus_services=clean_services,
            direction=clean_direction,
        )
        if not on_topic:
            last_reason = topic_reason
            logger.warning(
                "Idea attempt %d/%d rejected off-topic (%s): %s",
                attempt,
                max_attempts,
                candidate.concept,
                topic_reason,
            )
            rejection_feedback += (
                f"\n- REJECTED off-topic candidate '{candidate.concept}': {topic_reason}. "
                "Follow the INSTRUCTOR DIRECTION strictly and include the requested GCP topic/service in the concept, tags, and objective."
            )
            continue

        use_judge = novelty_judge_agent is not None
        novelty = evaluate_concept_novelty(
            candidate,
            existing_entries=avoid_entries,
            embedder=embedder,
            embedding_store=embedding_store,
            cosine_threshold=hard_reject_cosine if use_judge else cosine_threshold,
            gray_zone_low=gray_zone_low if use_judge else None,
            top_k=3,
            jaccard_threshold=jaccard_threshold,
            usage_tracker=usage_tracker,
            task_id=candidate.variations[0].task_id if candidate.variations else "idea_generation",
        )
        judge_pivot = ""
        judge_unfeasible = False
        is_accepted = novelty.is_novel
        reject_reason = novelty.reason

        if use_judge and novelty.needs_judge:
            for attr in ("tool_guard", "tool_hooks"):
                jguard = getattr(novelty_judge_agent, attr, None)
                if jguard is not None and hasattr(jguard, "reset_turn_counters"):
                    jguard.reset_turn_counters()
            try:
                judgment, judge_resp = await judge_concept_novelty(
                    novelty_judge_agent,
                    candidate,
                    novelty.top_matches,
                    parent_ctx=parent_ctx,
                    adk_event_callback=adk_event_callback,
                )
                if usage_tracker is not None and judge_resp is not None:
                    usage_tracker.record_agent_result(
                        task_id=(
                            candidate.variations[0].task_id
                            if candidate.variations
                            else "idea_generation"
                        ),
                        role="novelty_judge",
                        phase="novelty_judge",
                        attempt=attempt,
                        model_id=novelty_judge_model_id or model_id,
                        result=judge_resp,
                    )
                if judgment.is_novel and judgment.is_feasible:
                    logger.info(
                        "NoveltyJudgeAgent APPROVED gray-zone candidate '%s' "
                        "(cosine=%.2f vs '%s'): %s",
                        candidate.concept,
                        novelty.similarity_score,
                        novelty.matched_concept or "",
                        judgment.reason,
                    )
                    is_accepted = True
                else:
                    is_accepted = False
                    judge_unfeasible = not judgment.is_feasible
                    judge_pivot = (judgment.pivot_suggestion or "").strip()
                    overlap_note = (
                        f" (overlaps '{judgment.overlapping_concept}')"
                        if judgment.overlapping_concept
                        else ""
                    )
                    reject_reason = (
                        f"NoveltyJudgeAgent rejected{overlap_note}: {judgment.reason}"
                    )
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "NoveltyJudgeAgent failed to return a valid NoveltyJudgment (%s); "
                    "falling back to cosine_threshold=%.2f.",
                    exc,
                    cosine_threshold,
                )
                if novelty.similarity_score < cosine_threshold:
                    is_accepted = True
                else:
                    is_accepted = False
                    reject_reason = (
                        f"Semantically too similar (cosine={novelty.similarity_score:.2f} "
                        f">= {cosine_threshold:.2f}) to '{novelty.matched_concept}'"
                    )

        if is_accepted:
            allocated = allocate_unique_task_ids(candidate, combined_used_ids)
            if (
                usage_tracker is not None
                and allocated.variations
                and hasattr(usage_tracker, "retag_task_id")
            ):
                usage_tracker.retag_task_id(
                    allocated.variations[0].task_id,
                    roles=("curriculum_planner", "idea", "embedder", "novelty_judge"),
                )
            return allocated

        last_reason = reject_reason
        logger.warning(
            "Idea attempt %d/%d rejected (%s): %s",
            attempt,
            max_attempts,
            candidate.concept,
            reject_reason,
        )
        dup_services: list[str] = []
        if not clean_services and not clean_direction:
            dup_services = _extract_candidate_curriculum_services(candidate)
            for svc in dup_services:
                dup_service_counts[svc] = dup_service_counts.get(svc, 0) + 1
                if svc not in prompt_avoid_services:
                    prompt_avoid_services.append(svc)
                if (judge_unfeasible or dup_service_counts[svc] >= 2) and svc not in hard_avoid_services:
                    hard_avoid_services.append(svc)
            underrepresented = _next_underrepresented()
        rejection_feedback += (
            f"\n- REJECTED candidate '{candidate.concept}': {reject_reason}. "
            "Set `concept` to a specific 3-6 word scenario/feature name (NEVER a bare service name like "
            "'Pub/Sub' or 'Cloud Run') and target a genuinely different GCP feature, integration, or failure mode."
        )
        if judge_pivot:
            rejection_feedback += f" Suggested uncovered pivot: {judge_pivot}"
        elif dup_services and underrepresented:
            rejection_feedback += (
                f" Do NOT propose another {'/'.join(dup_services)} task; "
                f"pick a DIFFERENT underrepresented GCP service from: {', '.join(underrepresented)}."
            )

    raise ValueError(
        f"Idea agent failed to produce a novel GcpTaskConcept after {max_attempts} attempts "
        f"(last rejection: {last_reason})."
    )
