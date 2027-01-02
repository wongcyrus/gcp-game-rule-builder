"""Deterministic quality gates, source-claim binding, and Two-Phase NFKC verbatim calibration for GCP Oral Questions."""
from __future__ import annotations

import re
from typing import Any, Callable, Literal
import unicodedata
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator


CANTONESE_ONLY_CHARS = re.compile(r"[嘅喺唔畀佢哋乜啲揀嚟]")
CANTONESE_SPOKEN_TOKENS = re.compile(
    r"[嘅喺唔畀佢哋乜啲揀嚟]|點樣|點解|邊個|邊啲|入面|有咩|點算|定係|係|咗|緊|㗎|啦|咩|邊度|點會|同埋"
)
FORMAL_WRITTEN_TOKENS = re.compile(
    r"如何|為何|哪些|什麼|甚麼|進行|實現|透過|以及|並且|應該如何|是否應該"
)
FORBIDDEN_VOICE_CLAIM = re.compile(
    r"\b(?:pronunciat\w*|mispronounc\w*|your\s+voice|voice\s+(?:is|was|quality|tone|clarity|inaccurate|accurate)|accent|intonation|enunciat\w*)\b|發音|讀音|咬字|聲線|語調|口音|发音|读音",
    re.IGNORECASE,
)
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
ALLOWED_GCP_DOCS_HOSTS = frozenset({
    "cloud.google.com",
    "docs.cloud.google.com",
    "firebase.google.com",
    "kubernetes.io",
})

STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "can", "could", "do", "does",
    "for", "from", "game", "give", "how", "if", "in", "into", "is", "it", "its", "need", "needs",
    "not", "of", "on", "one", "only", "or", "other", "our", "out", "over", "player", "players",
    "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "up", "use", "used", "using", "want", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "would", "you", "your", "google", "cloud",
    "gcp", "service", "services", "application", "applications", "system", "example", "explain",
})

TECHNICAL_GLOSSARY = (
    {
        "term": "point-in-time recovery (PITR)",
        "english": re.compile(r"\b(?:point[- ]in[- ]time (?:recovery|restore)|PITR)\b", re.IGNORECASE),
        "zh-HK": "時間點還原／時間點恢復 (PITR)",
        "zh-TW": "時間點還原／時間點恢復 (PITR)",
        "zh-CN": "时间点恢复／时间点还原 (PITR)",
    },
    {"term": "backup retention period", "zh-HK": "備份保留期", "zh-TW": "備份保留期", "zh-CN": "备份保留期"},
    {"term": "minimum storage duration", "zh-HK": "最短儲存期限", "zh-TW": "最短儲存期限", "zh-CN": "最低存储期限"},
)


class CalibrationError(ValueError):
    """Error raised when a candidate oral question fails a deterministic quality or calibration gate."""

    def __init__(self, message: str, failure_stage: Literal["topic", "rubric", "localization"] = "rubric") -> None:
        super().__init__(message)
        self.failure_stage = failure_stage


def normalize_text(value: str) -> str:
    """NFKC-normalize, lowercase, and collapse whitespace for verbatim evidence verification."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or "")).casefold()).strip()


def normalize_quote(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    return re.sub(r"\s+", " ", text).strip()


class SourceClaim(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    field: str = Field(min_length=1, max_length=100)
    claim: str = Field(min_length=1, max_length=600)
    source_url: str = Field(alias="sourceUrl", min_length=1, max_length=2000)
    quote: str = Field(default="", max_length=1200)


class ClaimReview(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    field: str = Field(min_length=1, max_length=100)
    verdict: Literal["supported", "contradicted", "insufficient"]
    reason: str = Field(min_length=1, max_length=1000)


class AlternativeAnswer(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    answer: str = Field(min_length=1, max_length=2000)
    source_url: str = Field(alias="sourceUrl", min_length=1, max_length=2000)
    quote: str = Field(default="", max_length=1200)


class FactualReview(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    passed: bool
    failure_stage: Literal["topic", "rubric", "localization"] = Field(alias="failureStage", default="rubric")
    issues: list[str] = Field(default_factory=list, max_length=12)
    claim_reviews: list[ClaimReview] = Field(alias="claimReviews", min_length=1, max_length=48)
    alternatives_required: bool = Field(alias="alternativesRequired", default=False)
    alternative_reason: str = Field(alias="alternativeReason", min_length=1, max_length=1000)
    alternative_answers: list[AlternativeAnswer] = Field(alias="alternativeAnswers", default_factory=list, max_length=2)

    @model_validator(mode="after")
    def check_passed_issues_empty(self) -> "FactualReview":
        if self.passed and self.issues:
            raise ValueError(
                "When passed=true, issues must be empty. Put approval notes in claimReviews.reason or alternativeReason; use passed=false for actual defects."
            )
        return self


class OralConcept(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(min_length=1, max_length=60)
    description: str = Field(min_length=1, max_length=500)
    weight: int = Field(ge=1, le=100)
    keywords: list[str] = Field(default_factory=list)
    prompt_hint: str = Field(alias="promptHint", default="")

    @model_validator(mode="after")
    def validate_id(self) -> "OralConcept":
        if not SAFE_IDENTIFIER.fullmatch(self.id):
            raise ValueError(f"Invalid concept id: {self.id}")
        return self


class OralPrompts(BaseModel):
    """Explicitly typed trilingual prompts so Vertex AI response_schema allows en-US, zh-HK, and zh-TW."""

    model_config = ConfigDict(populate_by_name=True)

    en_us: str = Field(alias="en-US", default="")
    zh_hk: str = Field(alias="zh-HK", default="")
    zh_tw: str = Field(alias="zh-TW", default="")
    zh_cn: str = Field(alias="zh-CN", default="")

    def get(self, key: str, default: str = "") -> str:
        mapping = {
            "en-US": self.en_us,
            "en_us": self.en_us,
            "zh-HK": self.zh_hk,
            "zh_hk": self.zh_hk,
            "zh-TW": self.zh_tw,
            "zh_tw": self.zh_tw,
            "zh-CN": self.zh_cn,
            "zh_cn": self.zh_cn,
        }
        val = mapping.get(key, default)
        return val if val else default

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if not val and key not in ("en-US", "zh-HK", "zh-TW", "zh-CN", "en_us", "zh_hk", "zh_tw", "zh_cn"):
            raise KeyError(key)
        return val

    def values(self) -> list[str]:
        return [v for v in (self.en_us, self.zh_hk, self.zh_tw, self.zh_cn) if v]

    def items(self) -> list[tuple[str, str]]:
        out = [("en-US", self.en_us), ("zh-HK", self.zh_hk), ("zh-TW", self.zh_tw)]
        if self.zh_cn:
            out.append(("zh-CN", self.zh_cn))
        return out


class OralQuestion(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(min_length=1, max_length=100)
    service_id: str = Field(alias="serviceId", min_length=1, max_length=100)
    version: int = Field(default=1, ge=1)
    status: Literal["draft", "approved", "retired"] = "draft"
    expected_revision: int | None = Field(alias="expectedRevision", default=None)
    title: str = Field(min_length=1, max_length=150)
    prompts: OralPrompts
    concepts: list[OralConcept] = Field(min_length=2, max_length=8)
    misconceptions: list[str] = Field(default_factory=list, max_length=12)
    acceptable_answers: list[str] = Field(alias="acceptableAnswers", default_factory=list, max_length=12)
    reference_answer: str = Field(alias="referenceAnswer", min_length=1, max_length=2000)
    gcp_doc_citations: list[str] = Field(alias="gcpDocCitations", default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_prompts(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("prompts"), dict):
            raw_p = data["prompts"]
            data = dict(data)
            data["prompts"] = OralPrompts(
                en_us=str(raw_p.get("en-US") or raw_p.get("en_us") or raw_p.get("en") or ""),
                zh_hk=str(raw_p.get("zh-HK") or raw_p.get("zh_hk") or raw_p.get("hk") or ""),
                zh_tw=str(raw_p.get("zh-TW") or raw_p.get("zh_tw") or raw_p.get("tw") or ""),
                zh_cn=str(raw_p.get("zh-CN") or raw_p.get("zh_cn") or raw_p.get("cn") or ""),
            )
        return data


class SyntheticTranscripts(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    good_en: str = Field(alias="goodEn", min_length=8, max_length=2000)
    good_zh_hk: str = Field(alias="goodZhHk", min_length=6, max_length=2000)
    wrong_misconception: str = Field(alias="wrongMisconception", min_length=6, max_length=2000)
    valid_alternative: str = Field(alias="validAlternative", default="", max_length=2000)


class ConceptGradeVerdict(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    verdict: Literal["met", "missing", "contradicted"]
    evidence: str = ""


class AnswerAssessment(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    concepts: list[ConceptGradeVerdict]
    feedback: str = Field(min_length=1, max_length=1600)


def official_gcp_source_url(value: str) -> str:
    """Validate that a documentation URL points to an official Google Cloud HTTPS page without query/auth."""
    raw = str(value or "").strip()
    parts = urlsplit(raw)
    if (
        parts.scheme != "https"
        or parts.hostname not in ALLOWED_GCP_DOCS_HOSTS
        or parts.username
        or parts.password
        or parts.port
        or parts.query
    ):
        raise CalibrationError(
            "Source reader accepts only official Google Cloud HTTPS URLs without credentials, ports or query parameters",
            "rubric",
        )
    return f"https://{parts.hostname}{parts.path}"


def question_claim_fields(question: OralQuestion | dict[str, Any]) -> dict[str, str]:
    q = question if isinstance(question, OralQuestion) else OralQuestion.model_validate(question)
    fields: dict[str, str] = {"enPrompt": q.prompts.get("en-US", "")}
    for c in q.concepts:
        fields[f"concepts.{c.id}"] = c.description
    for i, m in enumerate(q.misconceptions):
        fields[f"misconceptions.{i}"] = m
    for i, a in enumerate(q.acceptable_answers):
        fields[f"acceptableAnswers.{i}"] = a
    fields["referenceAnswer"] = q.reference_answer
    return fields


def assert_source_quote(claim: SourceClaim | AlternativeAnswer | dict[str, Any], passages: list[dict[str, Any]]) -> None:
    source_url = official_gcp_source_url(
        claim.source_url if hasattr(claim, "source_url") else claim.get("sourceUrl") or claim.get("source_url") or ""
    )
    raw_quote = claim.quote if hasattr(claim, "quote") else claim.get("quote") or ""
    quote = normalize_quote(raw_quote)
    if len(quote) < 20:
        raise CalibrationError("Source quotation must be at least 20 characters", "rubric")
    for passage in passages:
        p_url = official_gcp_source_url(str(passage.get("url") or ""))
        r_url = official_gcp_source_url(str(passage["resolvedUrl"])) if passage.get("resolvedUrl") else p_url
        if source_url in (p_url, r_url) and quote in normalize_quote(str(passage.get("text") or "")):
            return
    field_label = getattr(claim, "field", None) or (claim.get("field") if isinstance(claim, dict) else None) or "alternative answer"
    raise CalibrationError(f"Source quotation was not found in a retrieved GCP passage: {field_label}", "rubric")


def bind_source_evidence(
    claim: SourceClaim | dict[str, Any],
    passages: list[dict[str, Any]],
    require_passages: bool = True,
) -> SourceClaim:
    c = claim if isinstance(claim, SourceClaim) else SourceClaim.model_validate(claim)
    if not require_passages:
        return c.model_copy(update={"quote": "No source passages were supplied by the explicit test configuration."})
    url = official_gcp_source_url(c.source_url)
    matched_passage = None
    for item in passages:
        p_url = official_gcp_source_url(str(item.get("url") or ""))
        r_url = official_gcp_source_url(str(item["resolvedUrl"])) if item.get("resolvedUrl") else p_url
        if url in (p_url, r_url):
            matched_passage = item
            break
    if not matched_passage:
        valid_urls = ", ".join(str(p.get("url") or "") for p in passages)
        raise CalibrationError(
            f"Source URL was not read during this writer visit: {c.source_url}. Use a successfully read URL: {valid_urls}",
            "rubric",
        )
    text = str(matched_passage.get("text") or "")
    words = set(re.findall(r"[a-z0-9]{3,}", c.claim.lower()))
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    best_quote = ""
    best_score = -1
    for start in starts:
        excerpt = text[start : start + 1000].strip()
        if len(excerpt) < 20:
            continue
        tokens = set(re.findall(r"[a-z0-9]{3,}", excerpt.lower()))
        score = sum(1 for w in words if w in tokens)
        if score > best_score:
            best_score = score
            best_quote = excerpt
    if len(best_quote) < 20:
        raise CalibrationError("Retrieved source has insufficient text for a source excerpt", "rubric")
    return c.model_copy(update={"quote": best_quote})


def validate_source_claims(
    question: OralQuestion | dict[str, Any],
    claims: list[SourceClaim | dict[str, Any]],
    passages: list[dict[str, Any]],
    require_passages: bool = True,
) -> None:
    fields = question_claim_fields(question)
    covered: set[str] = set()
    for raw_claim in claims:
        c = raw_claim if isinstance(raw_claim, SourceClaim) else SourceClaim.model_validate(raw_claim)
        if c.field not in fields:
            raise CalibrationError(f"Source claim references an unknown rubric field: {c.field}", "rubric")
        if require_passages:
            assert_source_quote(c, passages)
        covered.add(c.field)
    missing = [f for f in fields if f not in covered]
    if missing:
        raise CalibrationError(f"Source claims do not cover rubric fields: {', '.join(missing)}", "rubric")


def validate_oral_conciseness(question: OralQuestion) -> None:
    en_prompt = str(question.prompts.get("en-US") or "").strip()
    if not en_prompt:
        raise CalibrationError("Question prompt for en-US is required", "rubric")
    if len(en_prompt) > 360:
        raise CalibrationError(
            f"English prompt is too long for a 20-45s oral interview ({len(en_prompt)} chars, max 360); keep it concise",
            "rubric",
        )
    if re.search(r"(?:^|\s)[1-3]\)\s|\([1-3]\)\s|(?:^|\n)\s*[1-3]\.\s", en_prompt):
        raise CalibrationError(
            "English prompt must not use numbered 1)/2)/3) multi-part checklists; ask a concise 1-2 sentence oral scenario question",
            "rubric",
        )
    masked = re.sub(r"\b\d+\.\d+\b", "NUM", en_prompt)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", masked) if s.strip()]
    if len(sentences) > 3:
        raise CalibrationError(
            f"English prompt has too many sentences ({len(sentences)}, max 3) for a spoken interview question",
            "rubric",
        )


def validate_technical_translations(question: OralQuestion) -> None:
    hk = str(question.prompts.get("zh-HK") or "").strip()
    if not hk:
        raise CalibrationError("Question prompt for zh-HK is required", "localization")
    cantonese_tokens = CANTONESE_SPOKEN_TOKENS.findall(hk)
    distinct_cantonese = set(cantonese_tokens)
    formal_tokens = FORMAL_WRITTEN_TOKENS.findall(hk)
    if not cantonese_tokens or (len(hk) >= 40 and len(distinct_cantonese) < 2):
        raise CalibrationError(
            "Hong Kong prompt must use spoken Cantonese, not only formal written Chinese",
            "localization",
        )
    if len(formal_tokens) >= 2 and len(formal_tokens) >= len(cantonese_tokens):
        raise CalibrationError(
            "Hong Kong prompt reads like formal written Chinese instead of natural spoken Cantonese",
            "localization",
        )
    zh_cn = str(question.prompts.get("zh-CN") or "").strip()
    if zh_cn and CANTONESE_ONLY_CHARS.search(zh_cn):
        raise CalibrationError(
            "Mandarin prompt (zh-CN) contains Cantonese-only characters",
            "localization",
        )
    zh_tw = str(question.prompts.get("zh-TW") or "").strip()
    if zh_tw and CANTONESE_ONLY_CHARS.search(zh_tw):
        raise CalibrationError(
            "Mandarin prompt (zh-TW) contains Cantonese-only characters",
            "localization",
        )
    pitr = TECHNICAL_GLOSSARY[0]
    en_prompt = str(question.prompts.get("en-US") or "")
    if pitr["english"].search(en_prompt):
        for lang in ("zh-HK", "zh-TW", "zh-CN"):
            prompt = str(question.prompts.get(lang) or "")
            if not prompt:
                continue
            if re.search(r"點對點|点对点", prompt) or not (
                re.search(r"\bPITR\b|point[- ]in[- ]time", prompt, re.IGNORECASE)
                or re.search(
                    r"(?:時間點|时间点|時間點的|时间点的).{0,8}(?:還原|恢復|恢复|还原)|(?:還原|恢復|恢复|还原).{0,8}(?:時間點|时间点)",
                    prompt,
                )
            ):
                raise CalibrationError(
                    f"{lang} mistranslates point-in-time recovery; use {pitr[lang]}",
                    "localization",
                )


def validate_question(value: OralQuestion | dict[str, Any]) -> OralQuestion:
    """Validate complete trilingual GCP oral question schema, weights, conciseness, and language rules."""
    q = value if isinstance(value, OralQuestion) else OralQuestion.model_validate(value)
    if not SAFE_IDENTIFIER.fullmatch(q.id):
        raise CalibrationError("Question id is invalid", "topic")
    if not SAFE_IDENTIFIER.fullmatch(q.service_id):
        raise CalibrationError("Question serviceId is invalid", "topic")
    for req_lang in ("en-US", "zh-HK"):
        if not str(q.prompts.get(req_lang) or "").strip():
            raise CalibrationError(f"Question prompt for {req_lang} is required", "localization")
    if not (str(q.prompts.get("zh-TW") or "").strip() or str(q.prompts.get("zh-CN") or "").strip()):
        raise CalibrationError("Question prompt for zh-TW or zh-CN is required", "localization")

    seen_ids: set[str] = set()
    total_weight = 0
    for concept in q.concepts:
        if concept.id in seen_ids:
            raise CalibrationError(f"Duplicate concept id: {concept.id}", "rubric")
        seen_ids.add(concept.id)
        total_weight += concept.weight
        if FORBIDDEN_VOICE_CLAIM.search(concept.description):
            raise CalibrationError("Concept description must not mention voice, accent, or pronunciation", "rubric")
    if total_weight != 100:
        raise CalibrationError(f"Concept weights must total 100 (got {total_weight})", "rubric")

    for text_field in [
        *q.prompts.values(),
        *q.misconceptions,
        *q.acceptable_answers,
        q.reference_answer,
    ]:
        if FORBIDDEN_VOICE_CLAIM.search(str(text_field or "")):
            raise CalibrationError("Question fields must never mention voice, accent, or pronunciation", "rubric")

    for url in q.gcp_doc_citations:
        official_gcp_source_url(url)

    validate_oral_conciseness(q)
    validate_technical_translations(q)
    return q


def validate_factual_review(
    review: FactualReview | dict[str, Any],
    claims: list[SourceClaim | dict[str, Any]],
    passages: list[dict[str, Any]],
    require_passages: bool = True,
) -> FactualReview:
    r = review if isinstance(review, FactualReview) else FactualReview.model_validate(review)
    if not r.passed or r.issues:
        raise CalibrationError(
            "; ".join(r.issues) or "Independent factual review rejected the question",
            r.failure_stage,
        )
    expected_fields = {
        (c.field if isinstance(c, SourceClaim) else str(c.get("field") or ""))
        for c in claims
    }
    seen: set[str] = set()
    for check in r.claim_reviews:
        if check.field not in expected_fields or check.field in seen:
            raise CalibrationError("Independent factual review has duplicate or unknown claim fields", "rubric")
        seen.add(check.field)
        if check.verdict != "supported":
            raise CalibrationError(f"Independent factual review: {check.field}: {check.reason}", "rubric")
    if len(seen) != len(expected_fields):
        raise CalibrationError("Independent factual review omitted claim fields", "rubric")
    if r.alternatives_required and not r.alternative_answers:
        raise CalibrationError("Open architectural question lacks a source-backed valid alternative answer", "rubric")
    for alt in r.alternative_answers:
        if require_passages and alt.quote:
            assert_source_quote(alt, passages)
    return r


def _tokenize_topic_text(text: str, service_id: str = "") -> set[str]:
    service_parts = {p for p in re.split(r"[^a-z0-9]+", str(service_id or "").lower()) if p}
    tokens = re.split(r"[^a-z0-9]+", unicodedata.normalize("NFKC", str(text or "")).lower())
    return {t for t in tokens if len(t) > 2 and t not in STOP_WORDS and t not in service_parts}


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    return inter / (len(set_a) + len(set_b) - inter)


def summarize_existing_question(question: OralQuestion | dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(question, OralQuestion):
        return {
            "id": question.id,
            "title": question.title,
            "enPrompt": question.prompts.get("en-US", ""),
            "concepts": [f"{c.id}: {c.description}" for c in question.concepts],
        }
    if not isinstance(question, dict):
        return None
    qid = str(question.get("id") or "").strip()
    if not qid:
        return None
    raw_prompts = question.get("prompts")
    if isinstance(raw_prompts, OralPrompts):
        en_prompt = raw_prompts.get("en-US", "").strip()
    elif isinstance(raw_prompts, dict):
        en_prompt = str(raw_prompts.get("en-US") or raw_prompts.get("en_us") or question.get("enPrompt") or question.get("question") or "").strip()
    else:
        en_prompt = str(question.get("enPrompt") or question.get("question") or "").strip()
    raw_concepts = question.get("concepts") or []
    concepts: list[str] = []
    for c in raw_concepts:
        if isinstance(c, str):
            concepts.append(c)
        elif isinstance(c, dict):
            concepts.append(f"{c.get('id', '')}: {c.get('description', '')}".strip())
    return {
        "id": qid,
        "title": str(question.get("title") or "").strip(),
        "enPrompt": en_prompt,
        "concepts": concepts,
    }


def parse_json_from_text(raw: str) -> dict[str, Any]:
    """Extract a JSON object from model text or markdown code fences."""
    import json

    if not isinstance(raw, str) or not raw.strip():
        raise CalibrationError("Empty model response", "rubric")
    trimmed = raw.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", trimmed, re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1).strip())
    first_brace = trimmed.find("{")
    last_brace = trimmed.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return json.loads(trimmed[first_brace : last_brace + 1])
    return json.loads(trimmed)


def find_duplicate_or_overlapping_question(
    question: OralQuestion | dict[str, Any],
    avoid_questions: list[Any] | tuple[Any, ...] = (),
    avoid_ids: list[str] | tuple[str, ...] = (),
    *,
    prompt_threshold: float = 0.32,
    concept_threshold: float = 0.45,
    embedder: Any | None = None,
    embedding_store: Any | None = None,
    cosine_threshold: float = 0.88,
    usage_tracker: Any | None = None,
) -> dict[str, Any] | None:
    q = question if isinstance(question, OralQuestion) else OralQuestion.model_validate(question)
    blocked = {str(i).strip() for i in avoid_ids if str(i).strip()}
    if q.id in blocked:
        return {"reason": "duplicate_id", "matchId": q.id}

    norm_title = normalize_text(q.title)
    norm_prompt = normalize_text(q.prompts.get("en-US", ""))
    cand_prompt_tokens = _tokenize_topic_text(f"{q.title} {q.prompts.get('en-US', '')}", q.service_id)
    cand_concept_tokens = _tokenize_topic_text(
        " ".join(f"{c.id} {c.description}" for c in q.concepts),
        q.service_id,
    )

    cand_vec: list[float] | None = None
    if embedder is not None:
        from agents.task_dedup import _call_embed

        cand_emb_text = (
            f"Service: {q.service_id}\nTitle: {q.title}\nPrompt: {q.prompts.get('en-US', '')}\n"
            + "\n".join(f"Concept {c.id}: {c.description}" for c in q.concepts)
        )
        cand_vec = _call_embed(embedder, cand_emb_text, usage_tracker=usage_tracker, task_id=q.id)

    for raw_existing in avoid_questions:
        existing = summarize_existing_question(raw_existing)
        if not existing:
            continue
        if existing["id"] == q.id:
            return {"reason": "duplicate_id", "matchId": existing["id"], "matchTitle": existing["title"]}
        if norm_title and norm_title == normalize_text(existing["title"]):
            return {"reason": "duplicate_title", "matchId": existing["id"], "matchTitle": existing["title"]}
        if norm_prompt and norm_prompt == normalize_text(existing["enPrompt"]):
            return {"reason": "duplicate_prompt", "matchId": existing["id"], "matchTitle": existing["title"]}
        ex_prompt_tokens = _tokenize_topic_text(f"{existing['title']} {existing['enPrompt']}", q.service_id)
        prompt_sim = _jaccard_similarity(cand_prompt_tokens, ex_prompt_tokens)
        if prompt_sim >= prompt_threshold:
            return {
                "reason": "overlapping_prompt",
                "similarity": round(prompt_sim, 4),
                "matchId": existing["id"],
                "matchTitle": existing["title"],
            }
        ex_concept_tokens = _tokenize_topic_text(" ".join(existing["concepts"]), q.service_id)
        concept_sim = _jaccard_similarity(cand_concept_tokens, ex_concept_tokens)
        if concept_sim >= concept_threshold:
            return {
                "reason": "overlapping_concepts",
                "similarity": round(concept_sim, 4),
                "matchId": existing["id"],
                "matchTitle": existing["title"],
            }
        if cand_vec is not None and embedder is not None:
            from agents.task_dedup import _call_embed, cosine_similarity

            ex_emb_text = (
                f"Service: {q.service_id}\nTitle: {existing['title']}\nPrompt: {existing['enPrompt']}\n"
                + "\n".join(existing["concepts"])
            )
            if embedding_store is not None:
                ex_vec = embedding_store.get_or_compute(
                    f"oral:{existing['id']}",
                    ex_emb_text,
                    embedder,
                    usage_tracker=usage_tracker,
                    task_id=q.id,
                )
            else:
                ex_vec = _call_embed(embedder, ex_emb_text, usage_tracker=usage_tracker, task_id=q.id)
            if ex_vec is not None:
                cos_sim = cosine_similarity(cand_vec, ex_vec)
                if cos_sim >= cosine_threshold:
                    return {
                        "reason": "overlapping_embedding",
                        "similarity": round(cos_sim, 4),
                        "matchId": existing["id"],
                        "matchTitle": existing["title"],
                    }
    return None


def classify_failure_stage(error_or_message: Any) -> Literal["topic", "rubric", "localization"]:
    if hasattr(error_or_message, "failure_stage") and error_or_message.failure_stage in ("topic", "rubric", "localization"):
        return error_or_message.failure_stage
    msg = str(error_or_message or "")
    if re.search(
        r"already used|overlaps too closely|Read-Aloud|duplicate_id|duplicate_title|duplicate_prompt|overlapping_prompt|overlapping_concepts|Question id is|Question serviceId is",
        msg,
        re.IGNORECASE,
    ):
        return "topic"
    if re.search(
        r"Mandarin prompt|Cantonese-only characters|Hong Kong prompt|mistranslates|Synthetic goodZhHk failed|Question prompt for zh-",
        msg,
        re.IGNORECASE,
    ):
        return "localization"
    return "rubric"


def grade_answer(
    assessment: AnswerAssessment | dict[str, Any],
    question: OralQuestion | dict[str, Any],
    transcript: str,
) -> dict[str, Any]:
    """Two-Phase NFKC Verbatim Substring Verifier.

    Phase 1: LLM/Evaluator outputs per-concept {id, verdict, evidence} + feedback (never a direct score).
    Phase 2: Deterministically verify that every 'met'/'contradicted' concept quotes a verbatim substring
    from the student's current transcript, and compute the integer score = sum(met weights).
    """
    q = question if isinstance(question, OralQuestion) else OralQuestion.model_validate(question)
    a = assessment if isinstance(assessment, AnswerAssessment) else AnswerAssessment.model_validate(assessment)
    if FORBIDDEN_VOICE_CLAIM.search(a.feedback):
        raise CalibrationError("Feedback must not comment on voice, accent, or pronunciation", "rubric")
    if len(a.concepts) != len(q.concepts):
        raise CalibrationError("Answer assessment must account for every concept", "rubric")

    approved_by_id = {c.id: c for c in q.concepts}
    seen_ids: set[str] = set()
    norm_transcript = normalize_text(transcript)
    if not norm_transcript:
        raise CalibrationError("Transcript is empty", "rubric")

    score = 0
    verified_concepts: list[dict[str, Any]] = []
    for item in a.concepts:
        if item.id not in approved_by_id or item.id in seen_ids:
            raise CalibrationError(f"Unknown or duplicate concept in assessment: {item.id}", "rubric")
        seen_ids.add(item.id)
        approved = approved_by_id[item.id]
        if item.verdict == "missing":
            if item.evidence != "":
                raise CalibrationError("Missing concepts must have empty evidence", "rubric")
        else:
            norm_ev = normalize_text(item.evidence)
            if not norm_ev or norm_ev not in norm_transcript:
                raise CalibrationError(
                    f"Answer evidence for '{item.id}' must quote a verbatim substring from the current transcript",
                    "rubric",
                )
        if item.verdict == "met":
            score += approved.weight
        verified_concepts.append({
            "id": item.id,
            "verdict": item.verdict,
            "evidence": item.evidence,
            "weight": approved.weight,
        })

    return {
        "score": score,
        "passed": score >= 60,
        "breakdown": {"understanding": score},
        "concepts": verified_concepts,
        "feedback": a.feedback.strip(),
    }


def deterministic_keyword_grader(
    question: OralQuestion | dict[str, Any],
    transcript: str,
) -> AnswerAssessment:
    """Deterministic keyword/paraphrase evaluator that extracts verbatim substring evidence from transcript."""
    q = question if isinstance(question, OralQuestion) else OralQuestion.model_validate(question)
    raw_text = str(transcript or "").strip()
    norm_full = normalize_text(raw_text)

    verdicts: list[ConceptGradeVerdict] = []
    met_labels: list[str] = []
    missing_labels: list[str] = []

    for concept in q.concepts:
        candidates = list(concept.keywords)
        if not candidates:
            # Extract distinctive 4+ char technical terms from concept description
            candidates = [
                w for w in re.findall(r"[A-Za-z0-9_/-]{4,}", concept.description)
                if w.lower() not in STOP_WORDS
            ][:8]
        matched_quote = ""
        for kw in candidates:
            kw_clean = kw.strip()
            if not kw_clean:
                continue
            pattern = re.compile(re.escape(kw_clean), re.IGNORECASE)
            m = pattern.search(raw_text)
            if m:
                matched_quote = raw_text[m.start() : m.end()]
                break
            if normalize_text(kw_clean) and normalize_text(kw_clean) in norm_full:
                matched_quote = kw_clean
                break

        if matched_quote:
            verdicts.append(ConceptGradeVerdict(id=concept.id, verdict="met", evidence=matched_quote))
            met_labels.append(concept.id)
        else:
            verdicts.append(ConceptGradeVerdict(id=concept.id, verdict="missing", evidence=""))
            missing_labels.append(concept.id)

    if not missing_labels:
        feedback = f"Excellent architectural explanation covering all required concepts ({', '.join(met_labels)})."
    elif met_labels:
        feedback = f"Covered {', '.join(met_labels)}, but still missing: {', '.join(missing_labels)}."
    else:
        feedback = f"Please explain the core architectural concepts: {', '.join(missing_labels)}."

    return AnswerAssessment(concepts=verdicts, feedback=feedback)


def verify_and_calibrate_question(
    candidate: dict[str, Any],
    target_meta: dict[str, Any] | None = None,
    *,
    grader_fn: Callable[[OralQuestion, str, str], AnswerAssessment | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all 5 deterministic gates on a candidate question and its synthetic calibration transcripts."""
    meta = target_meta or {}
    raw_q = candidate.get("question") or candidate
    question = validate_question(raw_q)

    dup = find_duplicate_or_overlapping_question(
        question,
        avoid_questions=meta.get("avoid_questions") or meta.get("avoidQuestions") or (),
        avoid_ids=meta.get("avoid_ids") or meta.get("avoidIds") or (),
    )
    if dup:
        raise CalibrationError(
            f"Candidate question '{question.id}' overlaps existing question '{dup.get('matchId')}' ({dup['reason']})",
            "topic",
        )

    if meta.get("factual_review") is not None:
        validate_factual_review(
            meta["factual_review"],
            meta.get("source_claims") or [],
            meta.get("source_passages") or [],
            require_passages=bool(meta.get("require_source_passages", False)),
        )

    raw_transcripts = candidate.get("synthetic_transcripts") or candidate.get("syntheticTranscripts")
    if not raw_transcripts:
        raise CalibrationError("syntheticTranscripts (goodEn, goodZhHk, wrongMisconception) are required", "rubric")
    transcripts = (
        raw_transcripts
        if isinstance(raw_transcripts, SyntheticTranscripts)
        else SyntheticTranscripts.model_validate(raw_transcripts)
    )

    eval_fn = grader_fn or (lambda q, t, _lang: deterministic_keyword_grader(q, t))

    en_grade = grade_answer(eval_fn(question, transcripts.good_en, "en-US"), question, transcripts.good_en)
    if not en_grade["passed"] or en_grade["score"] < 80:
        raise CalibrationError(
            f"Synthetic goodEn failed calibration (score={en_grade['score']}, expected >=80)",
            "rubric",
        )

    hk_grade = grade_answer(eval_fn(question, transcripts.good_zh_hk, "zh-HK"), question, transcripts.good_zh_hk)
    if not hk_grade["passed"] or hk_grade["score"] < 80:
        raise CalibrationError(
            f"Synthetic goodZhHk failed calibration (score={hk_grade['score']}, expected >=80)",
            "localization",
        )

    wrong_grade = grade_answer(
        eval_fn(question, transcripts.wrong_misconception, "en-US"),
        question,
        transcripts.wrong_misconception,
    )
    if wrong_grade["passed"] or wrong_grade["score"] >= 60:
        raise CalibrationError(
            f"Synthetic wrongMisconception passed unexpectedly (score={wrong_grade['score']}, expected <60)",
            "rubric",
        )

    alt_score: int | None = None
    if transcripts.valid_alternative.strip():
        alt_grade = grade_answer(
            eval_fn(question, transcripts.valid_alternative, "en-US"),
            question,
            transcripts.valid_alternative,
        )
        if not alt_grade["passed"] or alt_grade["score"] < 80:
            raise CalibrationError(
                f"Synthetic validAlternative failed calibration (score={alt_grade['score']}, expected >=80)",
                "rubric",
            )
        alt_score = alt_grade["score"]

    return {
        "question": question,
        "calibration": {
            "goodEnScore": en_grade["score"],
            "goodZhHkScore": hk_grade["score"],
            "wrongMisconceptionScore": wrong_grade["score"],
            **({"validAlternativeScore": alt_score} if alt_score is not None else {}),
        },
    }
