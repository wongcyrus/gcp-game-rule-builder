"""Unit tests for the Google ADK 4-Agent Cyclic Oral Question Generator & Two-Phase NFKC Verifier."""
from __future__ import annotations

import asyncio
import pytest

from agents.gcp_oral_question_workflow import (
    GcpOralQuestionWorkflowAgent,
    OralCalibrationBundle,
    OralRubricDraft,
    OralScenarioCandidate,
    create_oral_question_workflow_agent,
    create_oral_rubric_author_agent,
    generate_or_refresh_oral_question,
    validate_oral_rubric_local,
)
from agents.adk_runtime import get_agent_guard, get_agent_skill_names
from agents.oral_question_quality import (
    AnswerAssessment,
    CalibrationError,
    ConceptGradeVerdict,
    FactualReview,
    OralConcept,
    OralQuestion,
    SourceClaim,
    SyntheticTranscripts,
    bind_source_evidence,
    classify_failure_stage,
    find_duplicate_or_overlapping_question,
    grade_answer,
    official_gcp_source_url,
    validate_factual_review,
    validate_question,
    validate_source_claims,
    verify_and_calibrate_question,
)


def _sample_question(**overrides) -> dict:
    base = {
        "id": "cloudrun-concurrency-tuning",
        "serviceId": "run",
        "version": 1,
        "status": "draft",
        "title": "Cloud Run Concurrency & Cold-Start Tuning",
        "prompts": {
            "en-US": "Your Cloud Run API runs a CPU-heavy image model and hits latency spikes when 80 requests share one container. How should you configure concurrency and minimum instances?",
            "zh-HK": "你嘅 Cloud Run API 行緊高 CPU 嘅模型，當 80 個 request 入同一個 container 就會好慢。你點樣設定 concurrency 同埋 min-instances 嚟解決呢個問題？",
            "zh-TW": "您的 Cloud Run API 執行高 CPU 負載的模型，當 80 個請求共用同一個容器時會出現延遲。您應該如何設定並行數與最小執行個體數？",
        },
        "concepts": [
            {
                "id": "lower_concurrency",
                "description": "Lower container concurrency (e.g. --concurrency=1 to 4) so CPU-bound requests do not contend inside one instance.",
                "weight": 55,
                "keywords": ["concurrency", "1", "cpu-bound", "contend", "並行"],
            },
            {
                "id": "min_instances_warm",
                "description": "Set --min-instances (>= 1) to keep warm instances ready and eliminate cold-start spikes during bursts.",
                "weight": 45,
                "keywords": ["min-instances", "minimum instances", "warm", "cold-start", "cold start"],
            },
        ],
        "misconceptions": [
            "Increasing concurrency to 1000 always speeds up CPU-bound container workloads.",
        ],
        "acceptableAnswers": [
            "Set concurrency to 1 for CPU-heavy inference and configure min-instances=1 or CPU boost to avoid cold starts.",
        ],
        "referenceAnswer": "Lower Cloud Run concurrency to 1 (or a small number matching vCPU cores) so CPU-bound requests do not starve each other, and set --min-instances >= 1 to keep warm containers ready.",
        "gcpDocCitations": [
            "https://cloud.google.com/run/docs/configuring/concurrency",
            "https://cloud.google.com/run/docs/configuring/min-instances",
        ],
    }
    base.update(overrides)
    return base


def test_validate_question_enforces_weights_cantonese_and_pitr_glossary() -> None:
    q = validate_question(_sample_question())
    assert q.id == "cloudrun-concurrency-tuning"
    assert sum(c.weight for c in q.concepts) == 100

    # Weights not totaling 100 -> rubric error
    bad_weights = _sample_question(
        concepts=[
            {"id": "c1", "description": "Concept 1", "weight": 50},
            {"id": "c2", "description": "Concept 2", "weight": 40},
        ]
    )
    with pytest.raises(CalibrationError) as exc_info:
        validate_question(bad_weights)
    assert exc_info.value.failure_stage == "rubric"

    # Mandarin prompt containing Cantonese-only chars -> localization error
    bad_mandarin = _sample_question(
        prompts={
            **_sample_question()["prompts"],
            "zh-TW": "你嘅 Cloud Run 點樣設定喺邊度？",
        }
    )
    with pytest.raises(CalibrationError) as exc_info:
        validate_question(bad_mandarin)
    assert exc_info.value.failure_stage == "localization"

    # PITR mistranslation as 點對點 (point-to-point) -> localization error
    bad_pitr = _sample_question(
        prompts={
            "en-US": "How does Cloud SQL point-in-time recovery (PITR) protect your database from accidental table drops?",
            "zh-HK": "你嘅 Cloud SQL 點樣用點對點恢復嚟保護資料庫入面嘅 table？",
            "zh-TW": "您的 Cloud SQL 如何啟用時間點還原 (PITR)？",
        }
    )
    with pytest.raises(CalibrationError) as exc_info:
        validate_question(bad_pitr)
    assert exc_info.value.failure_stage == "localization"
    assert "point-in-time recovery" in str(exc_info.value)


def test_duplicate_and_jaccard_overlap_detection() -> None:
    existing = [_sample_question()]
    # Exact ID collision
    dup_id = find_duplicate_or_overlapping_question(_sample_question(), avoid_questions=existing)
    assert dup_id and dup_id["reason"] == "duplicate_id"

    # Different ID & title, but overlapping prompt tokens
    paraphrased = _sample_question(
        id="cloudrun-cpu-concurrency-2",
        title="Tuning Cloud Run CPU Concurrency",
        prompts={
            **_sample_question()["prompts"],
            "en-US": "When a Cloud Run API runs a CPU-heavy image model and hits latency spikes with 80 requests sharing one container, how should you configure concurrency and minimum instances?",
        },
    )
    overlap = find_duplicate_or_overlapping_question(paraphrased, avoid_questions=existing)
    assert overlap and overlap["reason"] == "overlapping_prompt"


def test_two_phase_nfkc_verbatim_grader_blocks_hallucinated_evidence() -> None:
    q = validate_question(_sample_question())
    transcript = "We should lower concurrency to 1 for the CPU-bound model and set min-instances to keep warm containers ready."

    # Valid verbatim evidence
    valid_assessment = AnswerAssessment(
        concepts=[
            ConceptGradeVerdict(id="lower_concurrency", verdict="met", evidence="lower concurrency to 1"),
            ConceptGradeVerdict(id="min_instances_warm", verdict="met", evidence="set min-instances to keep warm"),
        ],
        feedback="Great explanation of concurrency and min-instances!",
    )
    graded = grade_answer(valid_assessment, q, transcript)
    assert graded["score"] == 100
    assert graded["passed"] is True

    # Hallucinated evidence not present in transcript -> rejected!
    hallucinated = AnswerAssessment(
        concepts=[
            ConceptGradeVerdict(id="lower_concurrency", verdict="met", evidence="set --concurrency=1 in gcloud"),
            ConceptGradeVerdict(id="min_instances_warm", verdict="missing", evidence=""),
        ],
        feedback="Good start.",
    )
    with pytest.raises(CalibrationError, match="verbatim substring"):
        grade_answer(hallucinated, q, transcript)

    # Forbidden voice/accent claim in feedback -> rejected!
    voice_claim = AnswerAssessment(
        concepts=[
            ConceptGradeVerdict(id="lower_concurrency", verdict="met", evidence="lower concurrency to 1"),
            ConceptGradeVerdict(id="min_instances_warm", verdict="missing", evidence=""),
        ],
        feedback="Your pronunciation and accent were very clear!",
    )
    with pytest.raises(CalibrationError, match="pronunciation"):
        grade_answer(voice_claim, q, transcript)


def test_source_claim_binding_and_factual_review_validation() -> None:
    q = validate_question(_sample_question())
    assert official_gcp_source_url("https://cloud.google.com/run/docs/configuring/concurrency#section") == (
        "https://cloud.google.com/run/docs/configuring/concurrency"
    )
    with pytest.raises(CalibrationError):
        official_gcp_source_url("https://evil.example.com/run/docs")

    passages = [
        {
            "url": "https://cloud.google.com/run/docs/configuring/concurrency",
            "text": "By default, each Cloud Run instance can receive up to 80 concurrent requests. For CPU-bound workloads, lower container concurrency to 1 so requests do not contend for CPU.",
        },
        {
            "url": "https://cloud.google.com/run/docs/configuring/min-instances",
            "text": "Configure minimum instances (--min-instances) to keep warm container instances active and prevent cold-start latency spikes.",
        },
    ]
    raw_claims = [
        SourceClaim(
            field="enPrompt",
            claim="Cloud Run defaults to 80 concurrent requests per container.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/concurrency",
        ),
        SourceClaim(
            field="concepts.lower_concurrency",
            claim="Lower container concurrency to 1 for CPU-bound workloads.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/concurrency",
        ),
        SourceClaim(
            field="concepts.min_instances_warm",
            claim="Set --min-instances to keep warm instances and prevent cold-start spikes.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/min-instances",
        ),
        SourceClaim(
            field="misconceptions.0",
            claim="High concurrency causes CPU contention on CPU-bound workloads.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/concurrency",
        ),
        SourceClaim(
            field="acceptableAnswers.0",
            claim="Combine concurrency=1 with min-instances.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/min-instances",
        ),
        SourceClaim(
            field="referenceAnswer",
            claim="Lower concurrency and set min-instances.",
            sourceUrl="https://cloud.google.com/run/docs/configuring/concurrency",
        ),
    ]
    bound = [bind_source_evidence(c, passages, require_passages=True) for c in raw_claims]
    validate_source_claims(q, bound, passages, require_passages=True)

    review = FactualReview(
        passed=True,
        failureStage="rubric",
        issues=[],
        claimReviews=[
            {"field": c.field, "verdict": "supported", "reason": "Verified against official Cloud Run docs."}
            for c in bound
        ],
        alternativesRequired=False,
        alternativeReason="Focused Cloud Run concurrency & min-instances configuration question.",
        alternativeAnswers=[],
    )
    validated_review = validate_factual_review(review, bound, passages, require_passages=True)
    assert validated_review.passed is True


def test_four_agent_cyclic_graph_routes_localization_failure_and_preserves_upstream() -> None:
    miner_calls = 0
    rubric_calls = 0
    localizer_calls = 0
    critic_calls = 0

    def miner(_prompt: str) -> OralScenarioCandidate:
        nonlocal miner_calls
        miner_calls += 1
        return OralScenarioCandidate(
            serviceId="run",
            candidateId="cloudrun-concurrency-tuning",
            interviewTopic="Cloud Run concurrency vs min-instances",
            commonQuestion="How do you tune Cloud Run concurrency and cold starts for CPU-heavy inference?",
            typicalCommunityAnswer="Set concurrency=1 and min-instances=1.",
            suspectedOutdatedClaims=["Increasing concurrency to 1000 speeds up CPU tasks."],
            webCitations=["https://cloud.google.com/run/docs/configuring/concurrency"],
        )

    def rubric_author(_prompt: str) -> OralRubricDraft:
        nonlocal rubric_calls
        rubric_calls += 1
        q = _sample_question()
        return OralRubricDraft(
            id=q["id"],
            serviceId=q["serviceId"],
            title=q["title"],
            enPrompt=q["prompts"]["en-US"],
            concepts=q["concepts"],
            misconceptions=q["misconceptions"],
            acceptableAnswers=q["acceptableAnswers"],
            referenceAnswer=q["referenceAnswer"],
            gcpDocCitations=q["gcpDocCitations"],
            sourceClaims=[],
        )

    def localizer(_prompt: str) -> OralQuestion:
        nonlocal localizer_calls
        localizer_calls += 1
        q = _sample_question()
        if localizer_calls == 1:
            # Cycle 1: inject Cantonese-only character into Mandarin zh-TW to trigger a localization loop-back!
            q["prompts"]["zh-TW"] = "你嘅 Cloud Run 點樣設定並行數喺邊度？"
        return OralQuestion.model_validate(q)

    def critic(_prompt: str) -> OralCalibrationBundle:
        nonlocal critic_calls
        critic_calls += 1
        q = _sample_question()
        if critic_calls == 1:
            q["prompts"]["zh-TW"] = "你嘅 Cloud Run 點樣設定並行數喺邊度？"
        return OralCalibrationBundle(
            question=OralQuestion.model_validate(q),
            syntheticTranscripts=SyntheticTranscripts(
                goodEn="We should lower concurrency to 1 for the CPU-bound model and set min-instances to keep warm containers ready.",
                goodZhHk="我哋應該將 concurrency 調低到 1 避免 CPU-bound 爭資源，同埋設定 min-instances 保持 warm container。",
                wrongMisconception="We should increase maximum instances to 500 without changing anything else.",
            ),
        )

    result = asyncio.run(
        generate_or_refresh_oral_question(
            service_id="run",
            miner_agent=miner,
            rubric_author_agent=rubric_author,
            localizer_agent=localizer,
            calibration_critic_agent=critic,
            max_attempts=3,
        )
    )

    assert result["cycles"] == 2
    # Crucial Loop Engineering property: Miner and Rubric Author ran ONLY ONCE;
    # Cycle 2 routed directly from calibration_critic -> trilingual_localizer!
    assert miner_calls == 1
    assert rubric_calls == 1
    assert localizer_calls == 2
    assert critic_calls == 2
    assert result["calibration"]["goodEnScore"] == 100
    assert result["calibration"]["goodZhHkScore"] == 100
    assert result["calibration"]["wrongMisconceptionScore"] == 0
    assert 'calibration_critic -. "conditional loop: localization (1x)" .-> trilingual_localizer' in (
        result["trace"]["topology"]["mermaid"]
    )
    assert classify_failure_stage("Mandarin prompt (zh-TW) contains Cantonese-only characters") == "localization"


def test_adk_workflow_agent_wires_sub_agents_skill_toolset_and_local_validator() -> None:
    workflow_agent = create_oral_question_workflow_agent(enable_google_docs=False, skill_tags=["run", "iam"])
    assert isinstance(workflow_agent, GcpOralQuestionWorkflowAgent)
    sub_names = [a.name for a in workflow_agent.sub_agents]
    assert sub_names == [
        "GcpOralScenarioMinerAgent",
        "GcpDocsRubricAuthorAgent",
        "GcpTrilingualLocalizerAgent",
        "GcpOralFactualReviewAgent",
        "GcpOralCalibrationCriticAgent",
    ]
    rubric_agent = workflow_agent.sub_agents[1]
    assert get_agent_guard(rubric_agent) is not None
    loaded_skills = get_agent_skill_names(rubric_agent)
    assert "gcp-game-tf" in loaded_skills

    q = _sample_question()
    draft_json = OralRubricDraft(
        id=q["id"],
        serviceId=q["serviceId"],
        title=q["title"],
        enPrompt=q["prompts"]["en-US"],
        concepts=q["concepts"],
        misconceptions=q["misconceptions"],
        acceptableAnswers=q["acceptableAnswers"],
        referenceAnswer=q["referenceAnswer"],
        gcpDocCitations=q["gcpDocCitations"],
    ).model_dump_json(by_alias=True)
    assert validate_oral_rubric_local(draft_json).startswith("VALID:")

