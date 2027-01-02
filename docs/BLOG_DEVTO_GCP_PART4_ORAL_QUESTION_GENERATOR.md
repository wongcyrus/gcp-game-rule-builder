---
title: "Part 7: Gen-Question on Google ADK — 4-Agent Cyclic Oral Question Bank Generator with MCP & SkillToolset"
published: false
description: "How we adapted Loop Engineering to build a 4-Agent Cyclic Google ADK Oral Question Bank Generator using Google Developer Knowledge MCP, 21 LAZY ADK Skills, spoken HK Cantonese (zh-HK) guards, and 3-way NFKC calibration."
tags: gcp, googleadk, gemini, gde
series: "HKIIT Cloud Guardians & Autonomous Google ADK Lab Generator"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_part4_oral_gen_gde.jpg?v=2
---

<!-- Dev.to Publishing Note: Select the "Google Developer Experts" organization before publishing. -->

{% youtube Fa7r0hW3a1Y %}

> 🎬 **[Watch the Official Master Promotion Video (`https://youtu.be/Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)** · **[Part 3: 6-Agent Motion-Comic Story (`https://youtu.be/UTMD8m_FJo4`)](https://youtu.be/UTMD8m_FJo4)** · **[Part 4: Google ADK Architecture (`https://youtu.be/jomz9n-c4Xw`)](https://youtu.be/jomz9n-c4Xw)**

> 📺 **Full Video Playlist:** [HKIIT Cloud Guardians — Official Demos & Google ADK Guides (All 14 Videos)](https://www.youtube.com/playlist?list=PLNSMDTV0RoT4)

> **Series Overview**:
> - **Part 1**: *Learn Google Cloud by Playing a Cloud Guardians RPG* — the gamified learning experience, 36-floor real-scale HKDI & IVE (Lee Wai Lee) Campus / HKIIT, Living GCP Architecture World, Buddy Trails, **4 real Firestore DB score paths** (live GCP CloudMon labs with zero `???` masking, 101 speak-once GCP concepts, Voice-Only Oral Defense, and 16 graded GCP mini-games) + 3 hidden campus Easter eggs & 8 lore scrolls, 5 on-device Gemma 4 E2B WebGPU UX capabilities, `Solo mode` ↔ `Join campus` with contextual nearby `Private chat`, Trilingual UI switcher (`EN` | `繁體` | `简体`), and classroom Exam Mode.
> - **Part 2**: *Inside HKIIT Cloud Guardians* — why classmates meet over WebSockets (`Open`/`Close` campus toggle + `Solo mode` ↔ `Join campus`) while practical labs are graded through Cloud Workflows, plus Firebase admission, 4-path gradebook with Oral Round/Epoch rotation & live `💸 Gemini Spend`, up to **7-sheet `.xlsx`** gradebooks, 4-layer anti-cheat hardening, and 36-floor collision verification.
> - **Part 3**: *Why We Built a 6-Agent, 4-Loop GCP Learning Exercise Generator* — how hands-on Terraform/pytest tasks are autonomously created with Google ADK, fresh session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 4**: *Inside Google ADK — 6-Agent BaseAgent Streaming, Native SkillToolset, FinOps & Lean MCP* — `BaseAgent` 6-agent graph streaming, native `SkillToolset` (`21` skills), `after_model_callback` FinOps, and Lean MCP (zero Terraform Docker).
> - **Part 5**: *One Complete `$0.26` Cycle & `$80` Scale-Up — 6-Agent Prompts, 16 Artifacts & 226 Verified Labs* — real prompts, all 16 output artifacts, and live `$80` (`93.7%` pass rate) scale-up benchmarks.
> - **Part 6**: *5 On-Device Gemma 4 E2B WebGPU UX Capabilities & 100% Server-Side Voice-Only Oral Defense (`gemini-decision-2`)* — Classic Web Worker OPFS architecture, multi-turn `preface.tools` (`apply_trainer_look`), `1,080` GCP-themed trainer names, and 100% server-side Voice-Only Trilingual Oral & Concept Grading via Vertex AI Decisions API (`gemini-decision-2`, `0` output tokens, `~$0.000044/call`) + `gemini-3.1-flash-lite` failover, SHA-256 voice hash anti-sharing, and live Teacher Oral Marks & Gemini Spend reports.
> - **Part 7 (this post)**: *Gen-Question on Google ADK — 4-Agent Cyclic Oral Question Bank Generator with MCP & SkillToolset* — how `GcpOralQuestionWorkflowAgent` mines, grounds in official `cloud.google.com` docs via Developer Knowledge MCP + 21 ADK skills, localizes into spoken HK Cantonese (`zh-HK`), and calibrates 100-point oral rubrics.

## TL;DR

- **Adapting `gen-question` Loop Engineering to Google ADK (`agents/gcp_oral_question_workflow.py`):** In **Part 6**, we replaced clickable multiple-choice kiosks with a **Voice-Only Trilingual Oral Architecture Defense**. To scale the server-side oral question bank without hand-writing trilingual rubrics, we built **`GcpOralQuestionWorkflowAgent(BaseAgent)`**—a 4-node cyclic **Google ADK** pipeline inspired by our earlier *Legend of AWS Warrior v2* `gen-question` architecture and upgraded for Google Cloud.
- **Official Google Developer Knowledge MCP + 21 `LAZY` ADK Skills:** Node 2 (`GcpDocsRubricAuthorAgent`, `gemini-4-carbon`) queries live `cloud.google.com` pages via **Google Developer Knowledge MCP** (`search_documents`, `get_documents`, `batch_get_documents`) and loads domain-matched cards from our **21 official Google Cloud & HashiCorp ADK `SkillToolset` skills** (`SkillDiscoveryMode.LAZY`) under `AdkToolGuardMiddleware` (`_DOC_OFFLOAD_TOOLS` offloads doc payloads `> 10,000` chars to disk).
- **5 Deterministic Quality Gates + 3-Way Live `NFKC` Calibration (`agents/oral_question_quality.py`):** Every candidate question must pass:
    1. **Schema & Spoken Conciseness Gate** (`2–8` concepts summing strictly to `100`, `<= 360` chars, `<= 3` sentences, zero numbered sub-question lists),
    2. **Hybrid Semantic Deduplication Gate** (stopword-filtered Jaccard `< 0.32` prompt / `< 0.45` concept signature + Vertex AI `gemini-embedding-001` cosine similarity `< 0.88`),
    3. **Spoken HK Cantonese (`zh-HK`) & Glossary Gate** (requires conversational Cantonese particles like `你嘅 / 點樣 / 入面 / 唔會` with natural English GCP code-switching, blocks `CANTONESE_ONLY_CHARS` leakage into `zh-TW`, and enforces `PITR = 時間點還原`),
    4. **Source-Backed Factual Review Gate** (`bind_source_evidence` verifies verbatim `cloud.google.com` excerpts before an isolated `GcpOralFactualReviewAgent` audits every field), and
    5. **3-Way Live Calibration Gate** (runs the exact Two-Phase `NFKC` Verbatim Substring Grader against synthetic `goodEn`, `goodZhHk`, and `wrongMisconception` transcripts—requiring `goodEn >= 80`, `goodZhHk >= 80`, and `wrongMisconception < 60`).
- **Targeted Fault-Isolated Loop-Back Routing (`classify_failure_stage`):** Instead of restarting the entire 4-agent pipeline on failure, `classify_failure_stage()` routes defects back to the exact responsible node (`"localization"` → Node 3, `"rubric"` → Node 2, `"topic"` → Node 1), preserving verified upstream work and cutting retry token spend by `50–70%`.
- **Full 35-Service Generation & 100% Server-Side Classroom FinOps (`~$0.12` per Oral Question vs. `~$0.26–$0.77` per Terraform Lab):** Generating and calibrating all **35 GCP services** (`1,484,439` tokens across `32` newly generated services, `100%` first-cycle pass rate) cost **`$3.84 USD` total (`~$0.120 USD / question`)**, while ongoing official classroom oral & concept grading runs **100% server-side** (zero answer keys in client JS, SHA-256 voice audio hash anti-sharing returning `409 Conflict` on shared recordings, server-only 101 concept catalog, and a `$0.05/day` per-student Gemini spend circuit breaker) at **`~$0.000044 / attempt`** via Vertex AI Decisions API **`gemini-decision-2`** (`$0.10/1M` input, **`$0.00` output tokens**, single prefill pass) with automatic **`gemini-3.1-flash-lite`** Preview failover and live 24h-cached Cloud Billing Catalog API spend tracking in `/api/admin/gemini-spend`.

![Part 7 TL;DR Infographic — Autonomous GCP Oral Question Bank Generator on Google ADK](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/tldr_part7_oral_question_generator.jpg?v=1)
<figcaption>Part 7 at a glance — 4-agent cyclic Google ADK pipeline, Developer Knowledge MCP + 21 LAZY skills, 5 deterministic calibration gates, and fault-isolated back-edges.</figcaption>

***

## 1. Why Oral Architecture Questions Need Their Own Loop-Engineering Pipeline

In **Parts 3–5**, we showed how **`GcpRuleBuilderWorkflowAgent`** authors 16-file Terraform + `pytest` hands-on labs. Why couldn't we just ask a single LLM prompt to generate oral defense questions for **Part 6**?

Because an oral architecture question fails in completely different ways from a Terraform lab:

1. **Multi-Part Written Essay Prompts Ruin 30-Second Spoken Defenses:** Without strict structural gates, LLMs write 500-character prompts with numbered sub-questions (`(1) Explain X, (2) Compare Y, (3) List Z`) that are unnatural to answer aloud in 20–45 seconds.
2. **Subtle Google Cloud Folklore & Outdated Myths:** An ungrounded LLM will happily write a rubric claiming that *"Cloud Run always throttles CPU between requests even when `--no-cpu-throttling` is enabled"* or that *"Cloud SQL Regional HA automatically serves read traffic from the standby instance"*. Every rubric concept weight and `forbiddenVoiceClaim` must be anchored to verbatim excerpts from official **`cloud.google.com`** documentation.
3. **Written Standard Chinese (`書面語`) vs. Real Spoken Hong Kong Cantonese (`口語 zh-HK`):** In Hong Kong university viva exams, students speak natural **Cantonese (`口語`)** mixed with English Google Cloud terms (*"如果我哋喺 Cloud Run 開咗 `--no-cpu-throttling`，background thread 先至唔會喺 request 之間被 throttle..."*). Conversely, Mainland/Taiwan Mandarin (`zh-TW`) must use clean Standard Written Chinese without Cantonese-only characters (`嘅`, `啲`, `咗`, `唔`, `喺`, `係`) or mistranslating **Point-in-Time Recovery (PITR)** as *"點對點恢復"* (peer-to-peer recovery) instead of **`時間點還原`**.
4. **Un-Calibrated Keyword Rubrics Either Pass Everything or Fail Native Speakers:** A rubric is only production-ready if a realistic spoken English answer (`goodEn`) and spoken Cantonese answer (`goodZhHk`) both score **`>= 80 / 100`**, while a plausible misconception answer (`wrongMisconception`) scores **`< 60 / 100`** under the exact same Two-Phase `NFKC` Verbatim Substring Grader used in the game.

> **Why this design? (CI/CD Drift Detection, Automatic Catch-Up & Fresh Private Oral Banks):** Hand-writing trilingual (`EN` / `zh-HK` / `zh-TW`) oral rubrics with verbatim `cloud.google.com` citations is slow, and static oral banks silently rot as Google Cloud updates service defaults, ships new features, or retires Vertex AI models (like `gemini-2.5-flash`). Grounding `GcpOralQuestionWorkflowAgent` in live **Google Developer Knowledge MCP** + 21 synced `SkillToolset` skills lets **CI/CD flag outdated claims against official docs and autonomously regenerate fresh, calibrated trilingual oral questions (`~$0.12/question`) to catch up with GCP changes without manual rewrites**—and lets instructors rotate **fresh, private cohort oral banks off GitHub** (`Round 1/2/3`) for every production exam.

***

## 2. The 4-Agent Cyclic Google ADK Graph (`GcpOralQuestionWorkflowAgent`)

We implemented the oral generator in `agents/gcp_oral_question_workflow.py` and `agents/oral_question_quality.py` using the **100% official Google ADK `BaseAgent` + `sub_agents` pattern** established in Part 4:

![GcpOralQuestionWorkflowAgent — 4-Agent Cyclic ADK Graph Architecture](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/diagram_part7_4agent_oral_adk_gcp.jpg?v=1)
<figcaption>GcpOralQuestionWorkflowAgent(BaseAgent) orchestrating 4 cyclic stages (+ isolated FactualReviewAgent) with Google Developer Knowledge MCP, 21 LAZY ADK Skills, and fault-isolated back-edges.</figcaption>

![Meet the Oral ADK Agents Team — 6-Panel Graphic Novel Roster](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_05_meet_the_oral_adk_agents.jpg?v=1)
<figcaption>Meet the Oral ADK Agents Team: GcpOralScenarioMinerAgent, GcpDocsRubricAuthorAgent (Developer Knowledge MCP + 21 LAZY SkillToolset), GcpTrilingualLocalizerAgent (HK Cantonese zh-HK + zh-TW PITR guard), GcpOralFactualReviewAgent, GcpOralCalibrationCriticAgent, and AdkToolGuardMiddleware.</figcaption>

> 🎬 **Watch the Agent Comic Explainer — *[6-Agent Google ADK Oral Question Generator | MCP + 21 Skills + $3.84 for 35 GCP Services](https://youtu.be/279wiTcHBrU)***

{% youtube 279wiTcHBrU %}

### How the 4 Stages (+ Isolated Factual Reviewer) Work Together

| Stage | ADK `LlmAgent` (`sub_agents`) | Model & Tooling | Responsibility & Output Contract |
| :--- | :--- | :--- | :--- |
| **Node 1 (`interview_miner`)** | `GcpOralScenarioMinerAgent` | `gemini-3.8-flash` · `tools=[]` · `include_contents="none"` · `output_schema=OralScenarioCandidate` | Selects a practical 20–45s GCP architecture scenario for the target floor/domain (`G/F` Ingress through `9/F` Vertex AI), avoids existing `avoidIds` & `avoidQuestions`, and lists `suspectedOutdatedClaims` to verify against live docs. |
| **Node 2 (`gcp_docs_fact_checker`)** | `GcpDocsRubricAuthorAgent` | `gemini-4-carbon` · **Google Developer Knowledge MCP** + **21 LAZY ADK `SkillToolset` skills** + `@tool validate_oral_rubric_local` | Searches official `cloud.google.com` documentation via MCP, loads relevant GCP skill cards, authors 2–3 core concepts summing to `100` (`OralRubricDraft`), attaches verbatim `sourceClaims` (`docUrl` + `excerpt`), and runs `validate_oral_rubric_local` before finishing. |
| **Node 3 (`trilingual_localizer`)** | `GcpTrilingualLocalizerAgent` | `gemini-3.8-flash` · `tools=[]` · `include_contents="none"` · `output_schema=OralQuestion` | Preserves Node 2's verified English rubric & concept weights (`100` total) while localizing prompts, reference answers, and concept synonym keywords into **English (`en-US`)**, **spoken HK Cantonese (`zh-HK` with English GCP code-switching)**, and **Mandarin (`zh-TW`)**. |
| **Node 4a (`factual_reviewer`)** | `GcpOralFactualReviewAgent` | `gemini-4-carbon` · `tools=[]` · `include_contents="none"` · `output_schema=OralFactualReviewPayload` | Zero-history blind auditor that receives **only** the localized `OralQuestion` and the server-bound `boundSources` excerpts (`bind_source_evidence`), verifying that every technical claim and `zh-HK`/`zh-TW` translation matches the official GCP docs (`approved: bool`, `stage: "rubric" \| "localization" \| "topic"`). |
| **Node 4b (`calibration_critic`)** | `GcpOralCalibrationCriticAgent` | `gemini-4-carbon` · `tools=[]` · `include_contents="none"` · `output_schema=OralCalibrationSamples` | Synthesizes 3 realistic spoken test transcripts—`goodEn`, `goodZhHk` (spoken Cantonese + English GCP terms), and `wrongMisconception`—which `verify_and_calibrate_question()` grades through the deterministic Two-Phase `NFKC` Verifier. |

> [!IMPORTANT]
> **Vertex AI Function-Calling vs. `output_schema` Rule:** On Vertex AI Gemini, combining function-calling tools (`McpToolset` + `SkillToolset` + `validate_oral_rubric_local`) with `output_schema` on the same `LlmAgent` constructor can trigger conflict errors or empty responses during multi-turn tool loops. Therefore, **Node 2 (`GcpDocsRubricAuthorAgent`)** uses `@tool validate_oral_rubric_local` during its tool loop and parses its final JSON via `parse_json_from_text()` + `OralRubricDraft.model_validate()`, whereas single-shot agents (**Nodes 1, 3, 4a, 4b**) set `tools=[]`, `include_contents="none"`, and strict Pydantic `output_schema=...`.

```python
# agents/gcp_oral_question_workflow.py — Official Google ADK BaseAgent with 5 declared sub_agents
class GcpOralQuestionWorkflowAgent(BaseAgent):
    """Official Google ADK 4-Stage Cyclic Workflow Agent for GCP Oral Question Generation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    enable_google_docs_mcp: bool = Field(default=True)

    def __init__(
        self,
        name: str = "gcp_oral_question_workflow",
        enable_google_docs_mcp: bool = True,
        mcp_tools: Optional[List[Any]] = None,
    ) -> None:
        rubric_tools = list(mcp_tools) if mcp_tools is not None else create_oral_rubric_toolsets(
            enable_google_docs=enable_google_docs_mcp,
        )
        sub_agents = [
            create_oral_scenario_miner_agent(),
            create_oral_rubric_author_agent(mcp_tools=rubric_tools),
            create_oral_trilingual_localizer_agent(),
            create_oral_factual_review_agent(),
            create_oral_calibration_critic_agent(),
        ]
        super().__init__(
            name=name,
            description=(
                "4-stage cyclic Google ADK workflow (Scenario Miner -> GCP Docs & Skills Rubric Author "
                "-> Trilingual EN/zh-HK/zh-TW Localizer -> Isolated Factual Review + 3-Way NFKC Calibration Critic)."
            ),
            sub_agents=sub_agents,
            enable_google_docs_mcp=enable_google_docs_mcp,
        )
```

***

## 3. Grounding Rubrics with Google Developer Knowledge MCP + 21 `LAZY` ADK Skills

In Node 2 (`create_oral_rubric_toolsets` in `agents/gcp_oral_question_workflow.py`), `GcpDocsRubricAuthorAgent` is equipped with three complementary tool layers guarded by `AdkToolGuardMiddleware`:

1. **Google Developer Knowledge MCP (`https://developerknowledge.googleapis.com/mcp`):**
   - Connected via ADK's `McpToolset` + `StreamableHTTPConnectionParams` with `X-Goog-Api-Key`.
   - Provides `search_documents`, `get_documents`, and `batch_get_documents` across official `cloud.google.com` documentation.
   - Because full documentation pages can exceed `20,000+` characters, `AdkToolGuardMiddleware.after_tool_callback` (`_DOC_OFFLOAD_TOOLS` in `agents/logging_middleware.py`) automatically writes oversized MCP responses (`> 10,000` chars) to `logs/doc_cache/` and returns a compact preview + file path, keeping the agent's context window lean while simultaneously capturing the raw MCP text into `fetched_docs_text` for deterministic quote verification in Node 4!
2. **Native ADK `SkillToolset` (`21` Curated Skills in `SkillDiscoveryMode.LAZY`):**
   - Powered by `agents/adk_skill_loader.py` (`build_generator_skill_toolset`), exposing `list_skills`, `load_skill`, and `load_skill_resource` (with `run_skill_script` stripped both in `tool_filter` and in `before_tool_callback`).
   - Allows Node 2 to load concise Google Cloud architecture patterns (`google-cloud-run`, `google-iam`, `google-cloud-sql`, `google-vpc`, `google-gke`, `google-vertex-ai`, etc.) on demand without bloating the initial system prompt.
3. **Zero-Cost Local Pre-Flight Tool (`@tool validate_oral_rubric_local`):**
   - Before Node 2 finishes its turn, it calls `validate_oral_rubric_local(rubric_json)`, which checks that `2 <= len(concepts) <= 8`, `sum(c.weight) == 100`, `len(prompt_en) <= 360`, `_sentence_count(prompt_en) <= 3`, zero numbered checklists `(1)/(2)` appear, and at least one `cloud.google.com` `sourceClaim` is attached. If any check fails, Node 2 fixes its draft immediately inside the same turn at minimal token cost.

***

## 4. Inside the 5 Deterministic Quality & Calibration Gates (`agents/oral_question_quality.py`)

![Oral Question Calibration & Fault-Isolated Back-Edges — 4-Panel Comic](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_06_oral_calibration_and_backedges.jpg?v=1)
<figcaption>How the 4-stage oral generator grounds rubrics in official cloud.google.com docs, enforces spoken HK Cantonese (zh-HK) & PITR glossary guards, runs 3-way NFKC calibration (goodEn >= 80, goodZhHk >= 80, wrong < 60), and routes defects via fault-isolated back-edges to complete 35 GCP services for $3.84.</figcaption>

Once Node 3 produces a localized `OralQuestion` (`en`, `zh-HK`, `zh-TW`), Node 4 runs `verify_and_calibrate_question()` across **five deterministic gates**:

| Gate | Function in `agents/oral_question_quality.py` | What It Enforces & Why It Matters |
| :--- | :--- | :--- |
| **Gate 1: Schema & Spoken Conciseness** | `validate_question_conciseness()` + `OralQuestion` Pydantic validator | `2–8` concepts summing strictly to `100`; `en <= 360` chars, `zh-HK / zh-TW <= 220` chars; `<= 3` sentences; rejects multi-part numbered checklists (`1.`, `(1)`, `firstly/secondly`). |
| **Gate 2: Hybrid Semantic Deduplication** | `find_duplicate_or_overlapping_question()` | Combines stopword-filtered Jaccard token overlap (`>= 0.32` prompt overlap or `>= 0.45` concept-keyword signature overlap within the same domain) **plus** optional Vertex AI `gemini-embedding-001` cosine similarity (`>= 0.88`) so the bank never accumulates near-duplicate Cloud Run or IAM questions. |
| **Gate 3: Spoken HK Cantonese (`zh-HK`) & Glossary Guard** | `validate_cantonese_and_glossary()` | Requires authentic spoken Hong Kong Cantonese markers (`你嘅`, `點樣`, `入面`, `唔會`, `邊個`, `點解`, `如果`, `喺`, `嘅`) in `zh-HK`, forbids `CANTONESE_ONLY_CHARS` (`嘅啲咗嘢唔喺係畀噃吖噉`) from leaking into `zh-TW` Mandarin, and blocks mistranslating PITR as `點對點` instead of **`時間點還原`**. |
| **Gate 4: Source-Backed Evidence Binding & Isolated Review** | `bind_source_evidence()` + `validate_factual_review()` | Verifies that every `sourceClaim.excerpt` actually appears inside the `cloud.google.com` text fetched during Node 2 (`doc_verified = True`), then passes only those bound excerpts to `GcpOralFactualReviewAgent` (`include_contents="none"`). |
| **Gate 5: 3-Way Live `NFKC` Calibration** | `grade_answer()` inside `verify_and_calibrate_question()` | Runs the exact Two-Phase `NFKC` Verbatim Substring + Keyword + Forbidden-Claim Grader against `goodEn`, `goodZhHk`, and `wrongMisconception`—requiring **`goodEn >= 80`**, **`goodZhHk >= 80`**, and **`wrongMisconception < 60`**. |

### Targeted Fault-Isolated Loop-Back Routing (`classify_failure_stage`)

In a naive pipeline, if `zh-TW` accidentally contains a Cantonese character `嘅` or `goodZhHk` scores `55 / 100` because a Cantonese synonym was missing from `c2.keywords.zh_HK`, the entire loop restarts from Node 1—throwing away a great scenario and re-running expensive MCP documentation searches in Node 2.

Instead, `classify_failure_stage(issues)` inspects the exact failure signatures and routes execution back to **only the broken stage**:

```python
# agents/oral_question_quality.py — Fault-isolated back-edge classifier
def classify_failure_stage(issues: Sequence[str]) -> FailureStage:
    """Route failures to the earliest responsible stage:
    - 'topic'        -> Node 1 (Scenario Miner): duplicate ID/title, Jaccard >= 0.32, or embedding cosine >= 0.88
    - 'rubric'       -> Node 2 (Docs Rubric Author): concept weights != 100, unverified sourceClaims, goodEn < 80, or wrongMisconception >= 60
    - 'localization' -> Node 3 (Trilingual Localizer): Cantonese particle missing, CANTONESE_ONLY_CHARS in zh-TW, PITR glossary error, or goodZhHk < 80 when goodEn >= 80
    """
    joined = " | ".join(issues)
    if any(tok in joined for tok in ("Duplicate question", "Prompt overlaps too closely", "Embedding cosine similarity")):
        return "topic"
    if any(tok in joined for tok in ("goodEn calibration failed", "wrongMisconception calibration failed", "sourceClaims", "FactualReview")):
        return "rubric"
    if any(tok in joined for tok in ("zh-HK", "zh-TW", "Cantonese", "PITR", "goodZhHk calibration failed")):
        return "localization"
    return "rubric"
```

Inside `GcpOralQuestionWorkflowAgent._run_async_impl`, `resume_stage` controls which nodes execute on the next attempt:

- If `resume_stage == "localization"`, **Nodes 1 and 2 are skipped completely** (`candidate` and `rubric_draft` are reused from memory), and **Node 3 (`GcpTrilingualLocalizerAgent`)** runs immediately with the exact localization error feedback!
- If `resume_stage == "rubric"`, **Node 1 is skipped** (`candidate` is preserved), and **Node 2 (`GcpDocsRubricAuthorAgent`)** refines the rubric concepts, weights, or doc citations.
- Only when `resume_stage == "topic"` (semantic overlap with an existing question) does **Node 1 (`GcpOralScenarioMinerAgent`)** run to pick a fresh scenario.

***

## 5. Real Generated Trilingual Artifact (`adk-oral-run-concurrency-cpu`)

Approved questions are exported directly to **`src/platform_api/oral_bank_data.json`** (in `hkiit-cloud-guardians`), where `load_adk_generated_oral_bank()` in `src/platform_api/oral_bank.py` merges them into the server-only oral defense bank (never shipped in client-side JS!). Here is one of the live calibrated questions (`adk-oral-run-concurrency-cpu`) from `oral_bank_data.json`:

```json
{
  "id": "adk-oral-run-concurrency-cpu",
  "sceneId": "route1",
  "domain": "Serverless & Event-Driven",
  "difficulty": "intermediate",
  "PassThreshold": 60,
  "prompt": {
    "en": "Your Cloud Run service processes webhook events and spawns a background thread after returning HTTP 202, but the background job stalls mid-execution. Why does this happen under default CPU allocation, and how do --no-cpu-throttling and concurrency settings affect cost and scaling?",
    "zh-HK": "你嘅 Cloud Run service 收到 webhook 之後即刻 return HTTP 202 再用 background thread 繼續做嘢，但係啲 background task 成日卡住行唔完。點解 default CPU allocation 會咁樣，同埋開咗 --no-cpu-throttling 之後對 concurrency 同埋計費有咩影響呢？",
    "zh-TW": "您的 Cloud Run 服務在接收 webhook 後立即回傳 HTTP 202 並啟動背景執行緒處理任務，但背景作業經常中途停滯。為什麼在預設 CPU 配置下會發生這種情況？啟用 --no-cpu-throttling 與調整並行設定對成本與擴展有何影響？"
  },
  "forbiddenVoiceClaim": ["cpu is always allocated by default"],
  "concepts": [
    {
      "id": "c1",
      "weight": 40,
      "title": {
        "en": "Request-scoped CPU throttling after HTTP response",
        "zh-HK": "Return HTTP response 之後 CPU 會被 throttle",
        "zh-TW": "回傳 HTTP 回應後預設會限制 CPU"
      },
      "keywords": {
        "en": ["cpu only allocated during request", "throttled after response", "request-based", "background thread stalls"],
        "zh-HK": ["request 期間先有 cpu", "return 之後 throttle", "background thread 卡住", "request-scoped"],
        "zh-TW": ["請求期間分配 cpu", "回應後限制 cpu", "背景執行緒停滯", "以請求為基礎"]
      }
    },
    {
      "id": "c2",
      "weight": 35,
      "title": {
        "en": "Instance-based billing (--no-cpu-throttling) or Cloud Tasks / Pub/Sub",
        "zh-HK": "開 --no-cpu-throttling (instance-based billing) 或者改用 Cloud Tasks / Pub/Sub",
        "zh-TW": "啟用 --no-cpu-throttling（執行個體計費）或改用 Cloud Tasks / Pub/Sub"
      }
    },
    {
      "id": "c3",
      "weight": 25,
      "title": {
        "en": "Concurrency & CPU contention trade-off",
        "zh-HK": "Concurrency 設定同埋 background CPU 爭用／成本考量",
        "zh-TW": "並行數（Concurrency）設定與 CPU 爭用及成本權衡"
      }
    }
  ]
}
```

When calibrated through Gate 5 (`verify_and_calibrate_question`):
- **`goodEn` transcript:** Scores **`100 / 100`** (`c1 + c2 + c3` all matched with verbatim `NFKC` substrings).
- **`goodZhHk` spoken Cantonese transcript:** Scores **`100 / 100`** (`c1 + c2 + c3` all matched with natural Cantonese + English code-switching).
- **`wrongMisconception` transcript** (*"cpu is always allocated by default so background threads never stall"*): Triggers `forbiddenVoiceClaim` and scores **`0 / 100`** (`passed = False`).

### OpenTelemetry Graph Spans, Mermaid Topology & CLI Usage

Just like our 6-agent lab generator, `agents/gcp_oral_question_workflow.py` emits OpenTelemetry GenAI graph spans (`invoke_graph gcp-oral-question-pipeline` + per-node child spans via `agents/otel_tracing.py`), tracks exact token and USD cost per stage via `UsageTracker` (`services/C7E2-9256-1C43`), exports a deterministic Mermaid state-machine diagram via `extract_oral_graph_topology()`, and runs from the CLI or ADK Runner:

```bash
# Generate & calibrate all 35 GCP services into HKIIT Cloud Guardians
python -m agents.gcp_oral_question_workflow \
  --services all \
  --skip-existing \
  --concurrency 4 \
  --output "../gcp-pocket-rpg/src/platform_api/oral_bank_data.json"

# Print the 4-Agent Cyclic ADK Mermaid graph topology
python -m agents.gcp_oral_question_workflow --print-mermaid

# Run the 96-test unit suite (including all 5 oral quality gates, NFKC calibration & ADK workflow routing)
pytest -q
```

***

## 6. FinOps Benchmarks: Oral Question Generation (`$0.12 / question`) vs. Hands-On Task Generation (`$0.26–$0.77 / task`)

Because `UsageTracker` in `workflow/telemetry.py` queries the live **Google Cloud Billing Catalog API (`services/C7E2-9256-1C43`)** and records exact uncached input, cached context reads, and output/thought tokens across every ADK `after_model_callback`, we can compare the exact economics of our **4-Agent Oral Question Bank Generator** (`Part 7`) against our **6-Agent Hands-On Terraform Lab Generator** (`Parts 3–5`):

### A. Live 35-Service Oral Question Bank Run (`oral_bank_data.json`)

| Metric | Live 35-Service Oral Generation Result | Engineering Notes |
| :--- | :--- | :--- |
| **GCP Services Covered** | **`35 / 35` (`100%` of game catalog)** | `apigee`, `armor`, `artifactregistry`, `bigquery`, `cdn`, `cloudbuild`, `cloudshell`, `composer`, `compute`, `dataflow`, `dataproc`, `dns`, `eventarc`, `firestore`, `functions`, `gemma`, `gke`, `iam`, `kms`, `loadbalancing`, `logging`, `monitoring`, `nat`, `pubsub`, `run`, `scheduler`, `secretmanager`, `spanner`, `sql`, `storage`, `terraform`, `trace`, `vertexai`, `vpc`, `workflows` |
| **First-Cycle Calibration Pass Rate** | **`32 / 32` (`100%` in Cycle 1)** | Every newly generated question scored **`goodEn = 100`**, **`goodZhHk = 100`**, and **`wrongMisconception = 0`** on Cycle 1 once `OralPrompts` explicitly typed `en-US`, `zh-HK`, and `zh-TW` in Vertex AI `response_schema` |
| **Total Tokens Across 32 New Questions** | **`1,484,439` tokens** (`~46,388` tokens / question) | `35,103` (`apigee` smoke test) + `1,412,024` (`30`-service batch) + `37,312` (`workflows` completion) |
| **Average Wall-Clock Time** | **`~93.0s` / question** (`~23s` effective at `--concurrency 4`) | All 32 new service questions completed in **~14 minutes** |
| **Total Generation Spend** | **`$3.84 USD` total** (`~$4.20 USD` for all 35) | `$0.0987` (`apigee`) + `$3.6322` (`30`-service batch) + `$0.1117` (`workflows`) |
| **Average Cost per Calibrated Oral Question** | **`~$0.120 USD / question`** | Model split: `gemini-3.8-flash` (`$0.15/$0.60` per 1M) for Miner & Localizer; `gemini-4-hydrogen` (`$1.25/$10.00` per 1M) for Docs Rubric Author & Calibration Critic, capped at `max_pre_write_research_calls = 4` |

### B. Side-by-Side Cost Comparison: Oral Question Generator vs. Hands-On Task Generator vs. Classroom Runtime

| Pipeline / Phase | Agents & Verification Loop | Single-Item Token Footprint | One-Time Zero-Shot Cost | All-In Scale-Up Cost (with Retries) | Full Bank / 100-Student Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **1. Oral Question Bank Generator (`Part 7`)** | **4 ADK Agents** (`Miner` → `DocsRubricAuthor` + MCP + 21 Skills → `TrilingualLocalizer` → `CalibrationCritic` + 5 Gates) | `~35K–46K` tokens | **`~$0.099–$0.120` / question** | **`~$0.120` / question** (`100%` 1-cycle pass) | **`~$4.20 USD` one-time** (`35` GCP services + `24` campus kiosks) |
| **2. Hands-On Terraform Lab Generator (`Parts 3–5`)** | **6 ADK Agents** (`CurriculumPlanner` → `Idea` → `NoveltyJudge` → `Generator` → `FairnessReviewer` → `Fixer` + 3-mode live `pytest`) | `~81K` uncached + `~236K` cached tokens | **`$0.2588` / task** (`164_uptime_check_create`) | **`~$0.37–$0.77` / task** (`93.7%` pass across `104/111` tasks) | **`~$80.00 USD` one-time** (`104` new tasks; `226` total verified labs) |
| **3. Live Classroom Runtime (`Parts 2 & 6`)** | **100% Server-Side 3-Tier Oral Grader**: Stage 1 `$0` Trilingual `NFKC` Rubric → Stage 2a **Vertex AI Decisions API `gemini-decision-2`** (`0` output tokens, `global`) → Stage 2b **`gemini-3.1-flash-lite`** Preview failover (`min=0`) + **Cloud Run `pytest` Grader** | `~433–454` input + **`0` output** tokens on `gemini-decision-2` (`530 in / 48 out` on failover) | **`$0.00`** Stage 1 fast-pass (**`~$0.000044`** on `gemini-decision-2`, **~4.6× cheaper** than `gemini-3.1-flash-lite`) | **`~$0.007–$0.010` / hands-on lab run** (`grader-worker`) | **`~$15.15 / month`** for **100 active students** (`~$0.15 / student / mo`, `$0.00` idle compute) |

> **Runtime Grading Architecture, 4-Layer Anti-Cheat & Live E2E Verification (See [Part 6](https://github.com/wongcyrus/hkiit-cloud-guardians/blob/main/docs/BLOG_PART6_GEMMA4_WEBAI_AND_VOICE_ORAL_DEFENSE.md)):** While Part 7 generates and calibrates the trilingual oral question bank offline (`96` ADK generator unit tests), official classroom marking runs **100% server-side** (zero rubric leakage in client JS, Pydantic `extra="forbid"`). Using **Vertex AI Decisions API (`gemini-decision-2`)** instead of generative LLMs, embeddings, or rankers gives **`0` output tokens** (`$0.10/1M` input = **`~$0.000044 / call`**, ~4.6× cheaper than `gemini-3.1-flash-lite`'s `~$0.000205`), calibrated `[0, 1]` confidence, and **`8/8` live oral E2E pass** (`tests/e2e_oral_decision2.py`) across English, Cantonese (`zh-HK`), Mandarin (`zh-TW`), partial answers (`55/100`), contradictions (`contradicted` at `0.9871`), negated contradictions (*"Never grant `roles/owner`..."* → `100/100` at `0.9830`), adversarial prompt-injection (`0/100` at `0.9812`), and automatic Preview failover to `gemini-3.1-flash-lite` — paired with **`17/17` live 4-layer anti-cheat E2E pass** (`tests/e2e_anticheat.py`: live `audio/wav` `gemini-decision-2` grading + `voice_hashes` `409 Conflict`, server-only 101 concept catalog override, signed single-use Arcade `run_token` + minimum play duration, and `$0.05/day` `429` spend circuit breaker), **`277` platform unit tests** (`172` Python + `105` Node), live Cloud Billing Catalog API pricing (`24h` cache), and the per-student Gemini Spend Report in `/admin.html`.

***

**Source code:**
- **Autonomous Google ADK Lab & Oral Question Generator:** [github.com/wongcyrus/gcp-game-rule-builder](https://github.com/wongcyrus/gcp-game-rule-builder)
- **HKIIT Cloud Guardians RPG & Hybrid Oral Defense Grader:** [github.com/wongcyrus/hkiit-cloud-guardians](https://github.com/wongcyrus/hkiit-cloud-guardians)

#gde #GoogleDeveloperExperts
