---
title: "Part 3: Why We Built a 6-Agent, 4-Loop GCP Learning Exercise Generator (Architecture, Sessions & 5-Phase Lifecycle)"
published: false
description: "Why autonomous cloud lab generation needs 4-loop progressive gating, a 4-repo security boundary, fresh ADK sessions, Cross-Project IAM + ADC, and a 5-phase stateful grader lifecycle."
tags: gcp, googleadk, terraform, gde
series: "HKIIT Cloud Guardians & Autonomous Google ADK Lab Generator"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_gde.jpg?v=2
---

{% youtube UTMD8m_FJo4 %}

> 🎬 **[Watch the 6-Agent Motion-Comic Story (`https://youtu.be/UTMD8m_FJo4`)](https://youtu.be/UTMD8m_FJo4)** · **[Official Master Promotion Video (`https://youtu.be/Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)**

> 📺 **Full Video Playlist:** [HKIIT Cloud Guardians — Official Demos & Google ADK Guides (All 14 Videos)](https://www.youtube.com/playlist?list=PLNSMDTV0RoT4)

> **Series Overview**:
> - **Part 1**: *Learn Google Cloud by Playing a Cloud Guardians RPG* — the gamified learning experience, 36-floor real-scale HKDI & IVE (Lee Wai Lee) Campus / HKIIT, Living GCP Architecture World, Buddy Trails, **4 real Firestore DB score paths** (live GCP CloudMon labs with zero `???` masking, 101 speak-once GCP concepts, Voice-Only Oral Defense, and 16 graded GCP mini-games) + 3 hidden campus Easter eggs & 8 lore scrolls, 5 on-device Gemma 4 E2B WebGPU UX capabilities (Battle AI Tutor `0%` XP penalty, Multi-Turn Trainer Stylist with `apply_trainer_look`, 100% GCP Name Picker, 203 Floor-Aware NPCs, Live Battle Narrator), `Solo mode` ↔ `Join campus` with contextual nearby `Private chat`, Trilingual UI switcher (`EN` | `繁體` | `简体`), and classroom Exam Mode.
> - **Part 2**: *Inside HKIIT Cloud Guardians* — durable Cloud Workflows grading, hardened Firebase Hosting/Identity Platform, `Open`/`Close` campus toggle + `Solo mode` ↔ `Join campus`, 4-path gradebook with Oral Round/Epoch rotation, live `💸 Gemini Spend`, up to **7-sheet `.xlsx`** gradebooks, 4-layer anti-cheat hardening, data-driven 36-floor collision & blueprint verification, and zero-key Cross-Project IAM.
> - **Part 3 (this post)**: *Why We Built a 6-Agent, 4-Loop GCP Learning Exercise Generator* — how tasks are autonomously created with Google ADK, fresh session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 4**: *Inside Google ADK — 6-Agent BaseAgent Streaming, Native SkillToolset, FinOps & Lean MCP* — `BaseAgent` 6-agent graph streaming, native `SkillToolset` (`21` skills), `after_model_callback` FinOps, and Lean MCP (zero Terraform Docker).
> - **Part 5**: *One Complete `$0.26` Cycle & `$80` Scale-Up — 6-Agent Prompts, 16 Artifacts & 226 Verified Labs* — real prompts, all 16 output artifacts, and live `$80` (`93.7%` pass rate) scale-up benchmarks.
> - **Part 6**: *5 On-Device Gemma 4 E2B WebGPU UX Capabilities & 100% Server-Side Voice-Only Oral Defense (`gemini-decision-2`)* — Classic Web Worker OPFS architecture, multi-turn `preface.tools` (`apply_trainer_look`), `1,080` GCP-themed trainer names, and 100% server-side Voice-Only Trilingual Oral & Concept Grading via Vertex AI Decisions API (`gemini-decision-2`, `0` output tokens, `~$0.000044/call`) + `gemini-3.1-flash-lite` failover, SHA-256 voice hash anti-sharing, and live Teacher Oral Marks & Gemini Spend reports.
> - **Part 7**: *Gen-Question on Google ADK — 4-Agent Cyclic Oral Question Bank Generator with MCP & SkillToolset* — how `GcpOralQuestionWorkflowAgent` mines, grounds in official `cloud.google.com` docs via Developer Knowledge MCP + 21 ADK skills, localizes into spoken HK Cantonese (`zh-HK`), and calibrates 100-point oral rubrics.

## TL;DR

- **CI/CD Drift Detection & Automatic Catch-Up:** Because GCP APIs, Terraform providers, IAM defaults, and Vertex AI models (like `gemini-2.5-flash` retirement) evolve constantly, static lab banks silently rot—this multi-agent generator lets CI/CD automatically verify existing tasks against live GCP + official Developer Knowledge MCP docs, catch broken labs, regenerate fresh replacements without manual rewrites, and mint private cohort exam banks off GitHub.
- **4-Loop Engineering beats single-shot LLM authoring:** Idea/Novelty → Authoring + `$0` local checks → isolated Fairness Judge → 3-mode live `pytest` calibration + Fixer memory (`52.6% → 80.0%` zero-shot pass rate).
- **4-repo security boundary:** Generator, public sample tasks, private assignment packs, and grader runtime stay strictly isolated so students can never inspect `answer.tf`.
- **Fresh ADK sessions + zero-key grading:** Each agent role starts a clean `InMemorySessionService` run while runtime `session.json` randomizes every student resource name.

![TL;DR Infographic showing 4-loop progressive gating, 4 isolated repos, ADC zero-key auth, fresh ADK sessions, and 5-phase grader lifecycle](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/tldr_part3_4loop_generator.jpg)
<figcaption>Part 3 at a glance — 4-loop pipeline, novelty gates, and live calibration gains.</figcaption>

In Parts 1–2, we explored HKIIT Cloud Guardians and its durable serverless grader — here is how `gcp-game-rule-builder` autonomously creates and live-verifies those GCP tasks at scale.

***

## Meet the 6 Google ADK Agents & Watch How They Work as a Team (Comic Story)

Before diving into the code and control loops, let's meet the **6 specialized Google ADK `LlmAgent`s** inside `GcpRuleBuilderWorkflowAgent`—and follow them through a real `$0.26` mission (`164_uptime_check_create`) from initial 5-slot curriculum planning to 3-mode live `pytest` verification:

![Comic Page 1 — Meet the 6 Google ADK Agents inside the HKIIT Cloud Guardians Lab Factory](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_01_meet_the_6_adk_agents.jpg)
<figcaption>Cast of Characters — Meet our 6 Google ADK agents: The Architect (CurriculumPlanner), The Spark (IdeaAgent), The Gatekeeper (NoveltyJudge), The Forge Master (GeneratorAgent), The Blind Auditor (FairnessReviewer), and The First-Responder (FixerAgent) + Middleware Referee.</figcaption>

![Comic Page 2 — Episode 1 (Loop 1): The 5-Slot Briefing & The 0.89 Gray-Zone Trial](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_02_loop1_discovery_teamwork.jpg)
<figcaption>Episode 1 (Loop 1 Teamwork) — The Architect plans 5 non-overlapping slots ($0.006/task), The Gatekeeper blocks an un-destroyable Direct VPC Egress trap upfront, and approves Task #164 in the 0.85–0.96 cosine gray zone ($0.010).</figcaption>

![Comic Page 3 — Episode 2 (Loop 2): The 16-Artifact Forge & The Blind Fairness Audit](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_03_loop2_forge_and_fairness.jpg)
<figcaption>Episode 2 (Loop 2 Teamwork) — The Forge Master loads LAZY ADK SkillToolset cards + Developer Knowledge MCP under AdkToolGuardMiddleware's 18-call cap, validates HCL locally ($0), and passes The Blind Auditor's zero-history review on Cycle 1.</figcaption>

![Comic Page 4 — Episode 3 (Loops 3 & 4): The 3-Mode Live GCP Arena & The $80 Scale-Up Victory](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/comic_04_loop3_4_live_pytest_and_fixer.jpg)
<figcaption>Episode 3 (Loops 3 & 4 Teamwork) — Live 3-mode GCP pytest proves soundness (full PASS) and sensitivity (skip/wrong FAIL), The First-Responder self-heals failed runs, and the team scales the bank to 226 verified labs (93.7% pass rate in the $80 run).</figcaption>

***

## The Problem: Why Manual GCP Lab Authoring Doesn't Scale

In the past, creating hands-on Google Cloud learning exercises was a completely **manual** process:
- **GCP evolves faster than static lab repos**: New services, updated Terraform `hashicorp/google` resource schemas, changing API enablement dependencies, and Google Cloud Console changes quickly make hand-written labs stale.
- **Every single exercise requires 16 coordinated artifacts**: A creator has to write a spoiler-free challenge brief, a Console walkthrough, `setup.tf`, a calibration `answer.tf`, a broken `wrong_answer.tf` fixture, live `google-cloud-*` SDK assertions, and idempotent cleanup—then manually deploy, test, and tear down against a real GCP project.

By combining **Google ADK** multi-agent orchestration (`gemini-4-carbon` for authoring/review and `gemini-3.8-flash` for ideation), **Native ADK `SkillToolset`** (`21` curated Google Cloud & HashiCorp skills), and **Lean MCP** (**Google Developer Knowledge MCP** + **Filesystem MCP**, zero Docker/Terraform MCP overhead), **`gcp-game-rule-builder`** applies **Loop Engineering** to automate that entire lifecycle while grounding every exercise against the latest official GCP docs and live cloud verification.

> **Why this design? (CI/CD Drift Detection, Automatic Catch-Up & Fresh Private Cohort Banks):** Hand-written cloud labs silently rot because Google Cloud APIs, `hashicorp/google` Terraform providers, IAM defaults, and Vertex AI models (such as `gemini-2.5-flash` retirement) evolve continuously. Manually auditing and rewriting 200+ labs every semester doesn't scale, yet skipping verification leaves students hitting broken labs during graded exams. Building an autonomous multi-agent generator lets **CI/CD automatically verify existing tasks against live GCP and official Developer Knowledge MCP docs, detect drifted or broken labs, and autonomously regenerate fresh GCP tasks to catch up with new cloud features without manual rewrites**—while also letting instructors generate **fresh, private cohort banks off GitHub** for production exams.

***

## What Is Loop Engineering & How Does It Help?

**Loop Engineering** shifts the developer's role from *Prompt Author* (manually steering an LLM turn-by-turn) to *System Principal* (defining goals, verification rubrics, and hard stopping boundaries while autonomous control loops drive execution and self-calibration).

Instead of trusting a single LLM pass, **4-Loop Engineering** stacks progressive governance and calibration around the model:

1. **Loop 1 — Curriculum Planning, Compact Ideation & Hybrid Novelty Judge (`GcpCurriculumPlannerAgent` → `GcpTaskIdeaAgent` → `GcpTaskNoveltyJudgeAgent` + `task_dedup.py`)**: A batch planner maps curriculum gaps across 18 fast GCP domains (`5` slots per call, ≥2 cross-service integrations), a compact service-scoped Idea Agent turns 1 slot into a structured `GcpTaskConcept`, and a 2-stage novelty gate pairs exact/Jaccard/`gemini-embedding-001` retrieval with an ADK `NoveltyJudgeAgent` for gray-zone (`0.85–0.96`) decisions and cleanup feasibility checks.
2. **Loop 2 — Inner Authoring & `$0` Local Check Loop (`GcpTaskGeneratorAgent`)**: Researches live GCP docs via Lean MCP (`Google Developer Knowledge MCP` + `Filesystem MCP`) and **Native ADK `SkillToolset`** (`21` skills in `SkillDiscoveryMode.LAZY` with read-only `tool_filter=["list_skills", "load_skill", "load_skill_resource"]`, excluding `run_skill_script`) under strict `AdkToolGuardMiddleware` budgets (`max_pre_write_research_calls=18`, `max_tool_calls=75`), and runs `$0` local validation (`validate_tf_local`, `validate_task_local`) before exiting.
3. **Loop 3 — Independent Rubric / Judge Loop (`gcp_task_validator.py` + `GcpTaskFairnessReviewerAgent`)**: Enforces structural separation of powers—a read-only, isolated reviewer (`tools=[]`, `include_contents="none"`, `output_schema=TaskFairnessReview`) audits `challenge.md`, `instruction.md`, Terraform, and `test_05_check.py` before spending any cloud time.
4. **Loop 4 — Live Self-Calibration & Learning Loop (3-Mode `pytest` + `GcpTaskFixerAgent` + `TaskLessonsMemory`)**: Calibrates the grader against **known-good (`full_answer`)** and **known-bad (`skip_answer`, `wrong_answer`)** fixtures on a live GCP sandbox, feeds exact failures + `setup` Terraform outputs into `GcpTaskFixerAgent`, and distills recurring pitfalls into `task_lessons.json`—lifting our zero-shot pass rate from **52.6% to 80.0%**.

### How the Loops Improve `answer.tf` & Grader Quality
- **Intra-Task Self-Correction (Loops 2 → 3 → 4)**:
  1. `validate_tf_local` catches invalid `hashicorp/google` arguments and single-project policy violations *before* Generator exits, forcing an immediate fix while MCP docs are still in context.
  2. `GcpTaskFairnessReviewerAgent` catches alignment gaps between `challenge.md`, `instruction.md`, `answer.tf`, and `test_05_check.py` (for example, `answer.tf` setting an undocumented attribute or `instruction.md` leaking CLI/Terraform spoilers).
  3. 3-mode live `pytest` tests `answer.tf` against **real GCP** (`full_answer` must pass, `skip_answer` must fail, `wrong_answer` must fail). Any failure feeds exact `pytest` logs, `setup` Terraform outputs, and `classify_failure_stage()` diagnostics into `GcpTaskFixerAgent`.
- **Cross-Task Learning (`TaskLessonsMemory`)**: Recurring GCP pitfalls discovered during Fixer loops (e.g., `disable_on_destroy = false` on APIs, `deletion_policy = "DELETE"` on named Firestore DBs, `retry_on_gcp_propagation` for eventual consistency) are persisted in `task_lessons.json` and injected into future Generator runs—pushing zero-shot accuracy from **52.6% → 80.0%**.

### How Memory & 3-Agent Loop 1 Prevent Duplicate Questions at 160+ Tasks

Early on (at 20–50 tasks), a single `GcpTaskIdeaAgent` + hard `cosine < 0.85` check worked well. Once our private bank passed **145–160 tasks**, two scaling bottlenecks hit at once: `gemini-embedding-001` clustered distinct same-service features into `0.85–0.90` (`205` distinct pairs `>= 0.85`), and dumping all 160 summaries into one prompt bloated every Idea call to `49 KB` (`~12,300` input tokens). Splitting Loop 1 into three specialized ADK agents solved both:

![3-Agent Loop 1 GCP-style architecture diagram showing GcpCurriculumPlannerAgent, compact GcpTaskIdeaAgent, task_dedup vector filter, and GcpTaskNoveltyJudgeAgent](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/diagram_part3_loop1_3agents_gcp.jpg)
<figcaption>3-Agent Loop 1 scale-up: 5-slot batch curriculum planning, ~75% smaller service-scoped idea prompts, and gray-zone (0.85–0.96) Terraform-level novelty judging.</figcaption>

1. **Persistent Cross-Repo Memory (`task_ideas_memory.json`)**: `TaskIdeasMemory` stores `generated_ideas`, permanent `failed_ideas`, and `all_used_task_ids()` across both `tests_root` and `extra_memory_roots` (preventing ID/concept collisions between public sample tasks and private assignment packs).
2. **Batch Curriculum Gap Planning (`GcpCurriculumPlannerAgent`)**: Runs once every 5 iterations (`~$0.032` total / `$0.006`/task amortized) to inspect service counts, Terraform resource saturation, and compact title-only history across **18 fast GCP domains** (including `compute`/Cloud Armor, private `dns`, and `cloudbuild`), outputting 5 non-overlapping slots with balanced `create`/`modify`/`debug` archetypes and **≥2 cross-service integrations**.
3. **Service-Scoped Compact Ideation (`GcpTaskIdeaAgent`)**: Receives 1 blueprint slot + full details **only** for existing tasks in that slot's service(s) + a title-only index for all other concepts and the exact `next_task_id` — cutting Idea cost `4×–12×` (`$0.073–$0.228 → $0.018`).
4. **2-Stage Hybrid Novelty & Feasibility Gate (`task_dedup.py` + `GcpTaskNoveltyJudgeAgent`)**:
    - Exact normalized title, `jaccard >= 0.65`, or `cosine >= 0.96` → instant reject (`$0`).
    - `cosine < 0.85` → instant accept (`$0`).
    - **Gray zone (`0.85 ≤ cosine < 0.96`)** → retrieves the **top-3 nearest existing tasks** (services, `tf_resource_types`, objective) and delegates to `GcpTaskNoveltyJudgeAgent` (`~$0.008–$0.012`/call), which verifies Terraform-level novelty, catches single-project cleanup traps (such as Cloud KMS or Cloud Run Direct VPC Egress subnet locks), and feeds a concrete `pivot_suggestion` back on rejection.
5. **Terraform HCL Fingerprinting (`extract_tf_fingerprint`)**: On pass, `TaskIdeasMemory.record_success()` extracts the actual `google_*` resource types from `answer.tf` / `setup.tf` so curriculum tracking reflects real provisioned GCP resources.

***

## 1. Why This Design? (5 Core Architectural Decisions)

Building **`gcp-game-rule-builder`** to autonomously invent, author, review, and live-verify hands-on **GCP learning exercises** required solving five specific failure modes:

1. **Why 4-Loop Engineering instead of single-shot generation?**
   Single-shot LLM generation fails silently: models hallucinate Terraform fields, write `challenge.md` briefs that contradict `test_05_check.py`, or write graders that pass even when the student did nothing. Splitting the workflow into 4 progressive loops catches errors at the cheapest possible gate:
   - **Loop 1**: Semantic novelty & policy pre-check (`$0.036`)
   - **Loop 2**: Authoring + `$0` local AST/HCL2 validation
   - **Loop 3**: `$0` static gate + isolated Fairness Review (`$0.017`)
   - **Loop 4**: 3-mode live verification where `full_answer` must **PASS**, `skip_answer` must **FAIL**, and `wrong_answer` must **FAIL**
2. **Why a 4-Repository Security Boundary?**
   `gcp-game-rule-builder` (generator), `gcp-game-rule-sample` (public runtime + sample tasks), `gcp-game-rule-private` (live private assignment packs + `answer.tf`), and the **GCP Stateful Grader Runtime** are strictly separated so students can never read `answer.tf` solutions from the builder repo.
3. **Why Cross-Project IAM + ADC (Zero SA JSON Keys) & `/tmp` State?**
   In production, the grader runs inside **Cloud Run (`--concurrency=1`) + Cloud Workflows** against external student GCP projects. Using ADC / Cross-Project IAM avoids distributing long-lived Service Account JSON keys, isolating Terraform state in `/tmp` prevents container disk contention, and orchestrating `setup -> ready -> answer -> check -> cleanup` in Cloud Workflows guarantees `test_06_cleanup.py` executes even when `test_05_check.py` fails.
4. **Why Fresh ADK Sessions (`InMemorySessionService`) + `session.json` Dual Entropy?**
   - **Fresh ADK Session per Invocation**: Reusing one long-running chat across tasks causes unbounded token growth (re-paying for old Terraform files and MCP docs on every turn) and cross-task hallucination bleed. Every `Idea` / `Generator` / `Reviewer` / `Fixer` invocation starts a clean `InMemorySessionService` session, while cross-run learnings are distilled into `TaskLessonsMemory` (`task_lessons.json`).
   - **Runtime `session.json` (`StrictUndefined` + Lowercase Dual Entropy)**: Student lab instances inject randomized resource names (`{{random_name()}}` + `{{random_number(100,999)}}`) at runtime via `GCP_GAME_SESSION_JSON` into `challenge.md`, `instruction.md`, and `test_05_check.py` so **students cannot easily copy-and-paste static commands or another student's solution**, concurrent runs never collide on GCP global names, and Jinja2 `StrictUndefined` catches template variable typos immediately.
5. **Why the 5-Phase Stateful Grader Lifecycle (`setup -> ready -> answer -> check -> cleanup`)?**
   - `test_01_setup.py`: Provisions baseline prerequisites and enables per-task GCP APIs (`google_project_service`, `disable_on_destroy = false`) before the student begins.
   - `test_02_ready.py`: Confirms baseline state is healthy before handing the lab to the student.
   - `test_03_answer.py`: Executed only during generator calibration (`full_answer`, `wrong_answer`, or skipped in `skip_answer` / real student grading) so the exact same `test_05_check.py` grades both calibration runs and real students.
   - `test_05_check.py`: Verifies actual cloud state via GCP SDKs (`retry_on_gcp_propagation`) rather than trusting local Terraform state.
   - `test_06_cleanup.py`: Runs unconditionally (via Cloud Workflows) using 3-stage Terraform-first teardown + idempotent SDK sweep to protect tight GCP quotas (`5` VPCs, `100` SAs, Firestore DBs).

![5-Phase Stateful Grader Lifecycle GCP diagram](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/diagram_part3_5phase_lifecycle_gcp.jpg)
<figcaption>5-phase stateful grader lifecycle used identically for 3-mode calibration and live student grading.</figcaption>

***

## 2. Architecture Diagram: 4-Loop Pipeline & 6-Agent ADK `BaseAgent` Graph

In `adk_app/gcp_rule_builder/agent.py`, `GcpRuleBuilderWorkflowAgent` subclasses `google.adk.agents.BaseAgent` and declares all **six** `LlmAgent` sub-agents (`GcpCurriculumPlannerAgent`, `GcpTaskIdeaAgent`, `GcpTaskNoveltyJudgeAgent`, `GcpTaskGeneratorAgent`, `GcpTaskFairnessReviewerAgent`, `GcpTaskFixerAgent`) so **ADK Web UI** renders live agent-to-agent graph transitions and streams `EventActions(state_delta=...)` per role:

![GcpRuleBuilderWorkflowAgent — 6-Agent, 4-Loop ADK Architecture](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/arch_4loop_adk.jpg)

***

## 3. Key Runtime Source Code (`conftest.py`: Zero-Key Auth & Randomized Session)

From `gcp-game-rule-sample/conftest.py` — how each student lab resolves Cross-Project IAM / ADC (or optional SA impersonation) with **zero Service Account JSON key files**, and generates per-student randomized resource names:

```python
def _resolve_credentials() -> tuple[Any, str | None]:
    """Resolve GCP credentials via OAuth token or ADC (+ optional SA impersonation).

    Never reads Service Account JSON key files.
    """
    impersonate_sa = (
        os.getenv("GCP_TARGET_IMPERSONATE_SA", "").strip()
        or os.getenv("GOOGLE_IMPERSONATE_SERVICE_ACCOUNT", "").strip()
        or None
    )
    oauth_token = os.getenv("GOOGLE_OAUTH_ACCESS_TOKEN", "").strip()

    if oauth_token:
        from google.oauth2.credentials import Credentials as OAuthCredentials
        creds: Any = OAuthCredentials(token=oauth_token)
    else:
        import google.auth
        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    if impersonate_sa:
        from google.auth import impersonated_credentials
        creds = impersonated_credentials.Credentials(
            source_credentials=creds,
            target_principal=impersonate_sa,
            target_scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
    return creds, impersonate_sa


def _make_random_helpers(seed: str) -> tuple[Any, Any]:
    rng = random.Random(seed)

    def random_name() -> str:
        raw = _generate_name(style="hyphen", seed=rng.randint(0, 2**31 - 1))
        cleaned = re.sub(r"[^a-z0-9-]", "-", raw.lower()).strip("-")
        return cleaned or "gcp-item"

    def random_number(low: int = 100, high: int = 999) -> int:
        return rng.randint(int(low), int(high))
```

***

## Repositories & Up Next in Part 4
- **Game & Grader Repo**: [`wongcyrus/hkiit-cloud-guardians`](https://github.com/wongcyrus/hkiit-cloud-guardians)
- **Generator Repo**: [`wongcyrus/gcp-game-rule-builder`](https://github.com/wongcyrus/gcp-game-rule-builder)
- **Public Sample Runtime**: [`wongcyrus/gcp-game-rule-sample`](https://github.com/wongcyrus/gcp-game-rule-sample)
- **Part 3 6-Agent Motion-Comic Story Video**: [Watch on YouTube (`UTMD8m_FJo4`)](https://youtu.be/UTMD8m_FJo4)
- **Part 4 Google ADK Architecture Video**: [Watch on YouTube (`jomz9n-c4Xw`)](https://youtu.be/jomz9n-c4Xw)
- **Part 5 `$0.26` Cycle & `$80` Scale-Up Video**: [Watch on YouTube (`lpd23woN9Go`)](https://youtu.be/lpd23woN9Go)
- **Official Master Promotion Video (`4:00`)**: [Watch on YouTube (`Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)

In **Part 4**, we open the hood on Google ADK: how `AdkToolGuardMiddleware` implements `before_tool_callback`, `after_tool_callback`, and `after_model_callback`, plus the 11 real bugs we hit and fixed (including ADK `branch` isolation and scaling Loop 1 past 160 tasks).

#gde #GoogleDeveloperExperts
