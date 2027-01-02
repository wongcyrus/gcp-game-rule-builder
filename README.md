<p align="center">
  <img src="docs/images/logo.jpg" alt="GCP Game Rule Builder Logo" width="140" />
</p>

<h1 align="center">GCP Game Rule Builder</h1>

<p align="center">
  <strong>Autonomous 6-Agent, 4-Loop Engineering GCP Learning Exercise Generator</strong><br/>
  Built with <strong>Google ADK (<code>google-adk[mcp]</code>)</strong>, <strong>Vertex AI Gemini 4</strong>, <strong>Terraform</strong>, and <strong>Model Context Protocol (MCP)</strong>
</p>

<p align="center">
  <a href="https://www.youtube.com/playlist?list=PLNSMDTV0RoT4"><strong>Full Video Playlist (All 14 Official Videos)</strong></a> •
  <a href="https://youtu.be/Fa7r0hW3a1Y">Official Master Promotion Video (4:00)</a> •
  <a href="https://youtu.be/UTMD8m_FJo4">Part 3: 6-Agent Comic Story Video</a> •
  <a href="https://youtu.be/jomz9n-c4Xw">Part 4: Google ADK Architecture Video</a> •
  <a href="https://youtu.be/lpd23woN9Go">Part 5: $0.26 Cycle &amp; $80 Scale-Up Video</a><br/>
  <a href="docs/BLOG_DEVTO_GCP_PART1_ARCHITECTURE.md">Blog Part 3: 6-Agent, 4-Loop Architecture</a> •
  <a href="docs/BLOG_DEVTO_GCP_PART2_ADK_CALLBACKS.md">Blog Part 4: Inside Google ADK &amp; SkillToolset</a> •
  <a href="docs/BLOG_DEVTO_GCP_PART3_CYCLE_AND_BENCHMARKS.md">Blog Part 5: $0.26 Cycle &amp; 226-Task Benchmarks</a> •
  <a href="docs/BLOG_DEVTO_GCP_PART4_ORAL_QUESTION_GENERATOR.md">Blog Part 7: 4-Agent ADK Oral Question Generator</a>
</p>

---

## Why This Project?

Manually authoring hands-on Google Cloud learning exercises does not scale: GCP services, `hashicorp/google` Terraform schemas, API dependencies, and Cloud Console workflows evolve constantly, and each exercise requires **16 coordinated files** (`challenge.md`, `instruction.md`, `setup.tf`, `answer.tf`, `wrong_answer.tf`, `session.json`, `test_01_setup.py`–`test_06_cleanup.py`, `metadata.json`, and 3-mode verification transcripts).

**`gcp-game-rule-builder`** applies **4-Loop Engineering** with **Google ADK**, **Native ADK `SkillToolset` (21 skills)**, and **Lean MCP** (**Google Developer Knowledge MCP** + **Filesystem MCP**, zero Docker/Terraform MCP overhead) to invent, author, review, and live-verify self-calibrating GCP exercises against real Google Cloud infrastructure—with zero manual editing.

<p align="center">
  <img src="docs/images/arch_4loop_adk.jpg" alt="GcpRuleBuilderWorkflowAgent — 6-Agent, 4-Loop ADK Architecture" width="820" />
</p>

---

## Key Design Principles

1. **4-Loop Progressive Gating (6 Specialized ADK `LlmAgent`s)**:
   - **Loop 1 — Curriculum Planning, Compact Ideation & Hybrid Novelty Judge (`GcpCurriculumPlannerAgent` → `GcpTaskIdeaAgent` → `GcpTaskNoveltyJudgeAgent` + `task_dedup.py`)**:
     - **`GcpCurriculumPlannerAgent`** plans a **5-slot batch** every 5 iterations (`~$0.032` / 5 slots = `$0.006`/task amortized) across 18 fast GCP domains (including `compute`/Cloud Armor, private `dns`, and `cloudbuild`), enforcing balanced `create`/`modify`/`debug` archetypes and **≥2 cross-service integrations** per batch.
     - **`GcpTaskIdeaAgent`** receives 1 blueprint slot + a **~75% smaller service-scoped avoid list** (full detail only for the target service(s), title-only index for the rest) and the exact `next_task_id`, cutting Idea cost `4×–12×` (`$0.073–$0.228 → $0.018`/task).
     - **`GcpTaskNoveltyJudgeAgent`** gates the `gemini-embedding-001` gray zone (`0.85 ≤ cosine < 0.96`, with `< 0.85` auto-accept and `≥ 0.96` auto-reject) against the top-3 nearest tasks (`~$0.008–$0.012`/call), checking both true Terraform-level novelty and single-project cleanup feasibility (blocking traps like Cloud KMS and Cloud Run Direct VPC Egress subnet locks) while returning actionable `pivot_suggestion` hints on rejection.
   - **Loop 2 — Authoring & `$0` Local Check (`GcpTaskGeneratorAgent`)**: Grounded by live GCP docs via **Lean MCP** (`Google Developer Knowledge MCP` + `Filesystem MCP`) and **Native ADK `SkillToolset`** (`21` skills in `SkillDiscoveryMode.LAZY` with read-only `tool_filter=["list_skills", "load_skill", "load_skill_resource"]`, excluding `run_skill_script`), enforces full `write_file` authoring, and validates HCL/AST locally (`validate_tf_local`, `validate_task_local`).
   - **Loop 3 — Static Gate & Fairness Judge (`gcp_task_validator.py` + `GcpTaskFairnessReviewerAgent`)**: Multi-region `terraform validate` + isolated read-only reviewer (`tools=[]`, `include_contents="none"`, `output_schema=TaskFairnessReview`) before spending cloud time.
   - **Loop 4 — 3-Mode Live Calibration & Learning (`pytest` + `GcpTaskFixerAgent` + `TaskLessonsMemory`)**: Tests `full_answer` (must pass), `skip_answer` (must fail), and `wrong_answer` (must fail) on a live GCP sandbox, feeding failures + `setup` outputs to `GcpTaskFixerAgent` and distilling pitfalls into `task_lessons.json`.
2. **Official Google ADK Multi-Agent Orchestration**:
   - `GcpRuleBuilderWorkflowAgent` (`adk_app/gcp_rule_builder/agent.py`) declares all **6 real `LlmAgent`s** (`GcpCurriculumPlannerAgent`, `GcpTaskIdeaAgent`, `GcpTaskNoveltyJudgeAgent`, `GcpTaskGeneratorAgent`, `GcpTaskFairnessReviewerAgent`, `GcpTaskFixerAgent`) as `sub_agents` with `include_contents="none"` and `output_key`, executing them natively via `sub_agent.run_async(sub_ctx)` and streaming real ADK `Event`s + `EventActions(state_delta=...)`.
   - `AdkToolGuardMiddleware` (`agents/logging_middleware.py`) enforces `before_tool_callback` research/call caps (and blocks `run_skill_script` as defense-in-depth), `after_tool_callback` MCP payload offloading (`_DOC_OFFLOAD_TOOLS`), and lossless `after_model_callback` token/cost tracking against live **Google Cloud Billing Catalog API** SKUs (`services/C7E2-9256-1C43`).
   - **Native ADK `SkillToolset` + `scripts/sync_google_skills.py`**: Syncs `18` curated official Google Cloud skills (`https://github.com/google/skills`) + official HashiCorp `terraform-style-guide` (`https://github.com/hashicorp/agent-skills`) into gitignored `.gcp-skills/` (`21` total skills with repo-local `gcp-game-tf` & `gcp-game-vpc`), with tag-based dynamic routing (`select_skills_for_tags`) and `gcp-game-tf` single-file / Console-only precedence.
   - **Why Lean MCP + `SkillToolset` Replaced Terraform MCP**: Dropping `hashicorp/terraform-mcp-server` eliminated Docker Stdio startup overhead and noisy schema-lookup loops; `SkillToolset` (`gcp-game-tf`, `google-cicd-terraform`, `terraform-style-guide`) + `validate_tf_local` (`terraform validate` + `python-hcl2` + `gcp_policy.py`) handles Terraform authoring faster and more reliably.
3. **Anti-Copy-Paste Session Injection & 5-Phase Grader Lifecycle**:
   - Runtime `session.json` (`GCP_GAME_SESSION_JSON`) uses Jinja2 `StrictUndefined` + lowercase dual entropy (`{{random_name()}}` + `{{random_number(100,999)}}`) so every student gets unique resource names and cannot copy-paste static answers.
   - Stateful 5-phase lifecycle: `test_01_setup.py` → `test_02_ready.py` → `test_03_answer.py` → `test_05_check.py` (pure `google-cloud-*` SDK verification) → `test_06_cleanup.py` (3-stage Terraform-first + idempotent SDK sweep).

<p align="center">
  <img src="docs/images/adk_middleware_lifecycle.jpg" alt="Google ADK Native Sub-Agent & Middleware Lifecycle" width="820" />
</p>

---

## 4-Repository Ecosystem (Security Boundary)

Generated rules and Terraform solution templates (`answer.tf`) are **never stored inside this builder repository** so students cannot read assignment answers on GitHub:

| Repository | Visibility | Responsibility |
| --- | --- | --- |
| **`gcp-game-rule-builder`** *(this repo)* | Public | Google ADK agents, policy/AST/HCL2 validators, `gemini-embedding-001` deduplication, `TaskLessonsMemory`, live FinOps telemetry, and workflow orchestrator |
| **`gcp-game-rule-sample`** | Public | Self-contained `conftest.py` (`GCP_GAME_SESSION_JSON` + Cross-Project IAM / ADC / SA impersonation), `helper/gcp_tf_helper.py`, static tests, and sample tasks |
| **`gcp-game-rule-private`** | Private | Live private assignment bank (`tests/game01/`), `task_ideas_memory.json`, `task_lessons.json`, and `unsuccessful/` |
| **GCP Stateful Grader Runtime** | Runtime | Cloud Run (`--concurrency=1`) + Cloud Workflows orchestrating `setup -> ready -> answer -> check -> cleanup` across external student GCP projects |

---

## Dual-Project Isolation & Per-Role Gemini Models

1. **Project A — Generator / AI Project (Vertex AI GCP ONLY)**:
   - Enforces `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_LOCATION=global`, and ADC / Service Account auth (no AI Studio).
   - **Curriculum Planner / Idea / Novelty Judge (`ADK_CURRICULUM_PLANNER_MODEL_ID`, `ADK_IDEA_MODEL_ID`, `ADK_NOVELTY_JUDGE_MODEL_ID`)**: `gemini-3.8-flash` (`output_schema=CurriculumPlan` / `GcpTaskConcept` / `NoveltyJudgment`, `include_contents="none"`).
   - **Generator / Fixer / Reviewer (`ADK_*_MODEL_ID`)**: `gemini-4-carbon` (`include_contents="none"`).
   - **Embeddings (`ADK_EMBEDDING_MODEL_ID`)**: `gemini-embedding-001` via `google.genai.Client(vertexai=True)` at `us-central1`.
2. **Project B — Target Sandbox Project (`GCP_TARGET_PROJECT_ID`, `GCP_TARGET_REGION`)**:
   - Uses **Cross-Project IAM + ADC** or **SA Impersonation (`GCP_TARGET_IMPERSONATE_SA`)** with zero Service Account JSON key files.
   - Single-project reuse rules enforced by `agents/gcp_policy.py` (`google_project_service` in `setup.tf` with `disable_on_destroy = false`, no `ABANDON`/`RETAIN`/`prevent_destroy`, no KMS keyrings, `force_destroy = true`, `delete_contents_on_destroy = true`, `deletion_protection = false`).

---

## Day-1 Prerequisites & Quick Start

1. **Authenticate `gcloud` CLI & Application Default Credentials (ADC)**:

```bash
gcloud auth login
gcloud auth application-default login
```

2. **Bootstrap Project A & Project B APIs/IAM**:

```bash
cp terraform/bootstrap/terraform.tfvars.example terraform/bootstrap/terraform.tfvars
# Edit terraform/bootstrap/terraform.tfvars with your Project A and Project B IDs
terraform -chdir=terraform/bootstrap init
terraform -chdir=terraform/bootstrap apply
```

3. **Install Dependencies & Configure `.env`**:

```bash
bash setup.sh
source .venv/bin/activate
cp .env.example .env
# Edit .env with GOOGLE_CLOUD_PROJECT, GCP_TARGET_PROJECT_ID, and rule repository paths
```

4. **Run Generation, ADK Web UI, or Unit Tests**:

```bash
# Sync curated official Google Cloud + HashiCorp skills into .gcp-skills/
python scripts/sync_google_skills.py

# CLI workflow (includes lightweight FastAPI live dashboard at http://127.0.0.1:8080)
python workflow.py --count 1

# 4-Agent Cyclic Google ADK Oral Question Bank Generator (exports to HKIIT Cloud Guardians server bank)
python -m agents.gcp_oral_question_workflow --count 4 --output "../gcp-pocket-rpg/src/platform_api/oral_bank_data.json"

# Google ADK Web UI (live native sub_agent Graph, Traces, State & Events)
adk web adk_app

# Offline unit test suite (96 tests)
python -m pytest -q
```

---

## Benchmarks & Documentation

- **Initial `$10` Sweep**: **19 / 19** tasks passed (`$8.80` total) and **19 / 19 (100%)** passed independent `with_answer` + `skip_answer` grader verification (`3,643.2s`).
- **Post-Fix `$2` Trace Run**: **5 / 5** tasks passed with **80.0%** zero-shot pass rate (up from `52.6%`) and **$0.3681** average cost/task (including full `after_model_callback` Reviewer billing).
- **160+ to 226-Task `$80` Scale-Up (`GcpCurriculumPlannerAgent` + `GcpTaskNoveltyJudgeAgent`)**: Scaling past 160 tasks by replacing the static `0.85` cosine gate and 49 KB flat avoid-list prompt with the 3-agent Loop 1 cut `IdeaAgent` cost **`4×–12×`** (`$0.073–$0.228 → $0.018`, `4,705 in / 1,508 out`), amortized 5-slot batch planning to **`$0.006/task`**, gated gray-zone overlaps for **`$0.008–$0.012/call`**, and achieved a **`93.7%` live pass rate (`104 / 111` verified tasks)** in our **`$80` production scale-up run**—growing the total verified bank to **`226` GCP tasks** (`196` private + `30` public).
- **Deep Dive & Videos**:
  - **Full Video Playlist:** [HKIIT Cloud Guardians — Official Demos & Google ADK Guides (All 14 Videos)](https://www.youtube.com/playlist?list=PLNSMDTV0RoT4)
  - [Official Master Promotion Video — HKIIT Cloud Guardians (YouTube)](https://youtu.be/Fa7r0hW3a1Y)
  - [Part 3 Video — Meet the 6 Google ADK Agents (Motion-Comic Story)](https://youtu.be/UTMD8m_FJo4)
  - [Part 4 Video — Inside Google ADK Architecture, SkillToolset & Callbacks](https://youtu.be/jomz9n-c4Xw)
  - [Part 5 Video — `$0.26` Cycle & `$80` Scale-Up (`226` Verified Labs)](https://youtu.be/lpd23woN9Go)
  - [Dev.to Part 3 — 6-Agent, 4-Loop Architecture, Comic Story & 5-Phase Lifecycle](docs/BLOG_DEVTO_GCP_PART1_ARCHITECTURE.md)
  - [Dev.to Part 4 — Official 6-Agent ADK Streaming, Callbacks & Bug Chronicle](docs/BLOG_DEVTO_GCP_PART2_ADK_CALLBACKS.md)
  - [Dev.to Part 5 — `$0.26` Cycle Trace, 16 Artifacts & `$80` Scale-Up Benchmarks](docs/BLOG_DEVTO_GCP_PART3_CYCLE_AND_BENCHMARKS.md)
  - [Dev.to Part 6 — 5 On-Device Gemma 4 E2B WebGPU UX Capabilities & 100% Server-Side Voice-Only Oral Defense (`hkiit-cloud-guardians`)](https://github.com/wongcyrus/hkiit-cloud-guardians/blob/main/docs/BLOG_PART6_GEMMA4_WEBAI_AND_VOICE_ORAL_DEFENSE.md)
  - [Dev.to Part 7 — Gen-Question on Google ADK: 4-Agent Cyclic Oral Question Bank Generator](docs/BLOG_DEVTO_GCP_PART4_ORAL_QUESTION_GENERATOR.md)
  - [Complete Cycle Dossier (`164_uptime_check_create`)](docs/BLOG_CYCLE_DOSSIER.md) & [CHANGELOG.md](CHANGELOG.md)
