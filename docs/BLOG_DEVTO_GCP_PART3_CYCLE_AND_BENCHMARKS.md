---
title: "Part 5: One Complete $0.26 Cycle & $80 Scale-Up — 6-Agent Prompts, 16 Artifacts & 226 Verified Labs"
published: false
description: "Complete trace of task 164_uptime_check_create ($0.258780, zero Fixer retries): 6-agent system prompts, all 16 generated files, 3-mode pytest outputs, and $80 scale-up benchmarks (104/111 PASS, 93.7%, 226 verified tasks)."
tags: gcp, terraform, testing, gde
series: "HKIIT Cloud Guardians & Autonomous Google ADK Lab Generator"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_part3_gde.jpg?v=2
---

{% youtube lpd23woN9Go %}

> 🎬 **[Watch the Part 5 `$0.26` Cycle & `$80` Scale-Up Benchmarks Explainer (`https://youtu.be/lpd23woN9Go`)](https://youtu.be/lpd23woN9Go)** · **[6-Agent Motion-Comic Story (`https://youtu.be/UTMD8m_FJo4`)](https://youtu.be/UTMD8m_FJo4)** · **[Official Master Promotion Video (`https://youtu.be/Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)**

> 📺 **Full Video Playlist:** [HKIIT Cloud Guardians — Official Demos & Google ADK Guides (All 14 Videos)](https://www.youtube.com/playlist?list=PLNSMDTV0RoT4)

> **Series Overview**:
> - **Part 1**: *Learn Google Cloud by Playing a Cloud Guardians RPG* — the gamified learning experience, 36-floor real-scale HKDI & IVE (Lee Wai Lee) Campus / HKIIT, Living GCP Architecture World, Buddy Trails, **4 real Firestore DB score paths** (live GCP CloudMon labs with zero `???` masking, 101 speak-once GCP concepts, Voice-Only Oral Defense, and 16 graded GCP mini-games) + 3 hidden campus Easter eggs & 8 lore scrolls, 5 on-device Gemma 4 E2B WebGPU UX capabilities (Battle AI Tutor `0%` XP penalty, Multi-Turn Trainer Stylist with `apply_trainer_look`, 100% GCP Name Picker, 203 Floor-Aware NPCs, Live Battle Narrator), `Solo mode` ↔ `Join campus` with contextual nearby `Private chat`, Trilingual UI switcher (`EN` | `繁體` | `简体`), and classroom Exam Mode.
> - **Part 2**: *Inside HKIIT Cloud Guardians* — durable Cloud Workflows grading, hardened Firebase Hosting/Identity Platform, `Open`/`Close` campus toggle + `Solo mode` ↔ `Join campus`, 4-path gradebook with Oral Round/Epoch rotation, live `💸 Gemini Spend`, up to **7-sheet `.xlsx`** gradebooks, 4-layer anti-cheat hardening, data-driven 36-floor collision & blueprint verification, and zero-key Cross-Project IAM.
> - **Part 3**: *Why We Built a 6-Agent, 4-Loop GCP Learning Exercise Generator* — how tasks are autonomously created with Google ADK, fresh session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 4**: *Inside Google ADK — 6-Agent BaseAgent Streaming, Native SkillToolset, FinOps & Lean MCP* — `BaseAgent` 6-agent graph streaming, native `SkillToolset` (`21` skills), `after_model_callback` FinOps, and Lean MCP (zero Terraform Docker).
> - **Part 5 (this post)**: *One Complete `$0.26` Cycle & `$80` Scale-Up — 6-Agent Prompts, 16 Artifacts & 226 Verified Labs* — real prompts, all 16 output artifacts, and live `$80` (`93.7%` pass rate) scale-up benchmarks.
> - **Part 6**: *5 On-Device Gemma 4 E2B WebGPU UX Capabilities & 100% Server-Side Voice-Only Oral Defense (`gemini-decision-2`)* — Classic Web Worker OPFS architecture, multi-turn `preface.tools` (`apply_trainer_look`), `1,080` GCP-themed trainer names, and 100% server-side Voice-Only Trilingual Oral & Concept Grading via Vertex AI Decisions API (`gemini-decision-2`, `0` output tokens, `~$0.000044/call`) + `gemini-3.1-flash-lite` failover, SHA-256 voice hash anti-sharing, and live Teacher Oral Marks & Gemini Spend reports.
> - **Part 7**: *Gen-Question on Google ADK — 4-Agent Cyclic Oral Question Bank Generator with MCP & SkillToolset* — how `GcpOralQuestionWorkflowAgent` mines, grounds in official `cloud.google.com` docs via Developer Knowledge MCP + 21 ADK skills, localizes into spoken HK Cantonese (`zh-HK`), and calibrates 100-point oral rubrics.

## TL;DR

- **`$0.258780` for one live-verified task (`164_uptime_check_create`):** Zero Fixer retries, 16 coordinated artifacts, and full 3-mode live `pytest` verification (`full` PASS, `skip` FAIL, `wrong` FAIL).
- **Proven sweep reliability (`93.7%` at scale):** `19/19` (`100%`) tasks passed independent 2-mode sweeps (`$8.80`); post-fix zero-shot accuracy jumped **`52.6% → 80.0%`**; and our **`$80` production run** added **`104 / 111` (`93.7%`)** verified tasks—bringing the bank to **`226` live-verified GCP tasks** (`196` private + `30` public).
- **End-to-end course economics:** Build 50 tasks once for `~$13–$16`, then run 100 active students for `~$15.15 / mo` (`~$0.15 / student`).

![TL;DR Infographic showing exact $0.258780 cost breakdown, 19/19 sweep benchmarks, 80% zero-shot rate, and 100-student economics](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/tldr_part5_cycle_benchmarks.jpg)
<figcaption>Part 5 at a glance — single-task token breakdown, sweep results, and classroom FinOps.</figcaption>

***

## 1. Loop 1: `IDEA_AGENT_INSTRUCTIONS` + `GcpTaskConcept` Output

From `agents/gcp_task_idea_agent.py`:
```text
You are a GCP hands-on lab task idea generator that creates detailed learning concepts
with three difficulty variations (BEGINNER, INTERMEDIATE, ADVANCED) for a Google Cloud game.

[format_concise_policy_prompt() injected: single-project reuse rules, no KMS keyrings,
 google_project_service in setup.tf with disable_on_destroy = false]

=== YOUR TASK ===
1. Choose ONE specific, distinct GCP hands-on scenario NOT yet covered (check context for existing/failed concepts).
   You MAY reuse an already-covered GCP service as long as you target a DIFFERENT feature, integration, or failure mode.
2. Name `concept` after the specific 3-6 word scenario/feature (NEVER a bare service name).
```
- **Model Config**: `gemini-3.8-flash`, `temperature=0.5`, `max_output_tokens=32768`, `output_schema=GcpTaskConcept`.
- **User Prompt Steering (`workflow/idea_generator.py`)**: Originally injected the flat `task_ideas_memory.json` avoid list directly into `GcpTaskIdeaAgent`; once the private bank scaled past 160 tasks, we upgraded Loop 1 to **3 specialized agents** (`GcpCurriculumPlannerAgent` 5-slot batch → service-scoped compact `GcpTaskIdeaAgent` → `GcpTaskNoveltyJudgeAgent` gray-zone `0.85–0.96` gate — see Section 5.4 below for live scale-up benchmarks).
- **Selected Output (for this `$0.26` trace)**: `164_uptime_check_create` (`BEGINNER`, `create`, `10 min`, `20 marks`), verified novel by `gemini-embedding-001`.

***

## 2. Loop 2: Complete 16-File Task Bundle (`164_uptime_check_create`)

`GcpTaskGeneratorAgent` (`gemini-4-hydrogen`) enforces **full `write_file` only** (never `edit_file`) and must pass `@tool validate_tf_local` and `@tool validate_task_local` before finishing. Every verified task writes a self-contained 16-file bundle under `tests/sample/164_uptime_check_create/`:

| File | Purpose |
| --- | --- |
| `concept.md` / `session.json` | Learning objective + Jinja2 `StrictUndefined` lowercase dual-entropy runtime variables |
| `challenge.md` / `instruction.md` | 100%-marks spoiler-free student brief + `-50%`-marks 3-section Google Cloud Console guide (zero CLI/TF mandates) |
| `setup.tf` / `answer.tf` / `wrong_answer.tf` | Per-task API enablement + calibration solution + mandatory near-miss broken fixture |
| `test_01_setup.py` .. `test_03_answer.py` | Stateful grader phases (`setup` -> `ready` -> `answer`) |
| `test_05_check.py` / `test_06_cleanup.py` | Live `google-cloud-monitoring` SDK assertions + idempotent 3-stage Terraform-first SDK cleanup |
| `metadata.json` | Live JUnit timing estimates, `live_verified_sha256`, and provenance |
| `test_result.txt`, `no_answer_test_result.txt`, `wrong_answer_test_result.txt` | Saved 3-mode `pytest` verification transcripts |

### Key Artifact Excerpts

**`challenge.md`** (100% marks brief — no spoilers):
```markdown
## Requirements
1. Create a Cloud Monitoring uptime check named `{{uptime_check_name}}` in project `{{project_id}}`.
2. Target the external URL resource (`uptime_url`) with hostname `example.com` and path `/` over **HTTPS** on port `443` using a `GET` request with SSL certificate validation enabled and `2xx` accepted response status codes.
3. Configure the polling interval (**Check frequency**) to **1 minute** (`60s`) and the **Response timeout** to **10 seconds** (`10s`).
4. Add a **Response content matcher** verifying that the response body **contains** the exact string `Example Domain`.
```

**`session.json`** (Jinja2 `StrictUndefined` + lowercase dual entropy):
```json
{
  "stack_name": "gcp-game-{{random_name()}}-stk-{{random_number(100,999)}}",
  "answer_stack_name": "gcp-game-{{random_name()}}-ans-{{random_number(100,999)}}",
  "task_type": "create",
  "uptime_check_name": "gcp-game-{{random_name()}}-upt-{{random_number(100,999)}}"
}
```

**`setup.tf`** (enables Monitoring API safely without disabling on destroy):
```hcl
resource "google_project_service" "monitoring" {
  project                    = var.project_id
  service                    = "monitoring.googleapis.com"
  disable_on_destroy         = false
  disable_dependent_services = false
}
```

**`answer.tf` vs. `wrong_answer.tf`**:
- `answer.tf` creates `google_monitoring_uptime_check_config.main` (`https://example.com/`, `port = 443`, `use_ssl = true`, `validate_ssl = true`, `period = "60s"`, `timeout = "10s"`, `STATUS_CLASS_2XX`, `content_matchers` `"Example Domain"` `CONTAINS_STRING`).
- `wrong_answer.tf` mutates `period` to `"300s"`, `timeout` to `"30s"`, `validate_ssl` to `false`, and omits `content_matchers` so `test_03_answer.py` deploys cleanly while `test_05_check.py` **must fail**.

**`test_05_check.py` & `test_06_cleanup.py`**:
```python
# test_05_check.py — Pure google-cloud-monitoring SDK verification with propagation retry
client = monitoring_v3.UptimeCheckServiceClient(credentials=creds)
cfg = [c for c in client.list_uptime_check_configs(request={"parent": parent})
       if c.display_name == uptime_check_name][0]
assert _duration_seconds(cfg.period) == 60
assert _duration_seconds(cfg.timeout) == 10
assert cfg.http_check.use_ssl is True and cfg.http_check.validate_ssl is True

# test_06_cleanup.py — Stage 2 Terraform destroy + Stage 3 idempotent SDK sweep
destroy_task_infra(json_input)
for cfg in client.list_uptime_check_configs(request={"parent": parent}):
    if cfg.display_name == uptime_check_name:
        client.delete_uptime_check_config(request={"name": cfg.name})
```

**`metadata.json`**:
```json
{
  "task_id": "164_uptime_check_create",
  "difficulty": "beginner",
  "estimated_minutes": 10,
  "marks": 20,
  "setup_seconds_estimate": 12,
  "check_seconds_estimate": 1,
  "check_fail_seconds_estimate": 73,
  "cleanup_seconds_estimate": 15,
  "provenance": {
    "verification": "live_pytest_junit",
    "live_verified_sha256": "f5e61c01d72866f1"
  }
}
```

***

## 3. Loop 3 & Loop 4: Fairness Review + 3-Mode Live `pytest` + Token Breakdown

**Isolated `GcpTaskFairnessReviewerAgent` (`tools=[]`, `output_schema=TaskFairnessReview`)**:
```json
{
  "passed": true,
  "failure_stage": "none",
  "issues": [],
  "untested_requirements": [],
  "undocumented_assertions": [],
  "student_solvable_via_console": true,
  "summary": "Task 164_uptime_check_create is well-aligned and student-fair..."
}
```

**3-Mode Live `pytest` on Target Sandbox (`<SANDBOX_PROJECT_ID>`)**:
1. **`full_answer`**: `5 passed in 40.66s`
2. **`skip_answer`** (`SKIP_ANSWER_TESTS=True`): `1 failed, 3 passed, 1 skipped in 93.32s` (`Expected exactly 1 uptime check..., found 0`)
3. **`wrong_answer`** (`ANSWER_TEMPLATE_FILE=wrong_answer.tf`): `1 failed, 4 passed in 111.73s` (`Expected polling period of 60 seconds (1 minute), got 300.0s`)

**Exact Token & Cost Breakdown (`$0.258780`, `0` Fixer retries)**:

| Loop / Role | Model | Input (Uncached) | Cache Read | Output (+Thoughts) | Cost (USD) |
|---|---|---:|---:|---:|---:|
| **Idea** | `gemini-3.8-flash` | 4,078 | 0 | 4,000 *(3,394 thoughts)* | `$0.036117` |
| **Embedder** | `gemini-embedding-001` | 282 | 0 | 0 | `$0.000042` |
| **Generator** | `gemini-4-hydrogen` | 51,215 | 236,020 | 16,015 *(9,515 thoughts)* | `$0.205668` |
| **Reviewer** | `gemini-4-hydrogen` | 4,292 | 0 | 1,402 *(1,200 thoughts)* | `$0.016953` |
| **Total** | — | **59,867** | **236,020** | **21,417** | **`$0.258780`** |

![Exact single-task generation cost flow GCP diagram totaling $0.258780](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/diagram_part5_cost_flow_gcp.jpg)
<figcaption>Exact token & Cloud Billing API cost flow for task 164_uptime_check_create ($0.258780, zero Fixer retries).</figcaption>

***

## 4. Intermediate Output Proof: How Loops Catch & Fix Real Defects

Zero-shot runs are great, but the real power of Loop Engineering shows up when an intermediate gate catches a subtle defect and `GcpTaskFixerAgent` repairs it automatically. Here are two real `attempt1 → attempt2` traces from our sweeps:

### Example A — Loop 3 (`GcpTaskFairnessReviewerAgent`) Catching Nonexistent Console UI (`158_cloud_tasks_target_routing_debug`)

**`fairness_review_attempt1.txt` (Rejected before touching live GCP):**
```json
{
  "passed": false,
  "failure_stage": "instruction",
  "issues": [
    "Google Cloud Console for Cloud Tasks does not expose queue-level HTTP target override controls (HTTP method override, URI override scheme/host/path/enforce mode, header overrides, or queue-level OIDC token configuration) in the Queue Configuration or Edit Queue UI; those settings can only be configured via gcloud CLI, REST/RPC API, or Terraform. As a result, the Console steps in instruction.md reference nonexistent UI sections and a student using only the Google Cloud Console cannot solve the task."
  ],
  "student_solvable_via_console": false
}
```

**`fairness_review_attempt2.txt` (After `GcpTaskFixerAgent` re-scoped to Console-solvable queue controls):**
```json
{
  "passed": true,
  "failure_stage": "none",
  "issues": [],
  "student_solvable_via_console": true,
  "summary": "All artifacts are aligned and student-fair. instruction.md is a clean 3-section Google Cloud Console guide with no CLI or Terraform leaks..."
}
```

### Example B — Loop 4 (`pytest` + `GcpTaskFixerAgent`) Fixing an SDK Import Hallucination (`101_pubsub_schema_create`)

**`pytest_attempt1.txt` (`1 error in 0.36s`):**
```text
tests\sample\101_pubsub_schema_create\test_05_check.py:6: in <module>
    from google.pubsub_v1.types import BatchSettings, Encoding, Schema
E   ImportError: cannot import name 'BatchSettings' from 'google.pubsub_v1.types'
=========================== short test summary info ===========================
ERROR tests/sample/101_pubsub_schema_create/test_05_check.py
============================== 1 error in 0.36s ===============================
```

**`pytest_attempt2.txt` (After `GcpTaskFixerAgent` repaired the SDK import):**
```text
tests/sample/101_pubsub_schema_create/test_01_setup.py::test_setup PASSED
tests/sample/101_pubsub_schema_create/test_02_ready.py::test_ready PASSED
tests/sample/101_pubsub_schema_create/test_03_answer.py::test_answer PASSED
tests/sample/101_pubsub_schema_create/test_05_check.py::test_check PASSED
tests/sample/101_pubsub_schema_create/test_06_cleanup.py::test_cleanup PASSED
============================= 5 passed in 54.64s ==============================
```

***

## 5. Benchmark Results: `$10` Sweep vs. `$2` Post-Fix Trace

1. **Initial `$10` Generation Sweep**:
   - **19 / 19 tasks passed** (`101`–`155`) for **$8.80 total**.
   - **Independent 2-Mode Sweep (`scripts/run_task_sweep.py`)**: **19 / 19 (100%)** passed both `with_answer` and `skip_answer` in `3,643.2s`.
2. **Post-Fix `$2` Trace Run (`158`–`170`)**:
   - **5 / 5 tasks passed** (`100%`).
   - **Zero-shot pass rate** jumped from **52.6% → 80.0%** (`+27.4 pp`).
   - **Average cost per passing task** dropped from **$0.3994 → $0.3681/task** (even with Reviewer's `$0.0305/task` now accurately billed).
3. **ADK `SkillToolset` + Zero-Terraform-MCP Live Validation Runs**:
    - **`182_gcs_cors_modify`** (`$0.313 USD`, `6` calls): Live ADK `load_skill('google-cloud-storage-basics')` + `load_skill('gcp-game-tf')`, passing full live `pytest` JUnit verification.
    - **`185_workflows_parallel_modify`** (`$0.306 USD`, `0` Terraform MCP / Docker calls): Passed full live `pytest` JUnit verification inside a capped `$1.00` budget run (where Iteration 2 cleanly stopped & rolled back at the budget cap).

### Scaling Past 160 Tasks: `GcpTaskNoveltyJudgeAgent` & `GcpCurriculumPlannerAgent` Benchmarks

At 145–160 private tasks, we measured three sequential Loop 1 architectures live against Project B:

| Loop 1 Architecture (at 145–160+ Tasks) | Idea Prompt Size | `IdeaAgent` Cost / Iter | Extra Agent Cost | Live Outcome & Diversity |
| :--- | :---: | :---: | :---: | :--- |
| **Hard `cosine < 0.85` + 49 KB flat list** | `~13.4K` in / `~10.1K` out | `$0.42–$0.68` *(4–6 retries)* | `$0` | `44%` iter failure rate (`40/43` false rejections); `~$1.55`/task |
| **+ `GcpTaskNoveltyJudgeAgent` (`0.85–0.96`)** | `~13.4K` in / `~10.1K` out | `$0.073–$0.228` | **`$0.008–$0.012`** / judge call | Accurately approved `613_cloud_tasks_oidc_create` (`http_target.oidc_token`, `$0.36` total) & caught duplicate `Cloud Scheduler PubSub Target Attributes` → pivoted to brand-new `616_regional_secret_residency_debug` |
| **+ `GcpCurriculumPlannerAgent` + Service-Scoped Prompt** | **`4,705` in / `1,508` out** *(`-85%` output)* | **`$0.018`** *(`4×–12×` cheaper)* | **`$0.032` / 5 slots** (`$0.006`/task) | Planned 5 untapped domains in 23s (`dns+vpc`, `cloudbuild+pubsub`, `compute` Cloud Armor, `scheduler+run`, `secretmanager` CEL); `619_dns_query_logging_basic` passed live GCP pytest |

> [!TIP]
> Pairing **vector retrieval** (fast `$0` pre-filter) with two focused Flash agents — a **batch `CurriculumPlanner`** (`$0.006`/task amortized) and a **gray-zone `NoveltyJudge`** (`$0.008–$0.012`/call) — beat tuning static cosine thresholds on both cost and curriculum diversity once the library scaled past 150 tasks.

### Production Scale-Up: The `$80` Run (`104` New Verified Tasks at `93.7%` Pass Rate, `226` Total Tasks)

Following the 3-Agent Loop 1 upgrade (`GcpCurriculumPlannerAgent` + compact `GcpTaskIdeaAgent` + `GcpTaskNoveltyJudgeAgent`), we ran a continuous **`~$80 USD` autonomous batch (`tasks 392–731` on Dec 30–31)** that scaled our verified repository bank to **`226` live-verified GCP tasks** (`196` in private `game01` + `30` in public `game01`/`game02`):

| `$80` Production Batch Metric (`Tasks 392–731`) | Result | Engineering Takeaway |
| :--- | :--- | :--- |
| **End-to-End Live Pass Rate** | **`104 / 111` (`93.7%`)** | Up from `52.6%` zero-shot baseline and `80.0%` mid-scale sweep; only `7` candidates failed across 48 hours of unattended execution |
| **All-In Cost per Verified Task** | **`~$0.77 / task`** (`~$80 / 104`) | Includes all 6 ADK agent turns, multi-turn `Fixer` retries, 3-mode live `pytest`, and the `6.3%` rejected candidates |
| **Archetype Balance (`CurriculumPlanner`)** | **`35 debug` · `35 modify` · `34 create`** | Near-exact `1 : 1 : 1` distribution (`33.7% / 33.7% / 32.7%`) across all 104 tasks |
| **18-Domain Coverage Expansion** | **`dns` (`10`), `cloudbuild` (`8`), `compute` (`7`)** | Plus `iam` (`36`), `vpc` (`18`), `run` (`17`), `pubsub` (`17`), `bigquery` (`12`), `storage` (`11`), `workflows` (`8`), `secretmanager` (`8`) |
| **#1 Remaining Failure Mode (`4 / 7` fails)** | **Cloud Run Direct VPC Egress subnet lock** | Tasks `429`, `499`, `532`, and `574` passed `test_01`–`test_05` (`4 passed`) and failed **only** in `test_06_cleanup.py` (`HTTP 400: subnetwork is already being used`) because GCP holds serverless VPC egress IP locks for ~1–3 min after service deletion |

> **Why this design? (Turning Curriculum Maintenance into Automated CI/CD Catch-Up & Private Exam Banks):** At **`$0.26–$0.77` per live-verified task** (`93.7%` pass rate) and **`$0.12` per oral question**, maintaining a 200+ lab curriculum stops being a multi-week manual chore. Whenever Google Cloud updates Terraform providers, changes IAM defaults, launches new features, or retires Vertex AI models (like `gemini-2.5-flash`), **CI/CD can automatically sweep existing tasks against live GCP + official Developer Knowledge MCP docs, catch drifted or broken labs, and autonomously regenerate fresh replacements to catch up**—while instructors can mint a brand-new, private 50-task cohort bank off GitHub for `~$13–$16` each semester so exams never go stale or leak across cohorts.

### End-to-End Economics for a 100-Student Course (Task Generation + Oral Question Bank + Runtime)
Combining the **6-agent hands-on task generator** (Parts 3–5), the **4-agent oral question bank generator** (Part 7), and the **serverless game & hybrid voice runtime** (Parts 1, 2 & 6):

| Cost Pillar | Unit Cost | Full Curriculum / Cohort Total | Notes |
| :--- | ---: | ---: | :--- |
| **1. Hands-On Terraform Lab Generation (`Parts 3–5`)** | **`$0.2588` zero-shot** (`~$0.37–$0.77` all-in w/ retries) | **`~$13–$16`** for 50 tasks (`~$80` for 104 tasks / 226-task bank) | 6 ADK agents + 16 files + 3-mode live `pytest` (`full`, `skip`, `wrong`) |
| **2. Trilingual Oral Question Bank Generation (`Part 7`)** | **`~$0.120 / question`** (`~46.4K` tokens, `100%` 1-cycle pass) | **`~$3.84–$4.20` one-time** (`35` GCP services) | 4 ADK agents (`Miner` → `DocsRubricAuthor` + MCP + 21 Skills → `Localizer` → `CalibrationCritic`) |
| **3. Live Oral Defense & Concept Grading Runtime (`Part 6`)** | **`~$0.000044 / call`** (`0` output tokens, `$0.10/1M` input) | **`~$0.09 / month`** (`2,000` spoken attempts) | **100% server-side** Vertex AI Decisions API **`gemini-decision-2`** + `gemini-3.1-flash-lite` Preview failover, live Cloud Billing Catalog API 24h cached pricing, SHA-256 voice audio hash anti-sharing (`409 Conflict`), and `$0.05/day` per-student spend circuit breaker |
| **4. Live Terraform Grader & Campus Runtime (`Part 2`)** | **`~$0.007–$0.010 / lab run`** (`$0.00` idle compute) | **`~$15.15 / month`** w/ Free Tier (`~$21.31` PAYG) | **100 active students (`~$0.15 / student / mo`)** — full breakdown in [`docs/RUNNING_COST_100_STUDENTS.md`](https://github.com/wongcyrus/hkiit-cloud-guardians/blob/main/docs/RUNNING_COST_100_STUDENTS.md) |

***

## Try It Yourself (Repositories)
- **Game & Grader Repo**: [`wongcyrus/hkiit-cloud-guardians`](https://github.com/wongcyrus/hkiit-cloud-guardians)
- **Generator & ADK Agents**: [`wongcyrus/gcp-game-rule-builder`](https://github.com/wongcyrus/gcp-game-rule-builder)
- **Sample Grader Runtime & Tasks**: [`wongcyrus/gcp-game-rule-sample`](https://github.com/wongcyrus/gcp-game-rule-sample)
- **Part 5 `$0.26` Cycle & `$80` Scale-Up Video**: [Watch on YouTube (`lpd23woN9Go`)](https://youtu.be/lpd23woN9Go)
- **Part 4 Google ADK Architecture Video**: [Watch on YouTube (`jomz9n-c4Xw`)](https://youtu.be/jomz9n-c4Xw)
- **Official Master Promotion Video (`4:00`)**: [Watch on YouTube (`Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)

#gde #GoogleDeveloperExperts
