---
title: "Part 3: One Complete $0.26 Cycle End-to-End — Real Prompts, 16 Output Artifacts & 19/19 Live Benchmarks"
published: false
description: "Complete trace of task 164_uptime_check_create ($0.258780, zero Fixer retries): system prompts, all 16 generated files, 3-mode pytest outputs, and $10 vs $2 benchmark results."
tags: gcp, terraform, testing, aiagents
series: "Building an Autonomous GCP Learning Exercise Generator with Google ADK"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_part3_gde.jpg
---

> **Series Overview**:
> - **Part 1**: Architecture, why every design choice exists, fresh ADK session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 2**: Inside Google ADK — `BaseAgent` multi-agent graph streaming, `after_model_callback` FinOps, MCP offloading, and our engineering bug-fix chronicle.
> - **Part 3 (this post)**: One complete `$0.26` cycle end-to-end — real prompts, all 16 generated output files (`164_uptime_check_create`), and `19/19` live benchmarks.

---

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
- **Model Config**: `gemini-3.8-flash`, `temperature=0.5`, `max_output_tokens=8192`, `output_schema=GcpTaskConcept`.
- **User Prompt Steering (`workflow/idea_generator.py`)**: Injects covered services, underrepresented `CURRICULUM_SERVICES` (`monitoring`, `iam`, `storage`), `task_ideas_memory.json`, and archetype balance (`create` / `modify` / `debug`).
- **Selected Output**: `164_uptime_check_create` (`BEGINNER`, `create`, `10 min`, `20 marks`), verified novel by `gemini-embedding-001` (`cosine < 0.85`).

---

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

---

## 3. Loop 3 & Loop 4: Fairness Review + 3-Mode Live `pytest` + Token Breakdown

**Isolated `TaskFairnessReviewerAgent` (`tools=[]`, `output_schema=TaskFairnessReview`)**:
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

**3-Mode Live `pytest` on `gcp-game-sandbox-2026`**:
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

---

## 4. Intermediate Output Proof: How Loops Catch & Fix Real Defects

Zero-shot runs are great, but the real power of Loop Engineering shows up when an intermediate gate catches a subtle defect and `GcpTaskFixerAgent` repairs it automatically. Here are two real `attempt1 → attempt2` traces from our sweeps:

### Example A — Loop 3 (`TaskFairnessReviewerAgent`) Catching Nonexistent Console UI (`158_cloud_tasks_target_routing_debug`)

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

---

## 5. Benchmark Results: `$10` Sweep vs. `$2` Post-Fix Trace

1. **Initial `$10` Generation Sweep**:
   - **19 / 19 tasks passed** (`101`–`155`) for **$8.80 total**.
   - **Independent 2-Mode Sweep (`scripts/run_task_sweep.py`)**: **19 / 19 (100%)** passed both `with_answer` and `skip_answer` in `3,643.2s`.
2. **Post-Fix `$2` Trace Run (`158`–`170`)**:
   - **5 / 5 tasks passed** (`100%`).
   - **Zero-shot pass rate** jumped from **52.6% → 80.0%** (`+27.4 pp`).
   - **Average cost per passing task** dropped from **$0.3994 → $0.3681/task** (even with Reviewer's `$0.0305/task` now accurately billed).

---

## Try It Yourself (Repositories)
- **Generator & ADK Agents**: [`wongcyrus/gcp-game-rule-builder`](https://github.com/wongcyrus/gcp-game-rule-builder)
- **Sample Grader Runtime & Tasks**: [`wongcyrus/gcp-game-rule-sample`](https://github.com/wongcyrus/gcp-game-rule-sample)
- **Live ADK Web UI Demo**: [YouTube (`n1mRNGnTh4w`)](https://youtu.be/n1mRNGnTh4w)

#gde #GoogleDeveloperExperts
