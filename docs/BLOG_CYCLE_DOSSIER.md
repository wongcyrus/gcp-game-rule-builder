# Tech Blog Dossier: One Complete 4-Loop Cycle (`164_uptime_check_create`)

This dossier captures the exact inputs, prompts, tool calls, outputs, verification logs, and live Vertex AI cost telemetry for one complete zero-shot (`0` Fixer retries) cycle of **`gcp-game-rule-builder`**: task **`164_uptime_check_create`** (*Cloud Monitoring Synthetic HTTP Uptime Check*).

---

## 1. Cycle Telemetry Summary (`usage_trace.json` + `metadata.json`)

- **Run ID**: `20261227T024241Z-f84df0df`
- **Project A (Vertex AI Generator)**: `<AI_PROJECT_ID>` (`global`, embedding `us-central1`)
- **Project B (Target Sandbox via Cross-Project IAM)**: `<SANDBOX_PROJECT_ID>` (`us-central1`)
- **Total Spend**: **`$0.25878`** (`317,304` total tokens, `236,020` cache-read tokens, `13` cycles, `0` Fixer retries)

| Loop / Role | Model | Calls | Input (Uncached) | Cache Read | Output (+Thoughts) | Estimated USD |
|---|---|---:|---:|---:|---:|---:|
| **Loop 1 — Idea** | `gemini-3.8-flash` | 1 | 4,078 | 0 | 4,000 *(3,394 thoughts)* | `$0.036117` |
| **Loop 1 — Embedder** | `gemini-embedding-001` | 2 | 282 | 0 | 0 | `$0.000042` |
| **Loop 2 — Generator** | `gemini-4-hydrogen` | 1 | 51,215 | 236,020 | 16,015 *(9,515 thoughts)* | `$0.205668` |
| **Loop 3 — Reviewer** | `gemini-4-hydrogen` | 1 | 4,292 | 0 | 1,402 *(1,200 thoughts)* | `$0.016953` |
| **Total** | — | **5** | **59,867** | **236,020** | **21,417** | **`$0.258780`** |

- **Measured JUnit Player Wait-Time Estimates (`metadata.json`)**:
  - `setup_seconds_estimate`: **`12s`** (`google_project_service` enabling `monitoring.googleapis.com`)
  - `check_seconds_estimate`: **`1s`**
  - `check_fail_seconds_estimate`: **`73s`** (`retry_on_gcp_propagation` polling during `skip_answer`)
  - `cleanup_seconds_estimate`: **`15s`**

---

## 2. Loop 1 — Idea Generation & Semantic Deduplication

### System Prompt (`agents/gcp_task_idea_agent.py` — `IDEA_AGENT_INSTRUCTIONS`)
- Instructs `GcpTaskIdeaAgent` (`gemini-3.8-flash`, `temperature=0.5`, `max_output_tokens=8192`, `output_schema=GcpTaskConcept`) to propose a specific 3–6 word GCP hands-on scenario with 3 difficulty variations (`BEGINNER`, `INTERMEDIATE`, `ADVANCED`) using one of the 3 stateful archetypes (`create`, `modify`, `debug`).
- Injects `format_concise_policy_prompt()` (single-project reuse rules: no authoritative `google_project_iam_policy`/`binding`, no KMS keyrings, `google_project_service` in `setup.tf` with `disable_on_destroy = false`, named Firestore DBs with `deletion_policy = "DELETE"`).

### User Prompt & Archetype Steering (`workflow/idea_generator.py`)
- Injects:
  - Current covered services & underrepresented `CURRICULUM_SERVICES` (steering toward `monitoring`, `iam`, `storage`, etc.)
  - Existing & failed concepts from `task_ideas_memory.json`
  - Archetype balance enforcement (`create` / `modify` / `debug`)

### Output (`GcpTaskConcept` → Selected Variation)
- **Selected Task ID**: `164_uptime_check_create` (`BEGINNER`, `create`, `estimated_minutes=10`, `marks=20`)
- **Deduplication (`agents/task_dedup.py`)**: Checked exact title, Jaccard token overlap (`< 0.65`), and `gemini-embedding-001` cosine similarity (`< 0.85`) against all existing concepts → **Novelty PASSED**.

---

## 3. Loop 2 — Authoring (`Generator`) & `$0` Local Self-Check

### System Prompt (`agents/gcp_task_generator_agent.py` — `get_generator_instructions()`)
- Enforces **full `write_file` only** (never `edit_file`), a **pre-write research cap** (`max_pre_write_research_calls=18`, `max_tool_calls=75`), and `@tool validate_tf_local` + `@tool validate_task_local` before finishing.
- Attaches `AdkToolGuardMiddleware` (`before_tool_callback` / `after_tool_callback` / `after_model_callback`), Lean MCP (`Filesystem MCP` + `Google Developer Knowledge MCP`), and native ADK `SkillToolset` (`21` skills including `gcp-game-tf`, `gcp-game-vpc`, `google-cicd-terraform`, `terraform-style-guide`).
- Injects `TaskLessonsMemory` (`task_lessons.json`, 10 pinned baseline rules + distilled cross-run pitfalls).

### Generated Artifacts (`tests/sample/164_uptime_check_create/`)

#### `session.json` (Jinja2 `StrictUndefined` + Lowercase Dual Entropy)
```json
{
  "stack_name": "gcp-game-{{random_name()}}-stk-{{random_number(100,999)}}",
  "answer_stack_name": "gcp-game-{{random_name()}}-ans-{{random_number(100,999)}}",
  "task_type": "create",
  "uptime_check_name": "gcp-game-{{random_name()}}-upt-{{random_number(100,999)}}"
}
```

#### `setup.tf` (Per-Task API Enablement — Safe on Reused Projects)
```hcl
variable "project_id" {}
variable "gcp_region" {}

provider "google" {
  project = var.project_id
  region  = var.gcp_region
}

resource "google_project_service" "monitoring" {
  project                    = var.project_id
  service                    = "monitoring.googleapis.com"
  disable_on_destroy         = false
  disable_dependent_services = false
}
```

#### `answer.tf` (Calibration Solution)
```hcl
resource "google_monitoring_uptime_check_config" "main" {
  project      = var.project_id
  display_name = "{{uptime_check_name}}"
  timeout      = "10s"
  period       = "60s"

  http_check {
    path           = "/"
    port           = 443
    use_ssl        = true
    validate_ssl   = true
    request_method = "GET"

    accepted_response_status_codes {
      status_class = "STATUS_CLASS_2XX"
    }
  }

  monitored_resource {
    type = "uptime_url"
    labels = {
      project_id = var.project_id
      host       = "example.com"
    }
  }

  content_matchers {
    content = "Example Domain"
    matcher = "CONTAINS_STRING"
  }

  depends_on = [google_project_service.monitoring]
}
```

#### `wrong_answer.tf` (Mandatory Near-Miss Negative Fixture)
Changes `period` from `"60s"` → `"300s"`, `timeout` from `"10s"` → `"30s"`, `validate_ssl` → `false`, and omits `content_matchers` so `test_03_answer.py` deploys cleanly while `test_05_check.py` **must fail**.

#### `challenge.md` (100% Marks Brief — No Spoilers)
States `{{project_id}}`, `{{uptime_check_name}}`, target `example.com/` over HTTPS (`443`, `GET`, SSL validation, `2xx`), `60s` period, `10s` timeout, and `CONTAINS_STRING` `"Example Domain"` without Console click paths.

#### `instruction.md` (-50% Marks Detailed Guide — Google Cloud Console Only)
3-section Console guide (`## Overview`, `## Step-by-Step Guide (Google Cloud Console)`, `## Verify Before Submitting`) with **0** copy-paste `gcloud` CLI commands and **0** Terraform mandates.

#### `test_05_check.py` (Pure `google-cloud-monitoring` SDK Verification)
Uses `monitoring_v3.UptimeCheckServiceClient(credentials=creds)` wrapped in `retry_on_gcp_propagation(..., retry_assertions=True)` to verify `display_name`, `period == 60s`, `timeout == 10s`, `uptime_url` labels, `use_ssl`, `validate_ssl`, `port == 443`, `GET`, `2xx` status class, and `CONTAINS_STRING` `"Example Domain"`.

#### `test_06_cleanup.py` (3-Stage Terraform-First + SDK Fallback)
Calls `destroy_task_infra(json_input)` first, then idempotently deletes any student-created `uptime_check_config` matching `{{uptime_check_name}}` via `UptimeCheckServiceClient.delete_uptime_check_config` (catching `NotFound`).

---

## 4. Loop 3 — `$0` Static Gate & Isolated Fairness Review

### Static Gate (`agents/gcp_task_validator.py`)
- Verified all 13 files + `session.json` `StrictUndefined` rendering + Python AST + multi-region `terraform validate` (`us-central1`, `us-east1`, `us-west1`, `europe-west1`) + `gcp_policy.py` → **PASSED (`$0`)**.

### Isolated Fairness Reviewer (`agents/gcp_task_reviewer_agent.py`)
- **System Prompt (`REVIEWER_INSTRUCTIONS`)**: Read-only agent (`tools=[]`, `output_schema=TaskFairnessReview`, `after_model_callback` costing) inspecting `session.json`, `challenge.md`, `instruction.md`, `setup.tf`, `answer.tf`, `test_05_check.py`, and `test_06_cleanup.py` as untrusted data.
- **Output (`fairness_review_attempt1.txt`)**:
```json
{
  "passed": true,
  "failure_stage": "none",
  "issues": [],
  "untested_requirements": [],
  "undocumented_assertions": [],
  "student_solvable_via_console": true,
  "summary": "Task 164_uptime_check_create is well-aligned and student-fair. challenge.md and instruction.md state all required properties and {{uptime_check_name}}/{{project_id}} variables; instruction.md provides a clear 3-section Google Cloud Console guide without CLI or Terraform leaks; session.json uses lowercase dual-entropy naming; test_05_check.py accurately verifies every core requirement with graceful handling of default accepted_response_status_codes; and test_06_cleanup.py implements an idempotent 3-stage Terraform-first SDK cleanup."
}
```

---

## 5. Loop 4 — 3-Mode Live Verification on `<SANDBOX_PROJECT_ID>`

1. **`full_answer` (`pytest_attempt1.txt`)**:
   `test_01_setup` PASSED → `test_02_ready` PASSED → `test_03_answer` PASSED → `test_05_check` PASSED → `test_06_cleanup` PASSED (**`5 passed in 40.66s`**).
2. **`skip_answer` (`SKIP_ANSWER_TESTS=True`, `skip_answer_attempt1.txt`)**:
   `test_01_setup` PASSED → `test_02_ready` PASSED → `test_03_answer` SKIPPED → `test_05_check` FAILED (`Expected exactly 1 uptime check..., found 0`) → `test_06_cleanup` PASSED (**`1 failed, 3 passed, 1 skipped in 93.32s`**).
3. **`wrong_answer` (`ANSWER_TEMPLATE_FILE=wrong_answer.tf`, `wrong_answer_attempt1.txt`)**:
   `test_01_setup` PASSED → `test_02_ready` PASSED → `test_03_answer` PASSED → `test_05_check` FAILED (`Expected polling period of 60 seconds (1 minute), got 300.0s`) → `test_06_cleanup` PASSED (**`1 failed, 4 passed in 111.73s`**).
4. **Gate 1 `metadata.json`**: Written with `live_pytest_junit` provenance and validated (`0` Fixer retries).

---

## 6. ADK `SkillToolset` + Zero-Terraform-MCP Live Validation Runs

- **`182_gcs_cors_modify` (`$0.313 USD`, `6` calls)**: Invoked live ADK `load_skill('google-cloud-storage-basics')` and `load_skill('gcp-game-tf')` via `SkillToolset` (`SkillDiscoveryMode.LAZY`) and passed full 3-mode live `pytest` JUnit verification.
- **`185_workflows_parallel_modify` (`$0.306 USD`, `0` Terraform MCP / Docker calls)**: Passed full 3-mode live `pytest` JUnit verification inside a capped `$1.00` budget run (with Iteration 2 cleanly stopping and rolling back at the budget cap).
