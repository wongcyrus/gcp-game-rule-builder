---
name: gcp-game-tf
description: >-
  Authoring contract and precedence rules for GCP Game Rule Builder Terraform
  templates (setup.tf, answer.tf, wrong_answer.tf), session.json, and
  Terraform-first google-cloud-* test_06_cleanup.py scripts. Activate BEFORE
  writing or fixing any Terraform template or task file.
metadata:
  version: "1"
---

# GCP Game Terraform Authoring Playbook

## 1. Mandatory Game-Rule Precedence (Single-Project Reuse Safety)

All tasks share a single reused GCP sandbox project (Project B). **Always follow these rules:**

1. **NO `lifecycle { prevent_destroy = true }`**: Every test must tear down to zero leftovers; `prevent_destroy` blocks `terraform destroy` and leaks resources.
2. **Required Provider & Variables Block**: Every non-empty `.tf` file MUST declare `variable "project_id" {}` and `variable "gcp_region" {}` and configure `provider "google" { project = var.project_id; region = var.gcp_region }`. NEVER hardcode a project ID, project number, region, or zone.
3. **Per-Task API Enablement & Banned Authoritative/Irreversible Resources**:
   - Use `google_project_service` in `setup.tf` (including for `create` tasks) to enable each required GCP API for the task on fresh student projects, ALWAYS setting `disable_on_destroy = false` (and `disable_dependent_services = false`) so `terraform destroy` never disables APIs on a reused project.
   - NEVER use `google_project_services` (authoritative), `google_project_iam_policy`, or `google_project_iam_binding` (authoritative IAM overwrites wipe sibling bindings). Use `google_service_account`, `google_project_iam_custom_role`, `google_project_iam_member`, or resource-level `*_iam_member`.
   - NEVER use `google_kms_key_ring` or `google_kms_crypto_key` (KMS resources cannot be deleted in GCP).
   - NEVER set `retention_policy { is_locked = true }` on `google_storage_bucket`.
4. **Mandatory Teardown Flags**:
   - `google_storage_bucket`: ALWAYS set `force_destroy = true`.
   - `google_bigquery_dataset`: ALWAYS set `delete_contents_on_destroy = true`.
   - `google_sql_database_instance`: ALWAYS set `deletion_protection = false` (ADVANCED tasks only).
   - `google_compute_instance`: ALWAYS set `allow_stopping_for_update = true`.
   - `google_compute_network`: ALWAYS set `auto_create_subnetworks = false` (NEVER mutate the `default` VPC).
   - `google_firestore_database`: ALWAYS use a randomized named database (`name = "{{database_id}}"`, NEVER `name = "(default)"`) and `deletion_policy = "DELETE"` (NEVER `"ABANDON"`), and set `skip_wait = true` on `google_firestore_field` so TTL/index creation does not block 10+ min.
5. **Explicit `session.json` `{{var}}` Resource Names**: ALWAYS bind resource names (`name`, `bucket`, `topic`, `subscription`, `secret_id`, `account_id`, etc.) to `{{var}}` from `session.json`.
6. **Intentional Misconfigurations**: `setup.tf` (in `modify`/`debug` tasks) and `wrong_answer.tf` (in all tasks) intentionally deploy broken/insecure configs that `test_05_check.py` rejects.

## 2. Three-Template Archetypes (`setup` -> `answer` / `wrong_answer`)

| Archetype | `session.json` flags | `setup.tf` | `answer.tf` | `wrong_answer.tf` |
|---|---|---|---|---|
| `create` | omit `answer_mode` | `google_project_service` API enablement only (`disable_on_destroy = false`), no solution resources | Creates target resources | Valid deployable TF with same names + wrong property |
| `modify` | `"answer_mode": "update_setup"`, `"task_type": "modify"` | Pre-creates misconfigured resource(s) | Updates the same resources in-place | Updates with a different wrong property |
| `debug` | `"answer_mode": "update_setup"`, `"task_type": "debug"` | Pre-creates broken integration/rule | Fixes integration/rule in-place | Valid TF leaving a distinct fault so `test_05` fails |

- When `"answer_mode": "update_setup"` is set, preserve Terraform resource addresses (e.g. `google_pubsub_subscription.main`) and immutable attributes between `setup.tf`, `answer.tf`, and `wrong_answer.tf` so `terraform apply` updates in-place cleanly in the shared state directory.

## 3. `session.json` (`jinja2.StrictUndefined`) & Lowercase Naming Rules

Only these symbols exist when `session.json` renders: `random_name()`, `random_number(low, high)`, `student_id()`, `base64_encode(text)`, `project_id`, `gcp_region`, `lab_sa_email`.

- **NEVER** reference another `session.json` key or self-reference GCP-generated IDs inside `session.json`.
- Combine `{{random_name()}}` AND numeric entropy `{{random_number(100,999)}}` on every physical name, using **lowercase `[a-z0-9-]` only**:
  ```json
  {
    "bucket_name": "gcp-game-{{random_name()}}-bkt-{{random_number(100,999)}}",
    "topic_name": "gcp-game-{{random_name()}}-top-{{random_number(100,999)}}"
  }
  ```
- **Service Account `account_id` length**: `google_service_account.account_id` MUST be **6–30 characters** (`[a-z][a-z0-9-]{4,28}[a-z0-9]`). Keep prefix short (e.g. `sa-{{random_name()[:12]}}-{{random_number(100,999)}}`).

## 4. `google-cloud-*` SDK Tests & 3-Stage Terraform-First `test_06_cleanup.py`

- **NEVER** shell out to `gcloud` or `terraform` directly in `test_04_challenge.py`, `test_05_check.py`, or `test_06_cleanup.py`. Use `google-cloud-*` Python SDKs with `credentials=json_input.get("credentials")` (or `google.auth` helper) and `project=json_input["project_id"]`.
- **NEVER** include `if __name__ == "__main__":` blocks in test files.
- Account for GCP IAM propagation (10–60s) using `retry_on_gcp_propagation()` from `helper.gcp_tf_helper` when asserting newly granted IAM/Cloud Run/Eventarc state.
- Clean up in strict 3-stage Terraform-first order:
  ```python
  from helper.gcp_tf_helper import destroy_task_infra

  def test_cleanup(json_input):
      # 1. Pre-destroy: cancel active executions / clear non-TF runtime state if needed
      # 2. Primary: destroy Terraform-managed state dirs first
      destroy_task_infra(json_input)
      # 3. Post-destroy: delete unmanaged side-effect resources (e.g. gcf-v2-sources-* buckets,
      #    Cloud Logging sinks/entries if created, and for empty-setup `create` tasks,
      #    idempotently delete student-created resources via google-cloud-* SDKs ignoring NotFound).
  ```
- In student-facing `challenge.md` (brief, no spoilers) and `instruction.md` (3 sections: `## Diagnosis`/`## Overview`, `## Step-by-Step Guide (Google Cloud Console)`, `## Verify Before Submitting`), **NEVER** include copy-paste `gcloud ...` CLI commands, Terraform code (unless the task teaches Terraform), or internal harness filenames.
