# Changelog — `gcp-game-rule-builder`

All notable architecture decisions, live-run discoveries, bug fixes, and benchmarks for porting `aws-game-rule-builder` to Google Cloud (**Google ADK + Vertex AI Gemini + Terraform + Native ADK `SkillToolset` + Lean MCP**) are documented here.

---

## [2026-12-31] — 3-Agent Loop 1 Scale-Up: `GcpCurriculumPlannerAgent` + `GcpTaskNoveltyJudgeAgent` (160+ Tasks)

### Why We Upgraded Loop 1 at 145–160 Tasks
1. **Embedding Cone Saturation (`cosine_threshold=0.85`)**: At 147 cached `gemini-embedding-001` vectors, `205` genuinely distinct same-service pairs scored `>= 0.85` (median nearest-neighbor `0.873`, `p90 = 0.903`, `0` pairs `>= 0.92`). Hard-rejecting at `0.85` caused **44% of iterations to fail after 6 attempts** and inflated cost to `~$1.55/task`.
2. **Cloud Run Direct VPC Egress Cleanup Trap**: Tasks `499`, `532`, and `574` all failed `test_06_cleanup.py` with `400 resourceInUseByAnotherResource` because Google-managed `serverless-ipv4-cloudrun-*` IP addresses lock the subnetwork for ~20 minutes after service deletion.
3. **49 KB Flat Avoid-List Prompt Bloat & Single-Service Silos**: Dumping all 160 full task summaries (`49,157` chars / `~12,300` input tokens) into every `GcpTaskIdeaAgent` call drove `~9,500` thinking tokens (`$0.073–$0.228`/call) and drifted into single-attribute tweaks on 15 crowded services while `cloudfunctions` sat at `0` tasks and pre-enabled `compute`/`cloudbuild` + private `dns` were excluded from `CURRICULUM_SERVICES`.

### Added & Changed
- **Update 1 — Hybrid ADK `GcpTaskNoveltyJudgeAgent` (`adb0d26`, `4a79400`, `672db6d`)**:
  - Added `agents/gcp_task_novelty_judge_agent.py` (`NoveltyJudgment` structured output: `is_novel`, `is_feasible`, `overlapping_concept`, `reason`, `pivot_suggestion`) on `gemini-3.8-flash` (`temperature=0.1`, `tools=[]`, `include_contents="none"`).
  - Upgraded `agents/task_dedup.py` (`evaluate_concept_novelty`) with **2-stage gray-zone retrieval**: `< 0.85` auto-accept (`$0`), `0.85 ≤ cosine < 0.96` → retrieve top-3 nearest existing tasks (services, `tf_resource_types`, objective) → `GcpTaskNoveltyJudgeAgent`, `≥ 0.96` auto-reject (`$0`), with deterministic `0.92` fallback if judge output validation fails.
  - Added Direct VPC Egress / Serverless VPC Access to `_UNFEASIBLE_GCP_IDEA_RE` and tightened `_TOPIC_SYNONYMS` + `_candidate_primary_blob()` to eliminate false-positive repeated-service rejections.
- **Update 2 — Batch `GcpCurriculumPlannerAgent` + Compact Service-Scoped Idea Prompts (`9562aac`)**:
  - Added `agents/gcp_curriculum_planner_agent.py` (`CurriculumSlot`, `CurriculumPlan`) running once per 5 iterations to plan **5 non-overlapping slots** with balanced `create`/`modify`/`debug` archetypes and **≥2 cross-service integrations** per batch.
  - Expanded `CURRICULUM_SERVICES` (`agents/task_dedup.py`) with fast, single-project-safe domains **`compute`** (Cloud Armor `google_compute_security_policy`, health checks, URL maps), **`dns`** (private VPC `google_dns_managed_zone` / `google_dns_policy`), and **`cloudbuild`** (`google_cloudbuild_trigger`), retiring the dead `cloudfunctions` (`0`-task) slot.
  - Replaced the 49 KB avoid-list dump in `workflow/idea_generator.py` with `_format_scoped_avoid_section()` (full detail only for the assigned slot's service(s) + compact title-only index for all other concepts) and exact `_next_available_task_num()` ID steering.
  - Wired all **6 ADK `sub_agents`** (`CurriculumPlanner`, `Idea`, `NoveltyJudge`, `Generator`, `Reviewer`, `Fixer`) into `workflow/runner.py`, `agents/config.py` (`ENABLE_CURRICULUM_PLANNER`, `ENABLE_NOVELTY_JUDGE`), `.env.example`, and `adk_app/gcp_rule_builder/agent.py`.
- **Pure Google ADK Cleanup & `branch` Isolation (`077fa4e`, `2123aed`, `agents/adk_runtime.py`, `workflow.py`, `90` unit tests)**:
  - Removed **all** `object.__setattr__` Pydantic bypasses across all 6 `LlmAgent` factories (`get_agent_guard` reads the bound `AdkToolGuardMiddleware` from official ADK callbacks; `get_agent_skill_names` reads native `SkillToolset.skills`).
  - Replaced 5× duplicated runner loops and `ThreadPoolExecutor` sync-async bridging with one canonical `invoke_adk_agent()` reading `session.state[output_key]` + native `async def review_task_fairness_async()`.
  - Fixed shared-`parent_ctx` cross-agent prompt bleed and async-queue dropped tool responses via official ADK `branch` segregation (`Event(author="user", branch=sub_branch)`) + synchronized `ack = asyncio.Event()` lockstep event yielding in `workflow/runner.py` and `adk_app/gcp_rule_builder/agent.py`.
  - Deleted legacy module global `_last_saved_concept` (`agents/gcp_task_idea_agent.py`), persisted `planned_slots` & `recent_run_services` in ADK `ctx.session.state`, and unified CLI `workflow.py` onto `run_workflow_via_adk_runner()` (`BaseAgent` + `Runner` + `InMemorySessionService`).
  - Locked with permanent static & multi-turn isolation guards in `unit_tests/test_adk_purity.py` (`90/90` PASS) + live Vertex AI verification (`0` dropped function calls).
- **Unit Tests & Live Verification (`90` unit tests passing)**:
  - `NoveltyJudgeAgent` live audit: Approved `613_cloud_tasks_oidc_create` (`cosine=0.90`, `$0.012` judge cost — verified distinct `http_target.oidc_token` vs `158`/`514`/`529`/`610`; passed live GCP pytest for `$0.36`), rejected duplicate `'Cloud Scheduler PubSub Target Attributes'` (`$0.008` judge cost) and pivoted cleanly to brand-new `616_regional_secret_residency_debug` (passed live GCP pytest).
  - `CurriculumPlannerAgent` + compact `IdeaAgent` live run: Planned 5 diverse slots in 23s (`$0.032` total / `$0.006`/task amortized: `dns+vpc`, `cloudbuild+pubsub`, `compute` Cloud Armor, `scheduler+run`, `secretmanager` CEL); `619_dns_query_logging_basic` passed live GCP pytest with `IdeaAgent` dropping from `13,423 in / 10,156 out` (`$0.073–$0.228`) to **`4,705 in / 1,508 out` (`$0.018` — `4×–12×` cheaper)**.

---

## [2026-12-28] — Native ADK `SkillToolset`, Official `google/skills` + `terraform-style-guide`, & Lean MCP (Zero Terraform MCP)

### Added & Changed
- **Native Google ADK `SkillToolset` (`google-adk 2.17.1`, `agents/skill_loader.py`)**: Replaced custom skill function tools with native `SkillToolset(skills=..., discovery_mode=SkillDiscoveryMode.LAZY, tool_filter=["list_skills", "load_skill", "load_skill_resource"])` (explicitly excluding `run_skill_script`), tag-based dynamic skill routing (`select_skills_for_tags`), and `gcp-game-tf` Console-only / single-file precedence.
- **Official Skills Sync (`scripts/sync_google_skills.py`)**: Added stdlib syncer fetching `18` curated official Google Cloud skills (`github.com/google/skills`) + official HashiCorp `terraform-style-guide` (`github.com/hashicorp/agent-skills`) into gitignored `.gcp-skills/` (`21` total skills with `gcp-game-tf` & `gcp-game-vpc`), validating every synced directory with `load_skill_from_dir()`.
- **Removed HashiCorp Terraform MCP (`agents/mcp_tools.py`, `agents/config.py`, `agents/logging_middleware.py`)**: Removed `ENABLE_TERRAFORM_MCP`, `TERRAFORM_MCP_COMMAND`, `create_terraform_mcp_toolset`, and `resolveProviderDocID` / `getProviderDocs` / `search_modules` / `get_module_details`; Lean MCP now runs `Filesystem MCP` + `Google Developer Knowledge MCP` with zero Docker dependency.
- **Defense-in-Depth Middleware (`agents/logging_middleware.py`)**: Explicitly blocks `run_skill_script` in `before_tool_callback`.
- **Unit Tests & Live Verification (`71` unit tests)**:
  - `182_gcs_cors_modify`: `$0.313 USD`, `6` calls, live ADK `load_skill('google-cloud-storage-basics')` + `load_skill('gcp-game-tf')`, full live `pytest` JUnit pass.
  - `185_workflows_parallel_modify`: `$0.306 USD`, `0` Terraform MCP / Docker calls, full live `pytest` JUnit pass inside a capped `$1.00` budget run.

---

## [2026-12-27] — ADK Web UI Multi-Agent Graph & Tech Blog Draft

### Added
- **Multi-Agent ADK Web UI Graph (`adk_app/gcp_rule_builder/agent.py`)**: Declared 4 sub-agents (`idea_agent`, `generator_agent`, `reviewer_agent`, `fixer_agent`) with per-role `author` attribution and `EventActions(state_delta=...)` so ADK Web UI renders live agent-to-agent state transitions (captured on `173_vpc_flow_logs_create` in `recording_5.mp4` and `recording_6.mp4`).
- **Documentation & Blog Draft (`docs/BLOG_DEVTO_GCP_PORT.md`, `docs/BLOG_CYCLE_DOSSIER.md`, `README.md`)**: Drafted the Dev.to-compatible Markdown post covering the AWS-to-GCP port, `after_model_callback` costing, `$10` vs. `$2` benchmarks, and YouTube demo placeholder.

---

## [2026-12-27] — ADK `after_model_callback` Costing, Developer Knowledge MCP Fix, Day-1 Terraform Bootstrap & `$2` Trace Benchmark

### Live Benchmark: `$10` Sweep (19 Tasks) vs. `$2` Trace Run (5 Tasks)
- **Zero-shot pass rate (`0` Fixer retries)**: Improved from **`52.6%` (`10/19`)** → **`80.0%` (`4/5`)** (`+27.4 pp`).
- **Average cost per passing task**: Dropped from **`$0.3994/task`** (with Reviewer unbilled) → **`$0.3681/task`** (including `$0.0305/task` for the newly billed Reviewer; `$0.3376/task` excluding Reviewer, **`-15.5%`**).
- **Independent 19-Task 2-Mode Verification (`scripts/run_task_sweep.py`)**: All **19 / 19** generated tasks (`101`–`155`) passed both `with_answer` (`full_answer`) and `skip_answer` (`SKIP_ANSWER_TESTS=True`) live on Project B (`<SANDBOX_PROJECT_ID>`) (**100% pass rate** in `3,643.2s`, saved to `reports/sweep_statistics.json` and `reports/sweep_statistics.md`).

### Fixed & Added
- **Native ADK `after_model_callback` Lifecycle Logging & Lossless Reviewer Costing (`agents/logging_middleware.py`, `agents/gcp_task_*_agent.py`, `workflow/telemetry.py`, `workflow/runner.py`, `workflow/idea_generator.py`)**:
  - Discovered in the `$10` sweep logs that `Reviewer` showed `calls: 1–2` with `$0.0000` cost because `_run_adk_reviewer_async()` returned a plain `dict` (`{"events": events}`) that `extract_detailed_usage()` did not unpack, and ADK has no built-in `EventLoopMetrics` like AWS Strands.
  - Added `after_model_callback(callback_context, llm_response)` to `AdkToolGuardMiddleware` (`agents/logging_middleware.py`) to accumulate `llm_response.usage_metadata` per model turn (`input_tokens`, `output_tokens`, `thoughts_tokens`, `cache_read_tokens`, `cycles`), emit `"model_turn"` live events, and reset cleanly inside `reset_turn_counters()`.
  - Wired `after_model_callback` onto all 4 `LlmAgent` factories (`Idea`, `Generator`, `Fixer`, `Reviewer`) and updated `extract_detailed_usage()` to prefer `model_usage` (falling back to `events` only when `cycles == 0` for zero double-counting). Verified live in the `$2` run (`reviewer`: `5,691` input, `2,038` output, `1,821` thoughts, `$0.0238`).
- **Google Developer Knowledge MCP `403 Forbidden` Fix (`agents/mcp_tools.py`)**:
  - Traced `search_documents` / `answer_query` calls to `https://developerknowledge.googleapis.com/mcp` returning `403 Forbidden` even after enabling `developerknowledge.googleapis.com` on Project A (`<AI_PROJECT_ID>`).
  - Updated `_resolve_google_docs_headers()` to include `"X-Goog-User-Project": ADK_CONFIG.project_id` alongside `Authorization: Bearer <token>` for ADC quota attribution; verified `search_documents` returns `200 OK` with official `docs.cloud.google.com` Markdown.
- **Day-1 Terraform Bootstrap (`terraform/bootstrap/`, `README.md`)**:
  - Added `terraform/bootstrap/` (`main.tf`, `variables.tf`, `outputs.tf`, `terraform.tfvars.example`) to enable Project A APIs (`aiplatform.googleapis.com`, `cloudbilling.googleapis.com`, `developerknowledge.googleapis.com`, `serviceusage.googleapis.com`, `cloudresourcemanager.googleapis.com`) with `disable_on_destroy = false`, optional Project B APIs, and optional additive `roles/editor` Cross-Project IAM binding.
  - Applied cleanly to Project A + Project B (`7 added` in `15s`).
- **Idea JSON Parsing Hardening & Cloud NAT Policy (`workflow/idea_generator.py`, `agents/gcp_policy.py`)**:
  - Hardened `_parse_concept_from_text()` to extract fenced ```` ```json ... ``` ```` blocks and parse via `json.JSONDecoder().raw_decode()` when models wrap `output_schema` JSON in prose.
  - Added `"google_compute_router_nat"` to `SLOW_ADVANCED_ONLY_RESOURCE_TYPES` in `agents/gcp_policy.py`.
  - Expanded offline unit tests to **64 passing tests** (`pytest -v`).

---

## [2026-12-26] — Initial GCP Port (ADK + Vertex AI + Terraform), Live Cloud Billing Pricing & Single-Project Reuse Hardening

### Architecture Ported (`aws-game-rule-builder` → `gcp-game-rule-builder`)
- **Agent Framework (`google-adk[mcp]`)**: Replaced `strands-agents` with Google ADK `LlmAgent`, `Runner`, and fresh `InMemorySessionService` sessions per invocation (zero cross-task conversation growth), `write_file`-only authoring, `McpToolset` (`StdioConnectionParams` for Filesystem MCP & Terraform MCP; `StreamableHTTPConnectionParams` for Google Developer Knowledge MCP), and `AdkToolGuardMiddleware` (`before_tool_callback` / `after_tool_callback` for tool budgets, pre-write research caps, identical-call guards, and doc payload offloading).
- **Vertex AI GCP Only (No AI Studio)**: Configured `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_LOCATION=global`, and ADC/SA auth across per-role models (`gemini-3.8-flash` for `Idea`, `gemini-4-carbon` / `gemini-4-hydrogen` for `Generator`/`Fixer`/`Reviewer`).
- **Cross-Project IAM + `/tmp` Terraform Lifecycle (`agents/config.py`, `workflow/tf_lifecycle.py`, `gcp-game-rule-sample/conftest.py`, `helper/gcp_tf_helper.py`)**: Replaced SA JSON key files with Cross-Project IAM + ADC / optional `GCP_TARGET_IMPERSONATE_SA` impersonation, `GCP_GAME_SESSION_JSON` runtime injection, `/tmp`-only Terraform state with `TF_PLUGIN_CACHE_DIR`, `update_setup` state reuse, and `wrong_seed` isolation for `wrong_answer.tf`.

### Live-Run Discoveries & Fixes
- **Fail-Fast Live Google Cloud Billing Catalog Pricing (`workflow/telemetry.py`, `workflow/runner.py`)**: Wired `google.cloud.billing_v1.CloudCatalogClient().list_skus(parent="services/C7E2-9256-1C43")` (`strict=True`, zero silent fallback), matching exact `global` vs. `regional` text SKUs while excluding `Storage` / `Batch` / `Flex` / `Offpeak` / `Priority` / `Cyber` / `CodeMender` SKUs and exempting `Large Text Embedding Model - Predictions` (`gemini-embedding-001`) from location filtering.
- **Per-Task `google_project_service` in `setup.tf` (`agents/gcp_policy.py`, `skills/gcp-game-tf/SKILL.md`, `workflow/preflight.py`)**: Allowed `google_project_service` in `setup.tf` (including `create` tasks) with mandatory `disable_on_destroy = false` and `disable_dependent_services = false` so generated tasks auto-enable required GCP APIs on any fresh student project without disabling APIs on a reused project during `terraform destroy`.
- **Global `ABANDON`/`RETAIN` & `prevent_destroy` Ban (`agents/gcp_policy.py`, `workflow/preflight.py`)**: After `006_firestore_ttl_create` leaked a `(default)` Firestore database via `deletion_policy = "ABANDON"` and caused a `409 Database already exists` failure on retry, banned `deletion_policy = "ABANDON"` / `"RETAIN"` and `lifecycle { prevent_destroy = true }` across all Terraform resources, required randomized named Firestore databases (`deletion_policy = "DELETE"`), and extended `sweep_orphaned_game_resources()` to clean up orphaned `gcp-game-*` VPCs, Service Accounts, and Firestore databases.
- **ADK & Python-HCL2 Fixes**:
  - Wrapped `LlmAgent(instruction=...)` in a callable (`lambda _ctx: ...`) so ADK does not treat Jinja2 `{{var}}` examples in system prompts as session-state template variables.
  - Used `object.__setattr__` for `tool_guard` / `skills_bundle` on Pydantic v2 `LlmAgent` instances (`extra="forbid"`).
  - Stripped surrounding quotes returned by `python-hcl2>=8.x` in `agents/gcp_policy.py`.
  - Fixed `ServiceUsageClient.batch_get_services(request=...)` in `workflow/preflight.py`.
  - Routed `VertexEmbedder` (`gemini-embedding-001`) to regional `us-central1` when `GOOGLE_CLOUD_LOCATION=global`, and recalibrated `cosine_threshold` from `0.70` (AWS Titan V2) to `0.85` (`agents/task_dedup.py`, `workflow/idea_generator.py`) after `0.70` rejected distinct GCP services (`0.70–0.78`).
- **`$10` Live Sweep (`task-532` + `task-578`)**: Generated and live-verified **19 passing tasks** (`0` failed tasks, `82.2%` Generator cache hit rate, `$8.80` total spend across both runs).
