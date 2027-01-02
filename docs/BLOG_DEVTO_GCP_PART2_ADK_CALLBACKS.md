---
title: "Part 4: Inside Google ADK — 6-Agent BaseAgent Streaming, Native SkillToolset, FinOps & Lean MCP"
published: false
description: "How we wired 6 BaseAgent sub_agents for ADK Web UI (including CurriculumPlanner and NoveltyJudge), ADK branch isolation, native ADK SkillToolset (LAZY disclosure), after_model_callback FinOps, Lean MCP payload offloading, and fixed 11 real-world GCP/ADK bugs."
tags: gcp, googleadk, gemini, gde
series: "HKIIT Cloud Guardians & Autonomous Google ADK Lab Generator"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_part2_gde.jpg?v=2
---

{% youtube jomz9n-c4Xw %}

> 🎬 **[Watch the Part 4 Google ADK Architecture Explainer (`https://youtu.be/jomz9n-c4Xw`)](https://youtu.be/jomz9n-c4Xw)** · **[6-Agent Motion-Comic Story (`https://youtu.be/UTMD8m_FJo4`)](https://youtu.be/UTMD8m_FJo4)** · **[Official Master Promotion Video (`https://youtu.be/Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)**

> 📺 **Full Video Playlist:** [HKIIT Cloud Guardians — Official Demos & Google ADK Guides (All 14 Videos)](https://www.youtube.com/playlist?list=PLNSMDTV0RoT4)

> **Series Overview**:
> - **Part 1**: *Learn Google Cloud by Playing a Cloud Guardians RPG* — the gamified learning experience, 36-floor real-scale HKDI & IVE (Lee Wai Lee) Campus / HKIIT, Living GCP Architecture World, Buddy Trails, **4 real Firestore DB score paths** (live GCP CloudMon labs with zero `???` masking, 101 speak-once GCP concepts, Voice-Only Oral Defense, and 16 graded GCP mini-games) + 3 hidden campus Easter eggs & 8 lore scrolls, 5 on-device Gemma 4 E2B WebGPU UX capabilities (Battle AI Tutor `0%` XP penalty, Multi-Turn Trainer Stylist with `apply_trainer_look`, 100% GCP Name Picker, 203 Floor-Aware NPCs, Live Battle Narrator), `Solo mode` ↔ `Join campus` with contextual nearby `Private chat`, Trilingual UI switcher (`EN` | `繁體` | `简体`), and classroom Exam Mode.
> - **Part 2**: *Inside HKIIT Cloud Guardians* — durable Cloud Workflows grading, hardened Firebase Hosting/Identity Platform, `Open`/`Close` campus toggle + `Solo mode` ↔ `Join campus`, 4-path gradebook with Oral Round/Epoch rotation, live `💸 Gemini Spend`, up to **7-sheet `.xlsx`** gradebooks, 4-layer anti-cheat hardening, data-driven 36-floor collision & blueprint verification, and zero-key Cross-Project IAM.
> - **Part 3**: *Why We Built a 6-Agent, 4-Loop GCP Learning Exercise Generator* — how tasks are autonomously created with Google ADK, fresh session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 4 (this post)**: *Inside Google ADK — 6-Agent BaseAgent Streaming, Native SkillToolset, FinOps & Lean MCP* — `BaseAgent` 6-agent graph streaming, native `SkillToolset` (`21` skills), `after_model_callback` FinOps, and Lean MCP (zero Terraform Docker).
> - **Part 5**: *One Complete `$0.26` Cycle & `$80` Scale-Up — 6-Agent Prompts, 16 Artifacts & 226 Verified Labs* — real prompts, all 16 output artifacts, and live `$80` (`93.7%` pass rate) scale-up benchmarks.
> - **Part 6**: *5 On-Device Gemma 4 E2B WebGPU UX Capabilities & 100% Server-Side Voice-Only Oral Defense (`gemini-decision-2`)* — Classic Web Worker OPFS architecture, multi-turn `preface.tools` (`apply_trainer_look`), `1,080` GCP-themed trainer names, and 100% server-side Voice-Only Trilingual Oral & Concept Grading via Vertex AI Decisions API (`gemini-decision-2`, `0` output tokens, `~$0.000044/call`) + `gemini-3.1-flash-lite` failover, SHA-256 voice hash anti-sharing, and live Teacher Oral Marks & Gemini Spend reports.
> - **Part 7**: *Gen-Question on Google ADK — 4-Agent Cyclic Oral Question Bank Generator with MCP & SkillToolset* — how `GcpOralQuestionWorkflowAgent` mines, grounds in official `cloud.google.com` docs via Developer Knowledge MCP + 21 ADK skills, localizes into spoken HK Cantonese (`zh-HK`), and calibrates 100-point oral rubrics.

## TL;DR

- **Official ADK multi-agent pattern:** `GcpRuleBuilderWorkflowAgent(BaseAgent)` executes real `sub_agents` via `sub_agent.run_async(sub_ctx)` with `include_contents="none"` and Pydantic `output_key` state passing.
- **3 native lifecycle callbacks:** `AdkToolGuardMiddleware` enforces pre-write tool caps (`before_tool_callback`), offloads huge doc payloads (`after_tool_callback`), and logs exact Billing API token costs (`after_model_callback`).
- **Lean MCP + 21 `LAZY` ADK Skills:** Dropped Docker Terraform MCP overhead in favor of Google Developer Knowledge MCP, scoped Filesystem MCP, and read-only `SkillToolset`.

![TL;DR Infographic summarizing AdkToolGuardMiddleware callbacks, Lean MCP with 21 LAZY ADK Skills, and key production bug fixes](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/tldr_part4_google_adk.jpg)
<figcaption>Part 4 at a glance — ADK middleware callbacks, SkillToolset architecture, and real bug fixes.</figcaption>

***

## 1. Official Google ADK Multi-Agent Design: `BaseAgent` + `sub_agents` + `run_async(ctx)`

A common mistake when integrating an existing Python workflow into **Google ADK** is wrapping it in an opaque runner that never executes its declared `sub_agents`. Instead, the **official Google ADK pattern** for custom conditional/looping multi-agent pipelines is:

1. **Declare all 6 real `sub_agents` with `include_contents="none"` and `output_key`**: Each `LlmAgent` (`GcpCurriculumPlannerAgent`, `GcpTaskIdeaAgent`, `GcpTaskNoveltyJudgeAgent`, `GcpTaskGeneratorAgent`, `GcpTaskFairnessReviewerAgent`, `GcpTaskFixerAgent`) sets `include_contents="none"` so it never receives another agent's raw conversation history (preserving Reviewer & Novelty Judge isolation and bounded token cost), while `output_key` writes structured Pydantic outputs (`CurriculumPlan`, `GcpTaskConcept`, `NoveltyJudgment`, `TaskFairnessReview`) into `ctx.session.state`.
2. **Execute sub-agents natively via `agents/adk_runtime.py` (`branch` isolation + lockstep event delivery)**: Inside both CLI `workflow.py` (`run_workflow_via_adk_runner`) and ADK Web UI (`GcpRuleBuilderWorkflowAgent._run_async_impl`), each role runs on the shared `InvocationContext` with its own official ADK `branch` (`f"{base_branch}.{agent.name}.{id}"`), emits its prompt as an `Event(author="user", branch=sub_branch)`, and awaits an `ack = asyncio.Event()` after each `yield event` so `Runner._process_and_append_event` writes every tool response and `output_key` `state_delta` synchronously before the next turn.

```python
# agents/adk_runtime.py + adk_app/gcp_rule_builder/agent.py (100% Official ADK pattern)
sub_branch = f"{base_branch}.{agent.name}.{uuid.uuid4().hex[:8]}"
sub_ctx = parent_ctx.model_copy(update={"user_content": content, "branch": sub_branch})
await adk_event_callback(Event(invocation_id=parent_ctx.invocation_id, author="user", branch=sub_branch, content=content))
async with Aclosing(agent.run_async(sub_ctx)) as agen:
    async for event in agen:
        events.append(event)
        await adk_event_callback(event)  # Awaits Runner._process_and_append_event lockstep ack

_builder_toolsets = create_builder_toolsets(
    enable_google_docs=ENABLE_GOOGLE_DOCS_MCP,
)

root_agent = GcpRuleBuilderWorkflowAgent(
    name="gcp_rule_builder_workflow",
    sub_agents=[
        create_curriculum_planner_agent(),                        # include_contents="none", output_key="curriculum_plan"
        create_idea_agent(),                                      # include_contents="none", output_key="task_concept"
        create_novelty_judge_agent(),                             # include_contents="none", output_key="novelty_judgment"
        create_generator_agent(mcp_tools=_builder_toolsets),      # Lean McpToolset + ADK SkillToolset + validate_tf_local
        create_reviewer_agent(),                                  # include_contents="none", output_key="fairness_review"
        create_fixer_agent(mcp_tools=_builder_toolsets),          # Lean McpToolset + ADK SkillToolset + validate_task_local
    ],
)
```

> **Why this design? (`BaseAgent` + `include_contents="none"` + Isolated `branch`):** Running all 6 roles inside a single shared conversation causes unbounded context-window growth and lets the Reviewer see the Generator's reasoning instead of judging the student artifacts blindly. Using official ADK `BaseAgent` orchestration with `include_contents="none"` and per-invocation `branch` isolation bounds token cost, guarantees true blind auditing, and keeps every transition observable in ADK Web UI.

***

## 2. Lifecycle Middleware (`AdkToolGuardMiddleware`)

Instead of wrapping outer `Runner` calls to estimate tokens or letting MCP documentation responses blow up the context window, `agents/logging_middleware.py` attaches three native ADK callbacks onto every `LlmAgent`:

![AdkToolGuardMiddleware Execution Pipeline GCP diagram](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/diagram_part4_adk_callbacks_gcp.jpg)
<figcaption>Three native Google ADK callbacks wrapping MCP/SkillToolset execution and Vertex AI model turns.</figcaption>

![Google ADK Native Sub-Agent & Middleware Lifecycle](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/adk_middleware_lifecycle.jpg)
<figcaption>Native ADK callback sequence inside GcpRuleBuilderWorkflowAgent.</figcaption>

- **Lossless Cost Accounting (`after_model_callback`)**: Captures every LLM turn's `usage_metadata` (`input_tokens`, `cache_read_tokens`, `output_tokens`, `thoughts_tokens`) and computes exact USD spend using live prices from the **Google Cloud Billing Catalog API** (`services/C7E2-9256-1C43`, `strict=True`).
- **Context-Window Protection (`after_tool_callback`)**: Tools in `_DOC_OFFLOAD_TOOLS` (`search_documents`, `get_documents`, `answer_query`) have large outputs offloaded so the model doesn't re-pay input tokens for raw Markdown on subsequent turns, while `list_skills`, `load_skill`, and `load_skill_resource` stay inline and `run_skill_script` is explicitly blocked in `before_tool_callback`.
- **Pre-Write Research Budget (`before_tool_callback`)**: Caps `GcpTaskGeneratorAgent` at `max_pre_write_research_calls=18` and `max_tool_calls=75` (`16` / `60` for `GcpTaskFixerAgent`) so agents never stall in infinite doc-reading loops.

```python
# agents/logging_middleware.py — Native ADK after_model_callback & before_tool_callback
def after_model_callback(self, callback_context: Any, llm_response: Any) -> None:
    usage = getattr(llm_response, "usage_metadata", None)
    if usage is None:
        return None
    prompt = int(getattr(usage, "prompt_token_count", 0) or 0)
    cached = int(getattr(usage, "cached_content_token_count", 0) or 0)
    candidates = int(getattr(usage, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)

    uncached_input = max(0, prompt - cached)
    output = candidates + thoughts
    self.model_usage["input_tokens"] += uncached_input
    self.model_usage["output_tokens"] += output
    self.model_usage["thoughts_tokens"] += thoughts
    self.model_usage["cache_read_tokens"] += cached
    self.model_usage["cycles"] += 1
    return None
```

```python
# Enforcing pre-write research cap before write_file
if (
    self.max_pre_write_research_calls is not None
    and self._write_calls == 0
    and tool_name in _RESEARCH_TOOLS
    and self._pre_write_research_calls >= self.max_pre_write_research_calls
):
    return {
        "error": (
            f"Research budget reached ({self.max_pre_write_research_calls} read/search calls "
            "with 0 files written). STOP reading/searching and call write_file NOW."
        )
    }
```

### Native ADK `SkillToolset` (LAZY Disclosure + Read-Only Guardrails) & Why We Dropped Terraform MCP
Because GCP services and `hashicorp/google` Terraform schemas evolve continuously, relying on frozen LLM weights causes hallucinated arguments and broken SDK checks. Originally we attached a Dockerized HashiCorp Terraform MCP (`hashicorp/terraform-mcp-server`) over Stdio, but in practice it added Docker startup overhead and multi-call schema-lookup latency.

Instead, we paired **Lean MCP** with **Native Google ADK `SkillToolset`** (`google-adk 2.17.1`):

1. **Google Developer Knowledge MCP (`https://developerknowledge.googleapis.com/mcp`)**: Exposes `search_documents`, `get_documents`, and `answer_query` over Streamable HTTP (with auto-refreshing ADC Bearer via `header_provider` + `X-Goog-User-Project`), grounding student guides and `google-cloud-*` SDK assertions in live official GCP docs.
2. **Filesystem MCP (`@modelcontextprotocol/server-filesystem`)**: Scopes file authoring strictly to the target rule repository root (`PATHS.tests_root.parent`).
3. **Native ADK `SkillToolset` (`21` Skills, `SkillDiscoveryMode.LAZY`)**: `scripts/sync_google_skills.py` syncs `18` curated official Google Cloud skills (`github.com/google/skills`) + official HashiCorp `terraform-style-guide` (`github.com/hashicorp/agent-skills`) into `.gcp-skills/`, alongside repo-local `gcp-game-tf` and `gcp-game-vpc`. `SkillToolset` loads skills on demand (`tool_filter=["list_skills", "load_skill", "load_skill_resource"]`) with `run_skill_script` double-blocked in both `tool_filter` and `AdkToolGuardMiddleware.before_tool_callback`. Repo-local `gcp-game-tf` rules always take precedence (Console-only `instruction.md`, single-file Terraform fixtures, pure Python `google-cloud-*` `test_05_check.py`), and `validate_tf_local` (`terraform validate` + `python-hcl2` + `gcp_policy.py`) verifies HCL locally with zero Docker containers.

> **Why this design? (Live Developer Knowledge MCP + Synced `SkillToolset` for CI/CD Drift Catch-Up):** Frozen LLM weights and static prompt instructions inevitably lag behind live Google Cloud APIs, Terraform provider updates, IAM default changes, and Vertex AI model retirements (such as `gemini-2.5-flash`). Grounding `Generator` and `Fixer` in live **Google Developer Knowledge MCP** + synced `google/skills` + local `terraform validate` is what powers **CI/CD drift detection and automatic catch-up**: when an existing lab breaks in live CI, the pipeline automatically pulls current official docs and repairs or regenerates fresh tasks (and private cohort banks off GitHub) without manual rewrites.

***

## 3. GCP Single-Project Safety & Authentication Design

| Component | GCP Design Decision |
| --- | --- |
| **AI Auth & Endpoint** | Vertex AI **only** (`GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_LOCATION=global`, `gemini-embedding-001` at `us-central1`) |
| **Grader Auth** | **Cross-Project IAM + ADC** or **SA Impersonation (`GCP_TARGET_IMPERSONATE_SA`)** — zero Service Account JSON key files |
| **API Activation** | `google_project_service` inside `setup.tf` with `disable_on_destroy = false` & `disable_dependent_services = false` |
| **Single-Project Policy** | `agents/gcp_policy.py` bans `google_project_iam_policy`, `google_project_iam_binding`, Cloud KMS keyrings, and locked retention; enforces `force_destroy = true`, `delete_contents_on_destroy = true`, `deletion_protection = false` |
| **Google Docs MCP Auth** | Passes `"X-Goog-User-Project": ADK_CONFIG.project_id` alongside an auto-refreshing Bearer ADC token via `McpToolset(header_provider=...)` |

***

## 4. Engineering Chronicle: 11 Real Bugs Hit & Fixed

1. **ADK Jinja2 `{{var}}` Collision & Pydantic v2 `extra="forbid"`**: Passing Jinja2 student placeholders (`{{project_id}}`) in `LlmAgent(instruction=...)` caused ADK to treat `{{...}}` as session-state template variables, while attaching custom attributes to `LlmAgent` failed under Pydantic v2 (`extra="forbid"`). **Fix**: Used ADK's official `InstructionProvider` callable (`instruction=lambda _ctx: ...`) and eliminated all custom attribute mutation (`0` `object.__setattr__` calls) via `agents/adk_runtime.py`, which introspects `AdkToolGuardMiddleware` directly from `LlmAgent`'s official callbacks and reads loaded skills straight from native `SkillToolset.skills` — with CLI `workflow.py` and `adk web` unified onto one official ADK `Runner` + `BaseAgent` + `session.state` pipeline.
2. **Vertex AI Model Routing & Embedding Calibration**: `gemini-embedding-001` failed on `global`, and `cosine_threshold=0.70` rejected distinct GCP services (`0.70–0.78`). **Fix**: Routed `Idea` to `gemini-3.8-flash`, `Generator`/`Fixer`/`Reviewer` to `gemini-4-carbon` (`global`), `VertexEmbedder` to `us-central1`, and raised `cosine_threshold` to `0.85`.
3. **The `006_firestore_ttl_create` Leak (`409 Database already exists`)**: An early task created a `(default)` Firestore database with `deletion_policy = "ABANDON"`, corrupting the shared sandbox on retry, while `GcpTaskFixerAgent` lacked `setup` Terraform outputs. **Fix**: Banned `ABANDON`/`RETAIN`/`prevent_destroy`, required randomized named Firestore DBs (`deletion_policy = "DELETE"`), extended `sweep_orphaned_game_resources()`, and passed `setup` outputs into Fixer diagnostics.
4. **Per-Task `google_project_service` & `terraform/bootstrap/`**: Moved API enablement into each task's `setup.tf` (`disable_on_destroy = false`) and added `terraform/bootstrap/` for Day-1 Project A & Project B IAM/API setup.
5. **Silent Reviewer Costs (`$0.0000`) & Live Billing SKUs**: `_run_adk_reviewer_async()` returned a plain `dict` that `extract_detailed_usage()` didn't unpack, hiding Reviewer costs during our `$10` sweep, while Billing SKU matching needed strict filtering. **Fix**: Wired `after_model_callback` onto all 4 `LlmAgent`s and added `strict=True` SKU filtering (excluding `Storage`/`Batch`/`Flex`/`Offpeak`/`Priority`/`Cyber`/`CodeMender`).
6. **Google Developer Knowledge MCP `403 Forbidden`**: Calls to `https://developerknowledge.googleapis.com/mcp` returned `403` until `_resolve_google_docs_headers()` (`agents/mcp_tools.py`) added `"X-Goog-User-Project": ADK_CONFIG.project_id`.
7. **Idea JSON Parsing Hardening & Cloud NAT Policy**: Hardened `_parse_concept_from_text()` (`workflow/idea_generator.py`) with `json.JSONDecoder().raw_decode()` and added `google_compute_router_nat` to `SLOW_ADVANCED_ONLY_RESOURCE_TYPES`.
8. **Google Developer Knowledge MCP `401 Unauthorized` After ~1 Hour**: During a long-running multi-hour `$100` private task sweep, `https://developerknowledge.googleapis.com/mcp` began returning `401 Unauthorized` roughly an hour after startup because `create_google_docs_mcp_toolset()` (`agents/mcp_tools.py`) evaluated `_resolve_google_docs_headers()` only once when constructing `StreamableHTTPConnectionParams`. **Fix (`2b4362d`)**: Switched ADC authentication to `McpToolset(header_provider=_dynamic_headers)` so Bearer tokens refresh automatically before expiring, added regression test `test_create_google_docs_mcp_toolset_uses_dynamic_header_provider_for_adc` (`unit_tests/test_mcp_tools.py`), and verified **0** `401`/`McpError` failures across 11+ continuous hours.
9. **160-Task Embedding Saturation (`0.85`) & Direct VPC Egress Cleanup Trap**: Once our private corpus passed 145+ tasks, `gemini-embedding-001` placed `205` genuinely distinct same-service pairs above `0.85` (median nearest-neighbor `0.873`, `p90 = 0.903`), causing **44% of iterations to fail after 6 retries** (`~$1.55/task`), while Cloud Run Direct VPC Egress tasks (`499`, `532`, `574`) repeatedly failed `test_06_cleanup.py` because GCP's managed `serverless-ipv4-cloudrun-*` address locks the subnetwork for ~20 minutes (`resourceInUseByAnotherResource`). **Fix (`4a79400`, `adb0d26`)**: Added `GcpTaskNoveltyJudgeAgent` (`agents/gcp_task_novelty_judge_agent.py`) as a 2-stage gray-zone arbiter (`0.85 ≤ cosine < 0.96`, retrieving top-3 nearest tasks with `tf_resource_types` + returning a `pivot_suggestion` on rejection, `~$0.008–$0.012`/call, deterministic `0.92` fallback) and blocked Direct VPC Egress / Serverless VPC Access in both `_UNFEASIBLE_GCP_IDEA_RE` and the judge rubric.
10. **49 KB Avoid-List Prompt Bloat & Single-Service Micro-Tweaks**: At 160 tasks, dumping every full task summary into `GcpTaskIdeaAgent` grew `base_prompt` to `49,157` chars (`~12,300` input tokens), causing `9,500+` thinking tokens (`$0.073–$0.228`/call) and drifting into narrow 1-resource tweaks across 15 services while `cloudfunctions` sat at `0` tasks and pre-enabled `compute`/`cloudbuild` + private `dns` were untapped. **Fix (`9562aac`)**: Split curriculum gap discovery into **`GcpCurriculumPlannerAgent`** (`agents/gcp_curriculum_planner_agent.py`), planning **5 non-overlapping slots per batch** (`$0.032` total / `$0.006`/task amortized, ≥2 cross-service integrations, expanding `CURRICULUM_SERVICES` with `compute`, `dns`, and `cloudbuild`), and replaced the 49 KB avoid dump with a **service-scoped compact prompt** (`_format_scoped_avoid_section`), slashing `IdeaAgent` usage from `13,423 in / 10,156 out` (`$0.073–$0.228`) down to **`4,705 in / 1,508 out` (`$0.018` — `4×–12×` cheaper)**.
11. **Shared `BaseAgent` `parent_ctx` Prompt Bleed & Async Queue Tool-Response Race**: Unifying CLI `workflow.py` onto the same ADK `BaseAgent` + `Runner` path as `adk web` exposed two subtle `google-adk 2.17.1` multi-agent invariants: (a) `LlmAgent(include_contents="none")` builds its turn prompt from `ctx.session.events` starting at the latest user or other-agent reply (`contents._get_current_turn_contents`), so calling `parent_ctx.model_copy(update={"user_content": content})` without a dedicated ADK `branch` + `author="user"` event caused downstream agents to read the previous sub-agent's reply instead of their own prompt; and (b) forwarding sub-agent events via fire-and-forget `queue.put_nowait(ev)` allowed `Generator` to start its next LLM turn before `Runner._process_and_append_event` appended the `function_response` to `ctx.session.events`, triggering `Dropping function calls with no matching function response`. **Fix (`2123aed`)**: Gave every `invoke_adk_agent()` call an isolated official ADK `branch` + `Event(author="user", branch=sub_branch)`, added synchronized `ack = asyncio.Event()` back-pressure around `yield event` in both `workflow/runner.py` and `adk_app/gcp_rule_builder/agent.py`, and locked both invariants with `test_adk_branch_isolation_and_sync_tool_response_lockstep` (`90/90` unit tests PASS; `0` dropped function calls live).

### Why Each Bug Led to an Architectural Change (Not Just a Quick Patch)

Every new agent and guardrail in this repo was born directly from a production failure where a naive threshold tweak or retry loop wasn't enough:

| Production Failure Hit | Why the Simpler Workaround Failed | Resulting Architectural Design |
| :--- | :--- | :--- |
| **`0.85` cosine rejected `40/43` valid ideas** (`44%` iter failure) | Simply raising/adapting the cosine scalar cannot separate *"same service, different Terraform block"* (`Queue Retry` vs `Rate Limiting` = `0.927`) from *"same feature reworded"* (`~0.93`) | **2-Stage Retrieval + `GcpTaskNoveltyJudgeAgent`**: embeddings cheaply filter obvious accepts (`< 0.85`) and clones (`>= 0.96`), while a Flash ADK judge inspects the top-3 tasks' `tf_resource_types` and returns a concrete `pivot_suggestion` |
| **Direct VPC Egress failed cleanup 3× (`499`/`532`/`574`)** | Retrying `terraform destroy` inside `test_06_cleanup.py` cannot beat GCP's ~20-minute managed `serverless-ipv4-cloudrun-*` IP lease inside a 600s test window | **Fail-Fast Feasibility Gate in Loop 1**: block un-destroyable resources in `_UNFEASIBLE_GCP_IDEA_RE` + `NoveltyJudgeAgent` *before* spending `$0.30–$1.00` generating and deploying Terraform |
| **`IdeaAgent` bloated to `49 KB` (`$0.23`/iter) & single-attribute tweaks** | Truncating the avoid list blindly causes duplicates; asking one agent to both scan 160 tasks *and* design a lab wastes `9,500+` thinking tokens | **Split `GcpCurriculumPlannerAgent` (5-slot batch) + Service-Scoped `IdeaAgent`**: Planner owns curriculum gaps & cross-service pairing (`$0.006`/task amortized); `IdeaAgent` only sees full detail for its target service(s) (`$0.018`/iter, `-85%` output tokens) |
| **Silent `$0.0000` Reviewer costs & 1-hour MCP `401` expiry** | Parsing outer Runner return dicts missed nested turns, and static HTTP headers expired after 60 min of unattended sweeping | **Native `after_model_callback` + `McpToolset(header_provider=...)`**: lossless per-turn Cloud Billing Catalog SKU accounting and automatic ADC Bearer refresh across 11+ hour sweeps |
| **`006_firestore_ttl_create` leaked `(default)` DB (`409` on retry)** | Relying on prompts alone still let models emit `deletion_policy = "ABANDON"` on reused projects | **`$0` AST/HCL2 Policy Gate (`gcp_policy.py`) + Orphan Sweeper**: deterministically bans `ABANDON`/`RETAIN`/`prevent_destroy` and mandates `disable_on_destroy = false` on per-task `google_project_service` |
| **Shared `BaseAgent` prompt bleed & dropped tool responses** | Mutating `sub_ctx.user_content` without a `branch` or pushing events via `put_nowait` desyncs ADK's `session.events` across turns | **Official ADK `branch` Isolation + Lockstep `ack` Event Yield (`adk_runtime.py`)**: every sub-agent runs on its own `sub_branch` with an explicit `author="user"` event and waits for `Runner` to append each event before advancing |

***

## Repositories & Up Next in Part 5
- **Game & Grader Repo**: [`wongcyrus/hkiit-cloud-guardians`](https://github.com/wongcyrus/hkiit-cloud-guardians)
- **Generator Repo**: [`wongcyrus/gcp-game-rule-builder`](https://github.com/wongcyrus/gcp-game-rule-builder)
- **Public Sample Runtime**: [`wongcyrus/gcp-game-rule-sample`](https://github.com/wongcyrus/gcp-game-rule-sample)
- **Part 4 Google ADK Architecture Video**: [Watch on YouTube (`jomz9n-c4Xw`)](https://youtu.be/jomz9n-c4Xw)
- **Part 5 `$0.26` Cycle & `$80` Scale-Up Video**: [Watch on YouTube (`lpd23woN9Go`)](https://youtu.be/lpd23woN9Go)
- **Official Master Promotion Video (`4:00`)**: [Watch on YouTube (`Fa7r0hW3a1Y`)](https://youtu.be/Fa7r0hW3a1Y)

In **Part 5**, we walk through one complete `$0.258780` cycle (`164_uptime_check_create`) with the real prompts, all 16 output files, 3-mode `pytest` transcripts, and our `19/19` + `80.0%` zero-shot benchmarks.

#gde #GoogleDeveloperExperts
