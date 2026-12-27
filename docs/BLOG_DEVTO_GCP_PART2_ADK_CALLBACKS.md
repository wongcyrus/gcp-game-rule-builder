---
title: "Part 2: Inside Google ADK — Multi-Agent Graph Streaming, after_model_callback FinOps & Engineering Chronicle"
published: false
description: "How we wired BaseAgent sub_agents for ADK Web UI, implemented lossless after_model_callback costing and MCP payload offloading, and fixed 7 real-world GCP/ADK bugs."
tags: gcp, googleadk, gemini, aiagents
series: "Building an Autonomous GCP Learning Exercise Generator with Google ADK"
cover_image: https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/cover_part2_gde.jpg
---

> **Series Overview**:
> - **Part 1**: Architecture, why every design choice exists, fresh ADK session isolation, and the 5-phase stateful grader lifecycle.
> - **Part 2 (this post)**: Inside Google ADK — `BaseAgent` multi-agent graph streaming, `after_model_callback` FinOps, MCP offloading, and our engineering bug-fix chronicle.
> - **Part 3**: One complete `$0.26` cycle end-to-end — real prompts, all 16 generated output files (`164_uptime_check_create`), and `19/19` live benchmarks.

---

## 1. Official Google ADK Multi-Agent Design: `BaseAgent` + `sub_agents` + `run_async(ctx)`

A common mistake when integrating an existing Python workflow into **Google ADK** is wrapping it in an opaque runner that never executes its declared `sub_agents`. Instead, the **official Google ADK pattern** for custom conditional/looping multi-agent pipelines is:

1. **Declare real `sub_agents` with `include_contents="none"` and `output_key`**: Each `LlmAgent` (`GcpTaskIdeaAgent`, `GcpTaskGeneratorAgent`, `GcpTaskFairnessReviewerAgent`, `GcpTaskFixerAgent`) has `include_contents="none"` so it never receives another agent's raw conversation history (preserving Reviewer isolation and bounded token cost), while `output_key` writes structured Pydantic outputs (`GcpTaskConcept`, `TaskFairnessReview`) into `ctx.session.state`.
2. **Execute sub-agents natively via `sub_agent.run_async(sub_ctx)`**: Inside `GcpRuleBuilderWorkflowAgent._run_async_impl(ctx)`, each role runs natively on the shared `InvocationContext` (`ctx.model_copy(update={"user_content": content})`) using `Aclosing(agent.run_async(sub_ctx))` — so ADK Web UI's **Graph**, **Traces**, **Events**, and **State** panes record real LLM turns, real MCP tool calls, and real `state_delta` transitions.

```python
# adk_app/gcp_rule_builder/agent.py + workflow/runner.py (Official ADK pattern)
sub_ctx = parent_ctx.model_copy(update={"user_content": content})
async with Aclosing(agent.run_async(sub_ctx)) as agen:
    async for event in agen:
        events.append(event)
        await adk_event_callback(event)  # Streamed directly by GcpRuleBuilderWorkflowAgent

_builder_toolsets = create_builder_toolsets(
    enable_google_docs=ENABLE_GOOGLE_DOCS_MCP,
    enable_terraform=ENABLE_TERRAFORM_MCP,
)

root_agent = GcpRuleBuilderWorkflowAgent(
    name="gcp_rule_builder_workflow",
    sub_agents=[
        create_idea_agent(),                                      # include_contents="none", output_key="task_concept"
        create_generator_agent(mcp_tools=_builder_toolsets),      # real McpToolset + validate_tf_local
        create_reviewer_agent(),                                  # include_contents="none", output_key="fairness_review"
        create_fixer_agent(mcp_tools=_builder_toolsets),          # real McpToolset + validate_task_local
    ],
)
```

---

## 2. Lifecycle Middleware (`AdkToolGuardMiddleware`)

Instead of wrapping outer `Runner` calls to estimate tokens or letting MCP documentation responses blow up the context window, `agents/logging_middleware.py` attaches three native ADK callbacks onto every `LlmAgent`:

![Google ADK Native Sub-Agent & Middleware Lifecycle](https://raw.githubusercontent.com/wongcyrus/gcp-game-rule-builder/main/docs/images/adk_middleware_lifecycle.jpg)

- **Lossless Cost Accounting (`after_model_callback`)**: Captures every LLM turn's `usage_metadata` (`input_tokens`, `cache_read_tokens`, `output_tokens`, `thoughts_tokens`) and computes exact USD spend using live prices from the **Google Cloud Billing Catalog API** (`services/C7E2-9256-1C43`, `strict=True`).
- **Context-Window Protection (`after_tool_callback`)**: Tools in `_DOC_OFFLOAD_TOOLS` (`search_documents`, `get_documents`, `answer_query`, `resolveProviderDocID`, `getProviderDocs`, `search_modules`, `get_module_details`) have large outputs offloaded so the model doesn't re-pay input tokens for raw Markdown on subsequent turns.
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

### How MCP Solves the "Stale Training Data" Problem
Because GCP services and `hashicorp/google` Terraform schemas change continuously, relying on frozen LLM weights causes hallucinated arguments and broken SDK checks. `agents/mcp_tools.py` attaches three `McpToolset` servers to `GcpTaskGeneratorAgent` and `GcpTaskFixerAgent`:

1. **Google Developer Knowledge MCP (`https://developerknowledge.googleapis.com/mcp`)**: Exposes `search_documents`, `get_documents`, and `answer_query` over Streamable HTTP (with ADC Bearer + `X-Goog-User-Project`), grounding student guides and `google-cloud-*` SDK assertions in live official GCP docs.
2. **HashiCorp Terraform MCP (`hashicorp/terraform-mcp-server`)**: Exposes `resolveProviderDocID`, `getProviderDocs`, `search_modules`, and `get_module_details` over Stdio so `setup.tf`, `answer.tf`, and `wrong_answer.tf` use exact current `hashicorp/google` provider attributes.
3. **Filesystem MCP (`@modelcontextprotocol/server-filesystem`)**: Scopes file authoring strictly to the target rule repository root (`PATHS.tests_root.parent`).

Paired with `after_tool_callback` payload offloading (`_DOC_OFFLOAD_TOOLS`), agents look up live GCP/Terraform specs on demand without paying repeated context-window token costs across turns.

---

## 3. GCP Single-Project Safety & Authentication Design

| Component | GCP Design Decision |
| --- | --- |
| **AI Auth & Endpoint** | Vertex AI **only** (`GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_LOCATION=global`, `gemini-embedding-001` at `us-central1`) |
| **Grader Auth** | **Cross-Project IAM + ADC** or **SA Impersonation (`GCP_TARGET_IMPERSONATE_SA`)** — zero Service Account JSON key files |
| **API Activation** | `google_project_service` inside `setup.tf` with `disable_on_destroy = false` & `disable_dependent_services = false` |
| **Single-Project Policy** | `agents/gcp_policy.py` bans `google_project_iam_policy`, `google_project_iam_binding`, Cloud KMS keyrings, and locked retention; enforces `force_destroy = true`, `delete_contents_on_destroy = true`, `deletion_protection = false` |
| **Google Docs MCP Auth** | Passes `"X-Goog-User-Project": ADK_CONFIG.project_id` header alongside Bearer ADC token |

---

## 4. Engineering Chronicle: 7 Real Bugs Hit & Fixed

1. **ADK Jinja2 `{{var}}` Collision & Pydantic v2 `extra="forbid"`**: Passing Jinja2 student placeholders (`{{project_id}}`) in `LlmAgent(instruction=...)` caused ADK to treat `{{...}}` as session-state template variables, while attaching `tool_guard` to `LlmAgent` failed under Pydantic v2. **Fix**: Wrapped `instruction=lambda _ctx: ...` in a callable and used `object.__setattr__`.
2. **Vertex AI Model Routing & Embedding Calibration**: `gemini-4-carbon`/`gemini-4-neon` hit billing-region `403`s on `cyrus-testing-2023`, `gemini-embedding-001` failed on `global`, and `cosine_threshold=0.70` rejected distinct GCP services (`0.70–0.78`). **Fix**: Routed `Idea` to `gemini-3.8-flash`, `Generator`/`Fixer`/`Reviewer` to `gemini-4-hydrogen` (`global`), `VertexEmbedder` to `us-central1`, and raised `cosine_threshold` to `0.85`.
3. **The `006_firestore_ttl_create` Leak (`409 Database already exists`)**: An early task created a `(default)` Firestore database with `deletion_policy = "ABANDON"`, corrupting the shared sandbox on retry, while `GcpTaskFixerAgent` lacked `setup` Terraform outputs. **Fix**: Banned `ABANDON`/`RETAIN`/`prevent_destroy`, required randomized named Firestore DBs (`deletion_policy = "DELETE"`), extended `sweep_orphaned_game_resources()`, and passed `setup` outputs into Fixer diagnostics.
4. **Per-Task `google_project_service` & `terraform/bootstrap/`**: Moved API enablement into each task's `setup.tf` (`disable_on_destroy = false`) and added `terraform/bootstrap/` for Day-1 Project A & Project B IAM/API setup.
5. **Silent Reviewer Costs (`$0.0000`) & Live Billing SKUs**: `_run_adk_reviewer_async()` returned a plain `dict` that `extract_detailed_usage()` didn't unpack, hiding Reviewer costs during our `$10` sweep, while Billing SKU matching needed strict filtering. **Fix**: Wired `after_model_callback` onto all 4 `LlmAgent`s and added `strict=True` SKU filtering (excluding `Storage`/`Batch`/`Flex`/`Offpeak`/`Priority`/`Cyber`/`CodeMender`).
6. **Google Developer Knowledge MCP `403 Forbidden`**: Calls to `https://developerknowledge.googleapis.com/mcp` returned `403` until `_resolve_google_docs_headers()` (`agents/mcp_tools.py`) added `"X-Goog-User-Project": ADK_CONFIG.project_id`.
7. **Idea JSON Parsing Hardening & Cloud NAT Policy**: Hardened `_parse_concept_from_text()` (`workflow/idea_generator.py`) with `json.JSONDecoder().raw_decode()` and added `google_compute_router_nat` to `SLOW_ADVANCED_ONLY_RESOURCE_TYPES`.

---

## Repositories & Up Next in Part 3
- **Generator Repo**: [`wongcyrus/gcp-game-rule-builder`](https://github.com/wongcyrus/gcp-game-rule-builder)
- **Public Sample Runtime**: [`wongcyrus/gcp-game-rule-sample`](https://github.com/wongcyrus/gcp-game-rule-sample)

In **Part 3**, we walk through one complete `$0.258780` cycle (`164_uptime_check_create`) with the real prompts, all 16 output files, 3-mode `pytest` transcripts, and our `19/19` + `80.0%` zero-shot benchmarks.

#gde #GoogleDeveloperExperts
