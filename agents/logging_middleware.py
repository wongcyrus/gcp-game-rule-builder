"""Google ADK tool-guard middleware (before_tool_callback & after_tool_callback)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import json
import logging
from typing import Any

_MUTATING_TOOLS = frozenset({"write_file", "edit_file", "create_directory", "move_file"})
_BLOCKED_TOOLS = frozenset({"run_skill_script"})
_WRITE_FILE_TOOLS = frozenset({"write_file", "edit_file", "validate_oral_rubric_local"})
_RESEARCH_TOOLS = frozenset(
    {
        "list_directory",
        "search_files",
        "read_file",
        "read_text_file",
        "read_multiple_files",
        "directory_tree",
        "get_file_info",
        "search_documents",
        "get_documents",
        "answer_query",
    }
)
_STATE_SENSITIVE_READ_TOOLS = frozenset(
    {
        "validate_tf_local",
        "validate_task_local",
        "read_file",
        "read_text_file",
        "read_multiple_files",
        "list_directory",
        "search_files",
    }
)
_DOC_OFFLOAD_TOOLS = frozenset(
    {
        "search_documents",
        "get_documents",
        "answer_query",
    }
)


def _truncate(value: Any, limit: int = 300) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... ({len(text)} chars)"


def _get_tool_name(tool: Any) -> str:
    return str(
        getattr(tool, "name", None)
        or getattr(tool, "__name__", None)
        or str(tool)
    )


def _is_noop_edit_file(tool_name: str, tool_input: dict[str, Any]) -> bool:
    if tool_name != "edit_file":
        return False
    edits = tool_input.get("edits")
    if not isinstance(edits, list) or not edits:
        return False
    return all(
        isinstance(e, dict)
        and e.get("oldText") is not None
        and e.get("oldText") == e.get("newText")
        for e in edits
    )


def _empty_model_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
        "cycles": 0,
    }


class AdkToolGuardMiddleware:
    """ADK before_tool_callback / after_tool_callback / after_model_callback guard."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        max_tool_calls: int = 60,
        max_identical_calls: int = 2,
        max_pre_write_research_calls: int | None = None,
        max_doc_result_chars: int = 10_000,
        doc_preview_chars: int = 4_000,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.max_tool_calls = max_tool_calls
        self.max_identical_calls = max_identical_calls
        self.max_pre_write_research_calls = max_pre_write_research_calls
        self.max_doc_result_chars = max_doc_result_chars
        self.doc_preview_chars = doc_preview_chars
        self._call_count = 0
        self._write_calls = 0
        self._pre_write_research_calls = 0
        self._consecutive_blocked = 0
        self._budget_exhausted = False
        self._signature_counts: Counter[tuple[str, str]] = Counter()
        self._offloaded_payloads: dict[str, str] = {}
        self._offload_seq = 0
        self.model_usage: dict[str, int] = _empty_model_usage()
        self._event_callback = event_callback

    def set_event_callback(
        self, callback: Callable[[str, dict[str, Any]], None] | None
    ) -> None:
        """Attach or clear a live progress callback receiving ADK tool events."""
        self._event_callback = callback

    def _emit_event(self, event_type: str, data: dict[str, Any]) -> None:
        if self._event_callback is None:
            return
        try:
            self._event_callback(event_type, data)
        except Exception:
            pass

    def reset_turn_counters(self) -> None:
        """Reset per-turn counters and offloaded payloads before an agent run."""
        self._call_count = 0
        self._write_calls = 0
        self._pre_write_research_calls = 0
        self._consecutive_blocked = 0
        self._budget_exhausted = False
        self._signature_counts.clear()
        self._offloaded_payloads.clear()
        self._offload_seq = 0
        self.model_usage = _empty_model_usage()

    def after_model_callback(
        self,
        callback_context: Any,
        llm_response: Any,
    ) -> Any:
        """Accumulate Gemini usage_metadata into self.model_usage and emit model_turn."""
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is None and isinstance(llm_response, dict):
            usage = llm_response.get("usage_metadata")
        if usage is None:
            return None

        def _uget(field: str) -> int:
            if isinstance(usage, dict):
                return int(usage.get(field, 0) or 0)
            return int(getattr(usage, field, 0) or 0)

        prompt = _uget("prompt_token_count")
        cached = _uget("cached_content_token_count")
        candidates = _uget("candidates_token_count")
        thoughts = _uget("thoughts_token_count")
        total = _uget("total_token_count")

        uncached_input = max(0, prompt - cached)
        output = candidates + thoughts

        self.model_usage["input_tokens"] += uncached_input
        self.model_usage["output_tokens"] += output
        self.model_usage["thoughts_tokens"] += thoughts
        self.model_usage["cache_read_tokens"] += cached
        self.model_usage["total_tokens"] += total or (prompt + output)
        self.model_usage["cycles"] += 1

        agent_name = getattr(callback_context, "agent_name", None)
        self._emit_event(
            "model_turn",
            {
                "agent": str(agent_name) if agent_name else None,
                "input_tokens": uncached_input,
                "output_tokens": output,
                "thoughts_tokens": thoughts,
                "cache_read_tokens": cached,
                "total_tokens": total or (prompt + output),
                "cycles": self.model_usage["cycles"],
            },
        )
        return None

    def get_offloaded_payload(self, offload_id: str) -> str | None:
        """Retrieve a previously offloaded large MCP doc payload by ID."""
        return self._offloaded_payloads.get(offload_id)

    def before_tool_callback(
        self,
        tool: Any,
        args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """Enforce tool budgets, research cap, no-op edit block, and identical-call guard."""
        tool_name = _get_tool_name(tool)
        tool_input = args if isinstance(args, dict) else {"raw": args}

        if tool_name in _BLOCKED_TOOLS:
            msg = f"Tool '{tool_name}' is disabled by security policy."
            self.logger.warning("[TOOL GUARD] %s blocked: disabled by security policy", tool_name)
            self._emit_event("tool_cancelled", {"tool": tool_name, "reason": msg})
            return {"error": msg}

        self._call_count += 1
        if self._call_count > self.max_tool_calls:
            self._consecutive_blocked += 1
            if self._consecutive_blocked >= 2:
                self._budget_exhausted = True
            msg = (
                f"Tool call limit ({self.max_tool_calls}) reached. "
                "Stop calling tools and return your summary."
            )
            self.logger.warning("[TOOL GUARD] %s blocked: max_tool_calls exceeded", tool_name)
            self._emit_event("tool_cancelled", {"tool": tool_name, "reason": msg})
            return {"error": msg}

        if (
            self.max_pre_write_research_calls is not None
            and self._write_calls == 0
            and tool_name in _RESEARCH_TOOLS
        ):
            if self._pre_write_research_calls >= self.max_pre_write_research_calls:
                self._consecutive_blocked += 1
                msg = (
                    f"Research budget reached ({self.max_pre_write_research_calls} read/search calls "
                    "with 0 files written). STOP reading/searching and call write_file NOW."
                )
                self.logger.warning(
                    "[TOOL GUARD] %s blocked: pre-write research cap (%d) exceeded",
                    tool_name,
                    self.max_pre_write_research_calls,
                )
                self._emit_event("tool_cancelled", {"tool": tool_name, "reason": msg})
                return {"error": msg}
            self._pre_write_research_calls += 1

        if _is_noop_edit_file(tool_name, tool_input):
            self._consecutive_blocked += 1
            msg = (
                "No-op edit_file blocked (oldText == newText). "
                "Use write_file with the complete updated file content instead."
            )
            self.logger.warning("[TOOL GUARD] %s blocked: no-op edit_file", tool_name)
            self._emit_event("tool_cancelled", {"tool": tool_name, "reason": msg})
            return {"error": msg}

        sig = (tool_name, json.dumps(tool_input, sort_keys=True, default=str))
        self._signature_counts[sig] += 1
        if self._signature_counts[sig] > self.max_identical_calls:
            self._consecutive_blocked += 1
            if self._consecutive_blocked >= 3:
                self._budget_exhausted = True
            msg = "Repeated identical tool call blocked. Change your approach or finish."
            self.logger.warning("[TOOL GUARD] %s blocked: repeated identical call", tool_name)
            self._emit_event("tool_cancelled", {"tool": tool_name, "reason": msg})
            return {"error": msg}

        if tool_name in _WRITE_FILE_TOOLS:
            self._write_calls += 1
        self._consecutive_blocked = 0
        self.logger.info("[TOOL START] %s input=%s", tool_name, _truncate(tool_input))
        self._emit_event(
            "tool_start",
            {
                "tool": tool_name,
                "call_index": self._call_count,
                "input_preview": _truncate(tool_input, 160),
            },
        )
        return None

    def after_tool_callback(
        self,
        tool: Any,
        args: dict[str, Any],
        tool_context: Any,
        tool_response: Any,
    ) -> dict[str, Any] | None:
        """Invalidate stale read signatures on writes and offload large MCP doc payloads."""
        tool_name = _get_tool_name(tool)

        if tool_name in _MUTATING_TOOLS:
            stale_keys = [
                sig for sig in self._signature_counts if sig[0] in _STATE_SENSITIVE_READ_TOOLS
            ]
            for sig in stale_keys:
                del self._signature_counts[sig]

        self._emit_event("tool_end", {"tool": tool_name})
        self.logger.info("[TOOL END] %s result=%s", tool_name, _truncate(tool_response))

        serialized = (
            tool_response
            if isinstance(tool_response, str)
            else json.dumps(tool_response, default=str)
        )
        if (
            tool_name in _DOC_OFFLOAD_TOOLS
            and len(serialized) > self.max_doc_result_chars
        ):
            self._offload_seq += 1
            offload_id = f"doc_offload_{self._offload_seq}"
            self._offloaded_payloads[offload_id] = serialized
            preview = serialized[: self.doc_preview_chars]
            self.logger.info(
                "[DOC OFFLOAD] %s offloaded %d chars as %s (preview %d chars)",
                tool_name,
                len(serialized),
                offload_id,
                len(preview),
            )
            return {
                "offloaded": True,
                "offload_id": offload_id,
                "total_chars": len(serialized),
                "preview": preview,
                "note": (
                    f"Response exceeded {self.max_doc_result_chars} chars and was truncated "
                    "to keep context lean. Refine your search query if more specific sections are needed."
                ),
            }

        return None


LoggingToolHooks = AdkToolGuardMiddleware
