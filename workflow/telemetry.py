"""ADK OpenTelemetry setup, live progress streaming, and Gemini usage_metadata cost accounting."""
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import uuid

logger = logging.getLogger(__name__)
_TELEMETRY_INITIALIZED = False
_TRACER_PROVIDER: Any | None = None


def setup_adk_telemetry() -> bool:
    """Enable OpenTelemetry exporters when OTLP or console tracing env vars are set."""
    global _TELEMETRY_INITIALIZED, _TRACER_PROVIDER
    if _TELEMETRY_INITIALIZED:
        return True

    has_otlp = bool(
        os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    )
    has_console = os.getenv("ADK_TRACE_CONSOLE") == "1"
    if not has_otlp and not has_console:
        return False

    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        resource = Resource.create({"service.name": "gcp-game-rule-builder"})
        provider = TracerProvider(resource=resource)
        if has_otlp:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            endpoint = (
                os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
            )
            exporter = OTLPSpanExporter(endpoint=endpoint) if endpoint else OTLPSpanExporter()
            provider.add_span_processor(BatchSpanProcessor(exporter))
        if has_console:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        otel_trace.set_tracer_provider(provider)
        _TRACER_PROVIDER = provider
        _TELEMETRY_INITIALIZED = True
        logger.info(
            "ADK OpenTelemetry enabled (otlp=%s console=%s endpoint=%s).",
            has_otlp,
            has_console,
            os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
            or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            or "console",
        )
        return True
    except Exception as exc:
        logger.warning("Failed to initialize OpenTelemetry (%s); continuing.", exc)
        return False


def flush_adk_telemetry(timeout_millis: int = 5000) -> bool:
    """Immediately flush buffered OpenTelemetry spans so collectors show live progress."""
    provider = _TRACER_PROVIDER
    if provider is None:
        try:
            from opentelemetry import trace as otel_trace

            provider = otel_trace.get_tracer_provider()
        except Exception:
            return False
    force_flush = getattr(provider, "force_flush", None)
    if not callable(force_flush):
        return False
    try:
        return bool(force_flush(timeout_millis))
    except Exception as exc:
        logger.debug("OTel force_flush skipped: %s", exc)
        return False


def current_trace_id_hex() -> str:
    """Return the active OpenTelemetry 32-char hex trace ID, or '' if no recording span is active."""
    try:
        from opentelemetry import trace as otel_trace

        span = otel_trace.get_current_span()
        ctx = span.get_span_context() if span is not None else None
        if ctx is not None and ctx.trace_id:
            return f"{ctx.trace_id:032x}"
    except Exception:
        pass
    return ""


@contextmanager
def workflow_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    *,
    flush_on_exit: bool = True,
) -> Iterator[Any]:
    """Open a parent OpenTelemetry span so ADK agent/tool spans nest under one task trace."""
    try:
        from opentelemetry import trace as otel_trace

        tracer = otel_trace.get_tracer("gcp-game-rule-builder")
    except Exception:
        yield None
        return

    clean_attrs = {
        str(k): v
        for k, v in (attributes or {}).items()
        if isinstance(v, (str, bool, int, float))
    }
    with tracer.start_as_current_span(name, attributes=clean_attrs) as span:
        try:
            yield span
        except Exception as exc:
            try:
                span.record_exception(exc)
            except Exception:
                pass
            raise
        finally:
            if flush_on_exit and _TELEMETRY_INITIALIZED:
                flush_adk_telemetry()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class LiveProgressTracer:
    """Streams real-time ADK/workflow events to trace_events.jsonl and atomic live_progress.json."""

    def __init__(
        self,
        reports_base_dir: Path,
        *,
        workflow_started_at: str,
        max_iterations: int = 0,
        otlp_endpoint: str = "",
        on_update: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> None:
        self.reports_dir = reports_base_dir / "reports"
        self.events_path = self.reports_dir / "trace_events.jsonl"
        self.progress_path = self.reports_dir / "live_progress.json"
        self._start_monotonic = time.monotonic()
        self._on_update = on_update
        self.state: dict[str, Any] = {
            "status": "running",
            "workflow_started_at": workflow_started_at,
            "updated_at": workflow_started_at,
            "elapsed_seconds": 0.0,
            "otlp_enabled": _TELEMETRY_INITIALIZED,
            "otlp_endpoint": otlp_endpoint
            or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
            or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            or "",
            "trace_id": "",
            "current_iteration": 0,
            "max_iterations": max_iterations,
            "current_task_id": "",
            "current_topic": "",
            "current_phase": "starting",
            "current_role": "",
            "current_tool": "",
            "current_attempt": 0,
            "completed_tasks": [],
            "failed_tasks": [],
            "total_agent_calls": 0,
            "cumulative_tokens": 0,
            "cumulative_usd": 0.0,
            "stop_reason": "",
            "recent_events": [],
        }

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        """Append a live JSONL event immediately and atomically update live_progress.json."""
        now_iso = datetime.now(timezone.utc).isoformat()
        trace_id = current_trace_id_hex() or self.state.get("trace_id", "")
        event: dict[str, Any] = {
            "timestamp": now_iso,
            "event": event_type,
            "iteration": fields.get("iteration", self.state["current_iteration"]),
            "task_id": fields.get("task_id", self.state["current_task_id"]),
            "phase": fields.get("phase", self.state["current_phase"]),
            "trace_id": trace_id,
            **fields,
        }

        self.reports_dir.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
            fh.flush()

        self.state["updated_at"] = now_iso
        self.state["elapsed_seconds"] = round(time.monotonic() - self._start_monotonic, 2)
        self.state["otlp_enabled"] = _TELEMETRY_INITIALIZED
        if trace_id:
            self.state["trace_id"] = trace_id
        if "iteration" in fields and fields["iteration"] is not None:
            self.state["current_iteration"] = int(fields["iteration"])
        if "task_id" in fields and fields["task_id"] is not None:
            self.state["current_task_id"] = str(fields["task_id"])
        if "topic" in fields and fields["topic"] is not None:
            self.state["current_topic"] = str(fields["topic"])
        if "phase" in fields and fields["phase"] is not None:
            self.state["current_phase"] = str(fields["phase"])
        if "role" in fields and fields["role"] is not None:
            self.state["current_role"] = str(fields["role"])
        if "attempt" in fields and fields["attempt"] is not None:
            self.state["current_attempt"] = int(fields["attempt"])

        if event_type == "tool_start":
            self.state["current_tool"] = str(fields.get("tool", ""))
        elif event_type in {"tool_end", "tool_error", "tool_cancelled", "agent_end", "phase_end"}:
            self.state["current_tool"] = ""

        if event_type == "agent_usage":
            self.state["total_agent_calls"] += 1
            self.state["cumulative_tokens"] += int(fields.get("total_tokens", 0) or 0)
            usd = fields.get("estimated_usd")
            if isinstance(usd, (int, float)):
                self.state["cumulative_usd"] = round(self.state["cumulative_usd"] + float(usd), 6)
        elif event_type == "iteration_success":
            tid = str(fields.get("task_id", ""))
            if tid and tid not in self.state["completed_tasks"]:
                self.state["completed_tasks"].append(tid)
        elif event_type == "iteration_failed":
            tid = str(fields.get("task_id", ""))
            if tid and tid not in self.state["failed_tasks"]:
                self.state["failed_tasks"].append(tid)
        elif event_type == "workflow_end":
            self.state["status"] = str(fields.get("status", "completed"))
            self.state["stop_reason"] = str(fields.get("reason", ""))

        recent = list(self.state["recent_events"])
        recent.append(
            {
                "t": now_iso,
                "event": event_type,
                "task_id": event.get("task_id", ""),
                "phase": event.get("phase", ""),
                "detail": str(
                    fields.get("reason")
                    or fields.get("tool")
                    or fields.get("role")
                    or fields.get("status")
                    or ""
                )[:180],
            }
        )
        self.state["recent_events"] = recent[-20:]
        _atomic_write_json(self.progress_path, self.state)
        if self._on_update is not None:
            try:
                self._on_update(dict(event), dict(self.state))
            except Exception as exc:
                logger.debug("LiveProgressTracer on_update callback failed: %s", exc)
        return event


@dataclass(frozen=True)
class ModelRates:
    """Vertex AI Gemini pricing rates expressed in USD per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float
    cache_read_per_1m: float | None = None
    cache_write_per_1m: float | None = None
    source: str = "vertex-static"


@dataclass
class UsageRecord:
    timestamp: str
    task_id: str
    role: str
    phase: str
    attempt: int
    model_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cycles: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thoughts_tokens: int = 0
    estimated_usd: float | None = None


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def _read_field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _extract_single_usage_metadata(meta: Any) -> dict[str, int] | None:
    if meta is None:
        return None
    prompt = _safe_int(_read_field(meta, "prompt_token_count"))
    cached = _safe_int(_read_field(meta, "cached_content_token_count"))
    candidates = _safe_int(_read_field(meta, "candidates_token_count"))
    thoughts = _safe_int(_read_field(meta, "thoughts_token_count"))
    total = _safe_int(_read_field(meta, "total_token_count"))

    if not any((prompt, cached, candidates, thoughts, total)):
        return None

    uncached_input = max(0, prompt - cached)
    output_billed = candidates + thoughts
    computed_total = total or (prompt + output_billed)
    return {
        "input_tokens": uncached_input,
        "output_tokens": output_billed,
        "thoughts_tokens": thoughts,
        "cache_read_tokens": cached,
        "cache_write_tokens": 0,
        "total_tokens": computed_total,
    }


def extract_detailed_usage(result: Any) -> dict[str, int]:
    """Extract input, output (+thoughts), cached_content, total tokens, and cycles from ADK Events or usage dicts."""
    empty = {
        "input_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
        "cycles": 0,
    }
    if result is None:
        return empty

    # Prefer native ADK after_model_callback accumulation (model_usage) when cycles > 0 (zero double-counting)
    model_usage = _read_field(result, "model_usage")
    if model_usage is None:
        from agents.adk_runtime import get_agent_guard

        guard = get_agent_guard(result)
        if guard is not None:
            model_usage = _read_field(guard, "model_usage")
    if isinstance(model_usage, dict) and _safe_int(model_usage.get("cycles")) > 0:
        return extract_detailed_usage(model_usage)

    # Dict wrapping ADK events list (e.g. {"events": [...], "final_text": ...})
    if isinstance(result, dict) and isinstance(result.get("events"), list):
        return extract_detailed_usage(result["events"])

    # Pre-aggregated usage dict (e.g. from runner accumulation)
    if isinstance(result, dict) and any(
        k in result for k in ("input_tokens", "output_tokens", "cache_read_tokens", "total_tokens")
    ):
        in_tok = _safe_int(result.get("input_tokens"))
        out_tok = _safe_int(result.get("output_tokens"))
        thoughts_tok = _safe_int(result.get("thoughts_tokens"))
        cache_read = _safe_int(result.get("cache_read_tokens"))
        cache_write = _safe_int(result.get("cache_write_tokens"))
        tot_tok = _safe_int(result.get("total_tokens")) or (
            in_tok + out_tok + cache_read + cache_write
        )
        return {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thoughts_tokens": thoughts_tok,
            "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "total_tokens": tot_tok,
            "cycles": _safe_int(result.get("cycles")) or (1 if tot_tok > 0 else 0),
        }

    # Single Event / Response with usage_metadata
    direct_meta = _read_field(result, "usage_metadata")
    if direct_meta is not None:
        parsed = _extract_single_usage_metadata(direct_meta)
        if parsed is not None:
            return {**parsed, "cycles": 1}

    # List/iterable of ADK Events (e.g., collected from Runner.run_async)
    events: Iterable[Any] | None = None
    if isinstance(result, (list, tuple)):
        events = result
    elif hasattr(result, "events") and isinstance(getattr(result, "events"), (list, tuple)):
        events = getattr(result, "events")

    if events is not None:
        agg = dict(empty)
        for ev in events:
            meta = _read_field(ev, "usage_metadata")
            parsed = _extract_single_usage_metadata(meta)
            if parsed is None:
                continue
            agg["input_tokens"] += parsed["input_tokens"]
            agg["output_tokens"] += parsed["output_tokens"]
            agg["thoughts_tokens"] += parsed["thoughts_tokens"]
            agg["cache_read_tokens"] += parsed["cache_read_tokens"]
            agg["cache_write_tokens"] += parsed["cache_write_tokens"]
            agg["total_tokens"] += parsed["total_tokens"]
            agg["cycles"] += 1
        return agg

    # Direct usage_metadata object passed directly
    parsed_direct = _extract_single_usage_metadata(result)
    if parsed_direct is not None:
        return {**parsed_direct, "cycles": 1}

    return empty


def extract_usage_from_result(result: Any) -> tuple[int, int, int, int]:
    """Extract (input_tokens, output_tokens, total_tokens, cycles) safely from ADK events/results."""
    details = extract_detailed_usage(result)
    return (
        details["input_tokens"],
        details["output_tokens"],
        details["total_tokens"],
        details["cycles"],
    )


# Vertex AI Gemini pricing (USD per 1M tokens).
# Cached content reads receive a 90% discount (0.10x input rate).
_VERTEX_GEMINI_RATES: tuple[tuple[str, ModelRates], ...] = (
    (
        "gemini-4-hydrogen",
        ModelRates(
            input_per_1m=1.25,
            output_per_1m=10.00,
            cache_read_per_1m=0.125,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-4-argon",
        ModelRates(
            input_per_1m=1.25,
            output_per_1m=10.00,
            cache_read_per_1m=0.125,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-4-carbon",
        ModelRates(
            input_per_1m=1.25,
            output_per_1m=10.00,
            cache_read_per_1m=0.125,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-4-neon",
        ModelRates(
            input_per_1m=0.30,
            output_per_1m=2.50,
            cache_read_per_1m=0.03,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-3.8-flash",
        ModelRates(
            input_per_1m=0.15,
            output_per_1m=0.60,
            cache_read_per_1m=0.015,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-3.5-flash-lite",
        ModelRates(
            input_per_1m=0.075,
            output_per_1m=0.30,
            cache_read_per_1m=0.0075,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-2.5-pro",
        ModelRates(
            input_per_1m=1.25,
            output_per_1m=10.00,
            cache_read_per_1m=0.125,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-2.5-flash-lite",
        ModelRates(
            input_per_1m=0.075,
            output_per_1m=0.30,
            cache_read_per_1m=0.0075,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-2.5-flash",
        ModelRates(
            input_per_1m=0.15,
            output_per_1m=0.60,
            cache_read_per_1m=0.015,
            cache_write_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
    (
        "gemini-embedding-001",
        ModelRates(
            input_per_1m=0.006,
            output_per_1m=0.0,
            source="vertex-catalog",
        ),
    ),
)


def merge_fallback_rates(
    price_table: dict[str, ModelRates],
    model_ids: list[str] | tuple[str, ...],
) -> dict[str, ModelRates]:
    """Fill missing Vertex AI Gemini models from the static catalog; fail fast if uncatalogued."""
    merged = dict(price_table)
    missing: list[str] = []
    for model_id in model_ids:
        if not model_id or model_id in merged:
            continue
        lower = model_id.lower()
        matched = False
        for needle, fallback in _VERTEX_GEMINI_RATES:
            if needle in lower:
                merged[model_id] = fallback
                matched = True
                break
        if not matched:
            missing.append(model_id)
    if missing:
        raise RuntimeError(
            "No Vertex AI pricing defined for Gemini model(s): "
            + ", ".join(missing)
            + ". Add explicit rates to _VERTEX_GEMINI_RATES or pass a price_table."
        )
    return merged


VERTEX_AI_BILLING_SERVICE = "services/C7E2-9256-1C43"
_EXCLUDED_SKU_KEYWORDS: tuple[str, ...] = (
    "batch",
    "flex",
    "deferred",
    "off-peak",
    "priority",
    "cyber",
    "codemender",
)


def _sku_usd_per_1m(sku: Any) -> float | None:
    """Compute USD per 1M tokens from a Cloud Billing SKU's pricing_info."""
    pricing_info = getattr(sku, "pricing_info", None) or []
    for info in pricing_info:
        expr = getattr(info, "pricing_expression", None)
        tiered = getattr(expr, "tiered_rates", None) or []
        for rate in tiered:
            unit_price = getattr(rate, "unit_price", None)
            if unit_price is None:
                continue
            units = float(getattr(unit_price, "units", 0) or 0)
            nanos = float(getattr(unit_price, "nanos", 0) or 0)
            price = (units + nanos * 1e-9) * 1_000_000.0
            if price > 0:
                return round(price, 6)
    return None


def _sku_matches_location(sku: Any, location: str) -> bool:
    """Match Global SKUs when location=='global', or Regional SKUs when location!='global'."""
    desc = str(getattr(sku, "description", "") or "").lower()
    loc = (location or "global").strip().lower()
    if loc == "global":
        return "global" in desc and "regional" not in desc
    return "regional" in desc and "global" not in desc


def _fetch_live_gemini_rates(
    model_ids: list[str],
    *,
    location: str = "global",
    catalog_client: Any | None = None,
) -> dict[str, ModelRates]:
    """Query Google Cloud Billing Catalog API for live Vertex AI Gemini SKU rates."""
    if catalog_client is None:
        from google.cloud import billing_v1

        catalog_client = billing_v1.CloudCatalogClient()

    skus = list(catalog_client.list_skus(parent=VERTEX_AI_BILLING_SERVICE))

    rates_by_model: dict[str, dict[str, float]] = {mid: {} for mid in model_ids}
    for sku in skus:
        desc = str(getattr(sku, "description", "") or "")
        desc_lower = desc.lower()
        if any(kw in desc_lower for kw in _EXCLUDED_SKU_KEYWORDS):
            continue
        is_embedding_sku = (
            "large text embedding model - predictions" in desc_lower
            or "gemini embedding" in desc_lower
        )
        if not is_embedding_sku and not _sku_matches_location(sku, location):
            continue

        usd_per_1m = _sku_usd_per_1m(sku)
        if usd_per_1m is None:
            continue

        for mid in model_ids:
            mid_lower = mid.lower()
            is_embedding = "embedding" in mid_lower
            if is_embedding:
                if (
                    "large text embedding model - predictions" in desc_lower
                    or "gemini embedding" in desc_lower
                ) and "output" not in desc_lower:
                    rates_by_model[mid].setdefault("input", usd_per_1m)
                continue

            model_needle = " ".join(mid_lower.replace("-", " ").replace("_", " ").split())
            if model_needle not in desc_lower:
                continue

            if "storage" not in desc_lower and (
                "text input caching" in desc_lower
                or ("caching" in desc_lower and "input" in desc_lower)
            ):
                rates_by_model[mid].setdefault("cache_read", usd_per_1m)
            elif "text input - predictions" in desc_lower or (
                "input" in desc_lower and "predictions" in desc_lower and "caching" not in desc_lower
            ):
                rates_by_model[mid].setdefault("input", usd_per_1m)
            elif "text output - predictions" in desc_lower or (
                "output" in desc_lower and "predictions" in desc_lower
            ):
                rates_by_model[mid].setdefault("output", usd_per_1m)

    table: dict[str, ModelRates] = {}
    for mid, buckets in rates_by_model.items():
        if "embedding" in mid.lower():
            if "input" in buckets:
                table[mid] = ModelRates(
                    input_per_1m=buckets["input"],
                    output_per_1m=0.0,
                    source=f"cloud-billing-catalog:{location}",
                )
        elif "input" in buckets and "output" in buckets:
            table[mid] = ModelRates(
                input_per_1m=buckets["input"],
                output_per_1m=buckets["output"],
                cache_read_per_1m=buckets.get("cache_read"),
                cache_write_per_1m=0.0,
                source=f"cloud-billing-catalog:{location}",
            )
    return table


def load_gemini_price_table(
    model_ids: list[str] | tuple[str, ...],
    *,
    strict: bool = True,
    location: str = "global",
    catalog_client: Any | None = None,
) -> dict[str, ModelRates]:
    """Resolve live Vertex AI Gemini rates via Cloud Billing Catalog API; fail fast when strict=True."""
    unique_ids = [mid for mid in dict.fromkeys(model_ids) if mid]
    if not unique_ids:
        return {}

    try:
        table = _fetch_live_gemini_rates(
            unique_ids,
            location=location,
            catalog_client=catalog_client,
        )
    except Exception as exc:
        if strict:
            raise RuntimeError(
                f"Live Cloud Billing Catalog API pricing lookup failed ({VERTEX_AI_BILLING_SERVICE}): {exc}"
            ) from exc
        logger.warning(
            "Live Cloud Billing Catalog API lookup failed (%s); falling back to static catalog.",
            exc,
        )
        table = {}

    missing = [mid for mid in unique_ids if mid not in table]
    if missing and strict:
        raise RuntimeError(
            "Live Cloud Billing Catalog API missing Vertex AI pricing for model(s): "
            + ", ".join(missing)
            + f" (service={VERTEX_AI_BILLING_SERVICE}, location={location})."
        )
    if missing and not strict:
        return merge_fallback_rates(table, unique_ids)
    return table


class UsageTracker:
    """Collects per-role/per-phase Gemini token usage, enforces cost accounting, and writes trace summaries."""

    def __init__(
        self,
        price_per_million: dict[str, tuple[float, float] | ModelRates] | None = None,
        *,
        run_id: str | None = None,
        strict_pricing: bool = True,
    ) -> None:
        self.records: list[UsageRecord] = []
        self.strict_pricing: bool = strict_pricing
        self.run_id: str = run_id or (
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        )
        self._price_per_million: dict[str, ModelRates] = {}
        for model_id, rates in (price_per_million or {}).items():
            if isinstance(rates, ModelRates):
                self._price_per_million[model_id] = rates
            elif isinstance(rates, tuple) and len(rates) >= 2:
                in_rate = float(rates[0])
                self._price_per_million[model_id] = ModelRates(
                    input_per_1m=in_rate,
                    output_per_1m=float(rates[1]),
                    cache_read_per_1m=(
                        float(rates[2])
                        if len(rates) > 2 and rates[2] is not None
                        else round(in_rate * 0.1, 6)
                    ),
                    cache_write_per_1m=(
                        float(rates[3])
                        if len(rates) > 3 and rates[3] is not None
                        else 0.0
                    ),
                    source="manual",
                )

    def record_agent_result(
        self,
        *,
        task_id: str,
        role: str,
        phase: str,
        attempt: int,
        model_id: str,
        result: Any,
    ) -> UsageRecord:
        details = extract_detailed_usage(result)
        in_tok = details["input_tokens"]
        out_tok = details["output_tokens"]
        thoughts_tok = details["thoughts_tokens"]
        cache_read = details["cache_read_tokens"]
        cache_write = details["cache_write_tokens"]
        tot_tok = details["total_tokens"]
        cycles = details["cycles"]

        has_billed_tokens = any(
            t > 0 for t in (in_tok, out_tok, cache_read, cache_write, tot_tok)
        )
        estimated_usd: float | None = None
        if model_id in self._price_per_million:
            r = self._price_per_million[model_id]
            # Default cached_content_token_count discount is 90% off input_per_1m (0.10x).
            cache_read_rate = (
                r.cache_read_per_1m
                if r.cache_read_per_1m is not None
                else round(r.input_per_1m * 0.1, 6)
            )
            estimated_usd = round(
                (
                    in_tok * r.input_per_1m
                    + out_tok * r.output_per_1m
                    + cache_read * cache_read_rate
                    + cache_write * (r.cache_write_per_1m or 0.0)
                )
                / 1_000_000.0,
                6,
            )
        elif has_billed_tokens and self.strict_pricing:
            raise RuntimeError(
                f"Unpriced Vertex AI model '{model_id}' billed {tot_tok} tokens "
                f"(role={role}, phase={phase}). Resolve pricing before invoking Vertex AI."
            )

        rec = UsageRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            task_id=task_id,
            role=role,
            phase=phase,
            attempt=attempt,
            model_id=model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            cycles=cycles,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            thoughts_tokens=thoughts_tok,
            estimated_usd=estimated_usd,
        )
        self.records.append(rec)
        return rec

    def priced_usd_subtotal(self) -> float:
        """Return cumulative estimated USD across all recorded calls in this tracker."""
        return round(
            sum(rec.estimated_usd for rec in self.records if rec.estimated_usd is not None),
            6,
        )

    def budget_usd_subtotal(self) -> float:
        """Return cumulative USD for budget enforcement; fail fast if any billed tokens are unpriced."""
        total = 0.0
        for rec in self.records:
            if rec.estimated_usd is not None:
                total += rec.estimated_usd
            elif rec.total_tokens > 0 or rec.input_tokens > 0 or rec.output_tokens > 0:
                raise RuntimeError(
                    f"Cannot enforce budget: unpriced Vertex AI model '{rec.model_id}' "
                    f"billed {rec.total_tokens} tokens (role={rec.role}, phase={rec.phase})."
                )
        return round(total, 6)

    def record_embedding_call(
        self,
        *,
        task_id: str,
        model_id: str,
        input_tokens: int,
        phase: str = "embedding",
    ) -> UsageRecord:
        """Record a Vertex AI embedding invocation for token and budget accounting."""
        in_tok = max(0, int(input_tokens))
        estimated_usd: float | None = None
        if model_id in self._price_per_million:
            r = self._price_per_million[model_id]
            estimated_usd = round((in_tok * r.input_per_1m) / 1_000_000.0, 6)
        elif in_tok > 0 and self.strict_pricing:
            raise RuntimeError(
                f"Unpriced Vertex AI embedding model '{model_id}' billed {in_tok} tokens."
            )
        rec = UsageRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            task_id=task_id,
            role="embedder",
            phase=phase,
            attempt=1,
            model_id=model_id,
            input_tokens=in_tok,
            output_tokens=0,
            total_tokens=in_tok,
            cycles=1,
            estimated_usd=estimated_usd,
        )
        self.records.append(rec)
        return rec

    def retag_task_id(
        self,
        new_task_id: str,
        *,
        roles: tuple[str, ...] | set[str] | None = None,
    ) -> int:
        """Update task_id on recorded entries (e.g., after unique task ID allocation)."""
        updated = 0
        for rec in self.records:
            if roles is None or rec.role in roles:
                rec.task_id = new_task_id
                updated += 1
        return updated

    @staticmethod
    def _summarize_record_dicts(record_dicts: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate token usage, calls, priced subtotal, and unpriced models from serialized records."""
        by_role: dict[str, dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_thoughts = 0
        total_cache_read = 0
        total_cache_write = 0
        total_tok = 0
        total_cycles = 0
        priced_usd = 0.0
        unpriced_models: set[str] = set()

        for rec in record_dicts:
            in_tok = _safe_int(rec.get("input_tokens"))
            out_tok = _safe_int(rec.get("output_tokens"))
            thoughts_tok = _safe_int(rec.get("thoughts_tokens"))
            cache_read = _safe_int(rec.get("cache_read_tokens"))
            cache_write = _safe_int(rec.get("cache_write_tokens"))
            tot_tok = _safe_int(rec.get("total_tokens"))
            cycles = _safe_int(rec.get("cycles"))
            est_usd = rec.get("estimated_usd")
            role = str(rec.get("role") or "unknown")
            model_id = str(rec.get("model_id") or "")

            total_in += in_tok
            total_out += out_tok
            total_thoughts += thoughts_tok
            total_cache_read += cache_read
            total_cache_write += cache_write
            total_tok += tot_tok
            total_cycles += cycles
            if isinstance(est_usd, (int, float)) and not isinstance(est_usd, bool):
                priced_usd += float(est_usd)
            elif model_id:
                unpriced_models.add(model_id)

            bucket = by_role.setdefault(
                role,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "total_tokens": 0,
                    "cycles": 0,
                    "estimated_usd": 0.0,
                    "model_ids": [],
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += in_tok
            bucket["output_tokens"] += out_tok
            bucket["thoughts_tokens"] += thoughts_tok
            bucket["cache_read_tokens"] += cache_read
            bucket["cache_write_tokens"] += cache_write
            bucket["total_tokens"] += tot_tok
            bucket["cycles"] += cycles
            if isinstance(est_usd, (int, float)) and not isinstance(est_usd, bool):
                bucket["estimated_usd"] = round(bucket["estimated_usd"] + float(est_usd), 6)
            if model_id and model_id not in bucket["model_ids"]:
                bucket["model_ids"].append(model_id)

        return {
            "total_calls": len(record_dicts),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "thoughts_tokens": total_thoughts,
            "cache_read_tokens": total_cache_read,
            "cache_write_tokens": total_cache_write,
            "total_tokens": total_tok,
            "total_cycles": total_cycles,
            "priced_usd_subtotal": round(priced_usd, 6),
            "unpriced_models": sorted(unpriced_models),
            "by_role": by_role,
        }

    def summary(self) -> dict[str, Any]:
        """Aggregate token usage, calls, priced subtotal, and unpriced models."""
        return self._summarize_record_dicts([asdict(r) for r in self.records])

    def write_task_trace(
        self, reports_base_dir: Path, task_id: str, *, run_id: str | None = None
    ) -> Path:
        """Persist per-task usage records to reports/artifacts/<task_id>/usage_trace.json, merging prior runs."""
        artifacts_dir = reports_base_dir / "reports" / "artifacts" / task_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        out_path = artifacts_dir / "usage_trace.json"
        active_run_id = run_id or self.run_id

        prior_records: list[dict[str, Any]] = []
        merged_price_table: dict[str, Any] = {}
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    if isinstance(existing.get("price_table"), dict):
                        merged_price_table.update(existing["price_table"])
                    for item in existing.get("records") or []:
                        if isinstance(item, dict) and item.get("run_id") != active_run_id:
                            prior_records.append(item)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    "Could not read prior usage_trace.json at %s (%s); starting fresh.",
                    out_path,
                    exc,
                )

        current_records = [{**asdict(r), "run_id": active_run_id} for r in self.records]
        all_records = [*prior_records, *current_records]
        merged_price_table.update(
            {mid: asdict(rates) for mid, rates in self._price_per_million.items()}
        )
        run_ids = list(
            dict.fromkeys(str(r.get("run_id") or "legacy") for r in all_records)
        )
        payload = {
            "task_id": task_id,
            "run_id": active_run_id,
            "run_count": len(run_ids) if run_ids else (1 if current_records else 0),
            "summary": self._summarize_record_dicts(all_records),
            "latest_run_summary": self.summary(),
            "price_table": merged_price_table,
            "records": all_records,
        }
        _atomic_write_json(out_path, payload)
        return out_path
