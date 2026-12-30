"""Google ADK MCP toolset helpers (Filesystem and Google Developer Knowledge)."""
from __future__ import annotations

from collections.abc import Sequence
import logging
import os
from typing import Any

from google.adk.tools.mcp_tool.mcp_session_manager import (
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters

from agents.config import ADK_CONFIG, PATHS

logger = logging.getLogger(__name__)

GOOGLE_DOCS_MCP_URL = "https://developerknowledge.googleapis.com/mcp"
GOOGLE_DOCS_ALLOWED_TOOLS: tuple[str, ...] = (
    "search_documents",
    "get_documents",
    "answer_query",
)


def _resolve_google_docs_headers(api_key: str | None = None) -> dict[str, str]:
    """Build auth headers for Google Developer Knowledge MCP (API key or ADC Bearer token)."""
    resolved_key = (
        api_key
        if api_key is not None
        else os.getenv("GOOGLE_DEVELOPER_KNOWLEDGE_API_KEY", "").strip()
    )
    if resolved_key:
        return {"X-Goog-Api-Key": resolved_key}

    try:
        import google.auth
        from google.auth.transport.requests import Request

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not creds.valid:
            creds.refresh(Request())
        if getattr(creds, "token", None):
            headers = {"Authorization": f"Bearer {creds.token}"}
            quota_project = (getattr(ADK_CONFIG, "project_id", "") or "").strip()
            if quota_project:
                headers["X-Goog-User-Project"] = quota_project
            return headers
    except Exception as exc:
        logger.debug("ADC Bearer token unavailable for Google Docs MCP: %s", exc)
    return {}


def create_filesystem_mcp_toolset(root_dir: str | None = None) -> McpToolset:
    """Create an ADK McpToolset rooted at the target rule repository parent directory."""
    target_root = root_dir or str(PATHS.tests_root.parent)
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command="npx",
                args=["-y", "@modelcontextprotocol/server-filesystem", target_root],
            )
        )
    )


def create_google_docs_mcp_toolset(
    url: str | None = None,
    allowed_tools: tuple[str, ...] = GOOGLE_DOCS_ALLOWED_TOOLS,
    api_key: str | None = None,
) -> McpToolset:
    """Create an ADK Streamable HTTP McpToolset for Google Developer Knowledge MCP.

    Uses ``header_provider`` when authenticating via ADC Bearer tokens so expired
    ~1-hour OAuth tokens are refreshed automatically on long multi-hour sweeps.
    """
    target_url = url or GOOGLE_DOCS_MCP_URL
    resolved_key = (
        api_key
        if api_key is not None
        else os.getenv("GOOGLE_DEVELOPER_KNOWLEDGE_API_KEY", "").strip()
    )
    if resolved_key:
        return McpToolset(
            connection_params=StreamableHTTPConnectionParams(
                url=target_url,
                headers={"X-Goog-Api-Key": resolved_key},
            ),
            tool_filter=list(allowed_tools),
        )

    def _dynamic_headers(_context: Any = None) -> dict[str, str]:
        return _resolve_google_docs_headers(api_key="")

    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(url=target_url),
        header_provider=_dynamic_headers,
        tool_filter=list(allowed_tools),
    )


def optional_google_docs_toolsets(
    *,
    enabled: bool = True,
    url: str | None = None,
) -> list[McpToolset]:
    """Return [Google Docs McpToolset] when enabled, or [] on error/disabled."""
    if not enabled:
        return []
    try:
        return [create_google_docs_mcp_toolset(url=url)]
    except Exception as exc:
        logger.warning(
            "Google Developer Knowledge MCP (%s) unavailable (%s); continuing without it.",
            url or GOOGLE_DOCS_MCP_URL,
            exc,
        )
        return []


def create_builder_toolsets(
    *,
    root_dir: str | None = None,
    enable_google_docs: bool = True,
) -> list[McpToolset]:
    """Build the standard list of ADK McpToolsets for Generator and Fixer agents."""
    toolsets: list[McpToolset] = [create_filesystem_mcp_toolset(root_dir=root_dir)]
    toolsets.extend(optional_google_docs_toolsets(enabled=enable_google_docs))
    return toolsets


async def close_mcp_toolsets(toolsets: Sequence[Any]) -> None:
    """Safely close all attached McpToolset instances after an agent run."""
    for toolset in toolsets:
        close_fn = getattr(toolset, "close", None)
        if callable(close_fn):
            try:
                await close_fn()
            except Exception as exc:
                logger.debug("Ignoring MCP toolset close error: %s", exc)
