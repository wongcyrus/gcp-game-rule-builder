from __future__ import annotations

import pytest

from agents import mcp_tools


def test_create_filesystem_and_google_docs_toolsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_DEVELOPER_KNOWLEDGE_API_KEY", "test-api-key")

    fs_ts = mcp_tools.create_filesystem_mcp_toolset(root_dir="/tmp/repo")
    docs_ts = mcp_tools.create_google_docs_mcp_toolset()

    assert fs_ts._connection_params.server_params.command == "npx"
    assert "/tmp/repo" in fs_ts._connection_params.server_params.args
    assert docs_ts._connection_params.url == mcp_tools.GOOGLE_DOCS_MCP_URL
    assert docs_ts._connection_params.headers == {"X-Goog-Api-Key": "test-api-key"}
    assert docs_ts.tool_filter == list(mcp_tools.GOOGLE_DOCS_ALLOWED_TOOLS)
    assert not hasattr(mcp_tools, "create_terraform_mcp_toolset")


def test_optional_toolsets_disabled_and_builder_toolsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert mcp_tools.optional_google_docs_toolsets(enabled=False) == []

    monkeypatch.setattr(
        mcp_tools,
        "create_google_docs_mcp_toolset",
        lambda url=None: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert mcp_tools.optional_google_docs_toolsets(enabled=True) == []

    bundle = mcp_tools.create_builder_toolsets(
        root_dir="/tmp/repo",
        enable_google_docs=False,
    )
    assert len(bundle) == 1


@pytest.mark.asyncio
async def test_close_mcp_toolsets_handles_errors() -> None:
    closed: list[str] = []

    class GoodToolset:
        async def close(self) -> None:
            closed.append("good")

    class BadToolset:
        async def close(self) -> None:
            raise RuntimeError("close failed")

    await mcp_tools.close_mcp_toolsets([GoodToolset(), BadToolset(), object()])
    assert closed == ["good"]


def test_resolve_google_docs_headers_includes_user_project_with_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import google.auth

    monkeypatch.delenv("GOOGLE_DEVELOPER_KNOWLEDGE_API_KEY", raising=False)

    class FakeCreds:
        valid = True
        token = "adc-bearer-token"

        def refresh(self, req):
            pass

    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (FakeCreds(), "proj-a"))
    headers = mcp_tools._resolve_google_docs_headers()
    assert headers["Authorization"] == "Bearer adc-bearer-token"
    assert headers["X-Goog-User-Project"] == mcp_tools.ADK_CONFIG.project_id


def test_create_google_docs_mcp_toolset_uses_dynamic_header_provider_for_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_DEVELOPER_KNOWLEDGE_API_KEY", raising=False)

    tokens = iter(["token-1", "token-2"])

    monkeypatch.setattr(
        mcp_tools,
        "_resolve_google_docs_headers",
        lambda api_key=None: {"Authorization": f"Bearer {next(tokens)}"},
    )

    ts = mcp_tools.create_google_docs_mcp_toolset()
    assert ts._connection_params.headers is None
    assert ts._header_provider is not None
    assert ts._header_provider(None) == {"Authorization": "Bearer token-1"}
    assert ts._header_provider(None) == {"Authorization": "Bearer token-2"}
