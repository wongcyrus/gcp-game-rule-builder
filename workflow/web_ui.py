"""Lightweight FastAPI + uvicorn Live Web UI for monitoring GCP Game Rule Builder runs."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import socket
import threading
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

logger = logging.getLogger(__name__)

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GCP Game Rule Builder — Live Dashboard</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a2e;
      --border: #232d4b;
      --text: #e6ecff;
      --muted: #8b98be;
      --accent: #4f8cff;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 20px; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text);
    }
    .container { max-width: 1200px; margin: 0 auto; display: grid; gap: 16px; }
    .header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px;
    }
    .title { font-size: 1.2rem; font-weight: 700; display: flex; align-items: center; gap: 10px; }
    .badge {
      font-size: 0.78rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
      background: #1e293b; color: var(--accent); text-transform: uppercase;
    }
    .badge.running { background: rgba(79,140,255,0.18); color: #7db0ff; }
    .badge.completed { background: rgba(34,197,94,0.18); color: var(--green); }
    .badge.failed, .badge.error, .badge.budget_exceeded { background: rgba(239,68,68,0.18); color: var(--red); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
    }
    .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .value { font-size: 1.15rem; font-weight: 600; margin-top: 6px; word-break: break-word; }
    .budget-bar {
      width: 100%; height: 10px; background: #1c2541; border-radius: 999px; overflow: hidden; margin-top: 10px;
    }
    .budget-fill { height: 100%; background: linear-gradient(90deg, var(--green), var(--accent)); transition: width 0.3s ease; }
    .budget-fill.warn { background: linear-gradient(90deg, var(--amber), var(--red)); }
    .lists { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 780px) { .lists { grid-template-columns: 1fr; } }
    ul.chips { list-style: none; padding: 0; margin: 10px 0 0; display: flex; flex-wrap: wrap; gap: 8px; }
    ul.chips li {
      font-size: 0.82rem; padding: 4px 10px; border-radius: 8px; background: #1a233d; border: 1px solid var(--border);
    }
    ul.chips.ok li { border-color: rgba(34,197,94,0.4); color: #86efac; }
    ul.chips.err li { border-color: rgba(239,68,68,0.4); color: #fca5a5; }
    .events {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }
    .event-list {
      margin-top: 10px; max-height: 420px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82rem; display: flex; flex-direction: column; gap: 6px;
    }
    .ev-row {
      display: grid; grid-template-columns: 90px 120px 140px 1fr; gap: 10px;
      padding: 6px 10px; border-radius: 8px; background: #0f1629; border: 1px solid #1b2440;
    }
    .ev-time { color: var(--muted); }
    .ev-type { font-weight: 600; color: var(--accent); }
    .ev-type.model_turn { color: #c084fc; }
    .ev-type.tool_start, .ev-type.tool_end { color: #38bdf8; }
    .ev-type.phase_start, .ev-type.phase_end { color: #fbbf24; }
    .ev-type.iteration_success { color: var(--green); }
    .ev-type.iteration_failed, .ev-type.tool_error { color: var(--red); }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="title">
        <span>GCP Game Rule Builder</span>
        <span id="statusBadge" class="badge running">starting</span>
      </div>
      <div style="color: var(--muted); font-size: 0.9rem;">
        Elapsed: <strong id="elapsed" style="color: var(--text);">0.0s</strong>
        &nbsp;|&nbsp; Agent Calls: <strong id="agentCalls" style="color: var(--text);">0</strong>
        &nbsp;|&nbsp; Tokens: <strong id="totalTokens" style="color: var(--text);">0</strong>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="label">Iteration</div>
        <div id="iterationVal" class="value">0 / 0</div>
      </div>
      <div class="card">
        <div class="label">Current Task</div>
        <div id="taskVal" class="value">—</div>
      </div>
      <div class="card">
        <div class="label">Phase / Role / Tool</div>
        <div id="phaseVal" class="value">starting</div>
      </div>
      <div class="card">
        <div class="label">USD Budget</div>
        <div id="budgetVal" class="value">$0.0000 / $50.00</div>
        <div class="budget-bar"><div id="budgetFill" class="budget-fill" style="width: 0%;"></div></div>
      </div>
    </div>

    <div class="lists">
      <div class="card">
        <div class="label">Completed Tasks (<span id="okCount">0</span>)</div>
        <ul id="okList" class="chips ok"></ul>
      </div>
      <div class="card">
        <div class="label">Failed Tasks (<span id="errCount">0</span>)</div>
        <ul id="errList" class="chips err"></ul>
      </div>
    </div>

    <div class="events">
      <div class="label">Live Trace Stream (trace_events.jsonl)</div>
      <div id="eventList" class="event-list"></div>
    </div>
  </div>

  <script>
    function esc(s) {
      return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    async function refresh() {
      try {
        const [pRes, eRes] = await Promise.all([fetch('/api/progress'), fetch('/api/events?limit=80')]);
        if (pRes.ok) {
          const p = await pRes.json();
          const st = p.status || 'running';
          const badge = document.getElementById('statusBadge');
          badge.textContent = st;
          badge.className = 'badge ' + st;
          document.getElementById('elapsed').textContent = (p.elapsed_seconds ?? 0).toFixed(1) + 's';
          document.getElementById('agentCalls').textContent = p.total_agent_calls ?? 0;
          document.getElementById('totalTokens').textContent = (p.cumulative_tokens ?? 0).toLocaleString();
          document.getElementById('iterationVal').textContent = `${p.current_iteration ?? 0} / ${p.max_iterations ?? 0}`;
          document.getElementById('taskVal').textContent = p.current_task_id || p.current_topic || '—';
          const parts = [p.current_phase || '—', p.current_role || '', p.current_tool || ''].filter(Boolean);
          document.getElementById('phaseVal').textContent = parts.join(' · ');

          const usd = Number(p.cumulative_usd ?? 0);
          const cap = Number(p.max_cost_usd ?? 50);
          document.getElementById('budgetVal').textContent = `$${usd.toFixed(4)} / $${cap.toFixed(2)}`;
          const pct = cap > 0 ? Math.min(100, (usd / cap) * 100) : 0;
          const fill = document.getElementById('budgetFill');
          fill.style.width = pct.toFixed(1) + '%';
          fill.className = 'budget-fill' + (pct >= 80 ? ' warn' : '');

          const ok = p.completed_tasks || [];
          const err = p.failed_tasks || [];
          document.getElementById('okCount').textContent = ok.length;
          document.getElementById('errCount').textContent = err.length;
          document.getElementById('okList').innerHTML = ok.map(t => `<li>${esc(t)}</li>`).join('');
          document.getElementById('errList').innerHTML = err.map(t => `<li>${esc(t)}</li>`).join('');
        }
        if (eRes.ok) {
          const data = await eRes.json();
          const rows = (data.events || []).slice().reverse().map(ev => {
            const t = (ev.timestamp || '').slice(11, 19);
            const et = ev.event || 'event';
            const ctx = [ev.task_id, ev.phase, ev.role, ev.tool].filter(Boolean).join(' / ');
            const detail = ev.reason || ev.status || (ev.total_tokens ? `${ev.total_tokens} tok ($${Number(ev.estimated_usd || 0).toFixed(4)})` : '');
            return `<div class="ev-row">
              <span class="ev-time">${esc(t)}</span>
              <span class="ev-type ${esc(et)}">${esc(et)}</span>
              <span>${esc(ctx)}</span>
              <span>${esc(detail)}</span>
            </div>`;
          }).join('');
          document.getElementById('eventList').innerHTML = rows;
        }
      } catch (err) {
        console.debug('Dashboard poll error:', err);
      }
    }
    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"""


def create_web_ui_app(
    reports_root: Path,
    *,
    max_cost_usd: float = 50.0,
) -> FastAPI:
    """Create the FastAPI application serving the Live Workflow Dashboard and JSON APIs."""
    app = FastAPI(title="GCP Game Rule Builder Live UI")
    reports_dir = Path(reports_root) / "reports"
    progress_path = reports_dir / "live_progress.json"
    events_path = reports_dir / "trace_events.jsonl"

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/api/progress")
    async def api_progress() -> JSONResponse:
        payload: dict[str, Any] = {
            "status": "starting",
            "elapsed_seconds": 0.0,
            "current_iteration": 0,
            "max_iterations": 0,
            "current_task_id": "",
            "current_topic": "",
            "current_phase": "starting",
            "current_role": "",
            "current_tool": "",
            "completed_tasks": [],
            "failed_tasks": [],
            "total_agent_calls": 0,
            "cumulative_tokens": 0,
            "cumulative_usd": 0.0,
            "max_cost_usd": max_cost_usd,
        }
        if progress_path.is_file():
            try:
                loaded = json.loads(progress_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload.update(loaded)
            except Exception as exc:
                logger.debug("Failed to read live_progress.json: %s", exc)
        payload["max_cost_usd"] = max_cost_usd
        return JSONResponse(content=payload)

    @app.get("/api/events")
    async def api_events(limit: int = Query(default=100, ge=1, le=500)) -> JSONResponse:
        events: list[dict[str, Any]] = []
        if events_path.is_file():
            try:
                lines = events_path.read_text(encoding="utf-8").splitlines()
                for line in lines[-limit:]:
                    if not line.strip():
                        continue
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            events.append(parsed)
                    except json.JSONDecodeError:
                        continue
            except Exception as exc:
                logger.debug("Failed to read trace_events.jsonl: %s", exc)
        return JSONResponse(content={"events": events})

    return app


@dataclass
class LiveWebUiHandle:
    """Handle for a background uvicorn Live Web UI server."""

    url: str
    host: str
    port: int
    server: uvicorn.Server
    thread: threading.Thread

    def stop(self, timeout_seconds: float = 3.0) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=timeout_seconds)


def _find_available_port(host: str, preferred_port: int, attempts: int = 10) -> int | None:
    for candidate in range(preferred_port, preferred_port + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return None


def start_live_web_ui(
    reports_root: Path,
    *,
    max_cost_usd: float = 50.0,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> LiveWebUiHandle | None:
    """Start the Live Web UI in a daemon thread; returns None if no port can be bound."""
    bound_port = _find_available_port(host, int(port))
    if bound_port is None:
        logger.warning(
            "Could not bind Live Web UI on %s:%s-%s; continuing without Web UI.",
            host,
            port,
            int(port) + 9,
        )
        return None
    if bound_port != int(port):
        logger.info(
            "Preferred Web UI port %s is in use; using %s instead.",
            port,
            bound_port,
        )

    app = create_web_ui_app(reports_root, max_cost_usd=max_cost_usd)
    config = uvicorn.Config(
        app,
        host=host,
        port=bound_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="gcp-rule-builder-web-ui",
        daemon=True,
    )
    thread.start()
    url = f"http://{host}:{bound_port}"
    return LiveWebUiHandle(
        url=url,
        host=host,
        port=bound_port,
        server=server,
        thread=thread,
    )
