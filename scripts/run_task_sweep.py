"""Run all generated tasks in full_answer (with answer) and skip_answer modes and persist statistics."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.config import PATHS
from agents.pytest_runner import (
    derive_task_session_seed,
    run_task_pytest,
    shuffle_task_directories,
)
from agents.task_metadata import _atomic_write_json


def _extract_phase_timings(junit_summary: dict[str, Any] | None) -> dict[str, float]:
    """Extract per-phase duration seconds from JUnit summary."""
    timings: dict[str, float] = {}
    if not isinstance(junit_summary, dict):
        return timings
    for case in junit_summary.get("cases", []) or []:
        if not isinstance(case, dict):
            continue
        ctx = " ".join(
            str(case.get(k) or "") for k in ("file", "classname", "name")
        )
        duration = float(case.get("time") or 0.0)
        for prefix in (
            "test_01_setup",
            "test_02_ready",
            "test_03_answer",
            "test_04_challenge",
            "test_05_check",
            "test_06_cleanup",
        ):
            if prefix in ctx:
                timings[prefix] = round(timings.get(prefix, 0.0) + duration, 2)
                break
    return timings


def _write_markdown_report(path: Path, payload: dict[str, Any]) -> None:
    s = payload["summary"]
    lines = [
        "# GCP Task Sweep Statistics (`full_answer` & `skip_answer`)",
        "",
        f"- **Generated at**: `{payload['updated_at']}`",
        f"- **Game root**: `{payload['game_root']}`",
        f"- **Total tasks**: `{s['total_tasks']}` (`completed={s['completed_tasks']}`)",
        f"- **With Answer (`full_answer`)**: `{s['full_answer_passed']}/{s['completed_tasks']}` passed ({s['full_answer_pass_rate_pct']}%), avg `{s['avg_full_answer_seconds']}s`",
        f"- **Skip Answer (`skip_answer`)**: `{s['skip_answer_passed']}/{s['completed_tasks']}` passed ({s['skip_answer_pass_rate_pct']}%), avg `{s['avg_skip_answer_seconds']}s`",
        f"- **Both Modes Passed**: `{s['both_passed']}/{s['completed_tasks']}` ({s['both_pass_rate_pct']}%)",
        f"- **Total Elapsed**: `{s['total_elapsed_seconds']}s`",
        "",
        "| # | Task ID | With Answer | Time (s) | Skip Answer | Time (s) | Both | Notes |",
        "|---:|---|:---:|---:|:---:|---:|:---:|---|",
    ]
    for idx, row in enumerate(payload["tasks"], start=1):
        fa = row["full_answer"]
        sa = row["skip_answer"]
        fa_icon = "PASS" if fa["passed"] else "FAIL"
        sa_icon = "PASS" if sa["passed"] else "FAIL"
        both_icon = "PASS" if row["both_passed"] else "FAIL"
        notes = ""
        if not fa["passed"]:
            notes = fa["reason"]
        elif not sa["passed"]:
            notes = sa["reason"]
        lines.append(
            f"| {idx} | `{row['task_id']}` | {fa_icon} | {fa['duration_seconds']:.1f} | "
            f"{sa_icon} | {sa['duration_seconds']:.1f} | {both_icon} | {notes} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_payload(
    *,
    started_at: str,
    game_root: Path,
    total_tasks: int,
    rows: list[dict[str, Any]],
    total_elapsed: float,
) -> dict[str, Any]:
    n = len(rows)
    fa_pass = sum(1 for r in rows if r["full_answer"]["passed"])
    sa_pass = sum(1 for r in rows if r["skip_answer"]["passed"])
    both_pass = sum(1 for r in rows if r["both_passed"])
    avg_fa = round(sum(r["full_answer"]["duration_seconds"] for r in rows) / n, 2) if n else 0.0
    avg_sa = round(sum(r["skip_answer"]["duration_seconds"] for r in rows) / n, 2) if n else 0.0
    return {
        "schema_version": 1,
        "started_at": started_at,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "game_root": str(game_root),
        "summary": {
            "total_tasks": total_tasks,
            "completed_tasks": n,
            "full_answer_passed": fa_pass,
            "full_answer_failed": n - fa_pass,
            "full_answer_pass_rate_pct": round((fa_pass / n) * 100, 1) if n else 0.0,
            "skip_answer_passed": sa_pass,
            "skip_answer_failed": n - sa_pass,
            "skip_answer_pass_rate_pct": round((sa_pass / n) * 100, 1) if n else 0.0,
            "both_passed": both_pass,
            "both_pass_rate_pct": round((both_pass / n) * 100, 1) if n else 0.0,
            "avg_full_answer_seconds": avg_fa,
            "avg_skip_answer_seconds": avg_sa,
            "total_elapsed_seconds": round(total_elapsed, 2),
        },
        "tasks": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all generated tasks in full_answer and skip_answer modes and save statistics."
    )
    parser.add_argument("--game-root", type=Path, default=PATHS.game_root)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=PATHS.reports_root / "reports" / "sweep_statistics.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=PATHS.reports_root / "reports" / "sweep_statistics.md",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=str, default=None)
    args = parser.parse_args()

    task_dirs = sorted(
        [
            p
            for p in args.game_root.iterdir()
            if p.is_dir() and (p / "session.json").exists() and (p / "test_05_check.py").exists()
        ],
        key=lambda p: p.name,
    )
    if args.shuffle:
        task_dirs = shuffle_task_directories(task_dirs, seed=args.seed)

    started_at = datetime.now(timezone.utc).isoformat()
    sweep_t0 = time.monotonic()
    rows: list[dict[str, Any]] = []

    for idx, task_dir in enumerate(task_dirs, start=1):
        task_id = task_dir.name
        print(f"[{idx}/{len(task_dirs)}] Running {task_id} (with_answer)...", flush=True)
        fa_t0 = time.monotonic()
        fa_res = run_task_pytest(
            task_id,
            task_dir,
            skip_answer=False,
            wrong_answer=False,
            timeout_seconds=args.timeout,
            session_seed=derive_task_session_seed(task_id, phase="answer", base_seed=args.seed),
        )
        fa_dur = round(time.monotonic() - fa_t0, 2)

        print(f"[{idx}/{len(task_dirs)}] Running {task_id} (skip_answer)...", flush=True)
        sa_t0 = time.monotonic()
        sa_res = run_task_pytest(
            task_id,
            task_dir,
            skip_answer=True,
            wrong_answer=False,
            timeout_seconds=args.timeout,
            session_seed=derive_task_session_seed(task_id, phase="skip", base_seed=args.seed),
        )
        sa_dur = round(time.monotonic() - sa_t0, 2)

        row = {
            "task_id": task_id,
            "both_passed": bool(fa_res.is_valid and sa_res.is_valid),
            "full_answer": {
                "passed": bool(fa_res.is_valid),
                "duration_seconds": fa_dur,
                "reason": fa_res.reason,
                "phase_timings": _extract_phase_timings(fa_res.junit_summary),
            },
            "skip_answer": {
                "passed": bool(sa_res.is_valid),
                "duration_seconds": sa_dur,
                "reason": sa_res.reason,
                "phase_timings": _extract_phase_timings(sa_res.junit_summary),
            },
        }
        rows.append(row)
        print(
            f"[{idx}/{len(task_dirs)}] {task_id}: "
            f"with_answer={'PASS' if fa_res.is_valid else 'FAIL'} ({fa_dur:.1f}s), "
            f"skip_answer={'PASS' if sa_res.is_valid else 'FAIL'} ({sa_dur:.1f}s)",
            flush=True,
        )

        payload = _build_payload(
            started_at=started_at,
            game_root=args.game_root,
            total_tasks=len(task_dirs),
            rows=rows,
            total_elapsed=time.monotonic() - sweep_t0,
        )
        _atomic_write_json(args.out_json, payload)
        _write_markdown_report(args.out_md, payload)

    final_payload = _build_payload(
        started_at=started_at,
        game_root=args.game_root,
        total_tasks=len(task_dirs),
        rows=rows,
        total_elapsed=time.monotonic() - sweep_t0,
    )
    _atomic_write_json(args.out_json, final_payload)
    _write_markdown_report(args.out_md, final_payload)
    s = final_payload["summary"]
    print(
        f"DONE: {s['both_passed']}/{s['total_tasks']} passed both modes "
        f"(with_answer={s['full_answer_passed']}/{s['total_tasks']}, "
        f"skip_answer={s['skip_answer_passed']}/{s['total_tasks']}) "
        f"in {s['total_elapsed_seconds']:.1f}s. Saved to {args.out_json} and {args.out_md}",
        flush=True,
    )
    return 0 if s["both_passed"] == s["total_tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
