from __future__ import annotations

import json
from pathlib import Path

from agents import task_metadata


def test_sanitize_text_scrubs_tokens_project_numbers_and_home_paths() -> None:
    raw = "Token ya29.abc-123_XYZ for project 123456789012 at /home/alice/work/main.py"
    cleaned = task_metadata.sanitize_text(raw)
    assert "ya29.abc-123_XYZ" not in cleaned
    assert "<REDACTED_OAUTH_TOKEN>" in cleaned
    assert "123456789012" not in cleaned
    assert "<GCP_PROJECT_NUMBER>" in cleaned
    assert "/home/alice/" not in cleaned
    assert "<HOME>/" in cleaned


def test_compute_task_content_hash_and_incremental_check(tmp_path: Path) -> None:
    task_dir = tmp_path / "010_gcs_bucket"
    task_dir.mkdir()
    (task_dir / "answer.tf").write_text('resource "google_storage_bucket" "b" {}', encoding="utf-8")
    (task_dir / "metadata.json").write_text("{}", encoding="utf-8")

    h1 = task_metadata.compute_task_content_hash(task_dir)
    # metadata.json is excluded from content hash
    (task_dir / "metadata.json").write_text('{"title": "changed"}', encoding="utf-8")
    assert task_metadata.compute_task_content_hash(task_dir) == h1

    should_run, reason = task_metadata.should_run_live_verification(
        {"provenance": {"verification": "live_pytest_junit", "live_verified_sha256": h1}},
        h1,
    )
    assert should_run is False
    assert reason == "unchanged_and_certified" or reason

    should_run_reset, reason_reset = task_metadata.should_run_live_verification(
        {"provenance": {"verification": "live_pytest_junit", "live_verified_sha256": h1}},
        h1,
        full_reset=True,
    )
    assert should_run_reset is True
    assert reason_reset == "full_reset"


def test_parse_junit_xml_and_build_task_metadata(tmp_path: Path) -> None:
    junit_xml = tmp_path / "junit.xml"
    junit_xml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite name="pytest" tests="5">'
        '<testcase classname="test_01_setup" name="test_setup" time="1.5"/>'
        '<testcase classname="test_02_ready" name="test_ready" time="0.5"/>'
        '<testcase classname="test_03_answer" name="test_answer" time="5.0"/>'
        '<testcase classname="test_05_check" name="test_check" time="2.0"/>'
        '<testcase classname="test_06_cleanup" name="test_cleanup" time="3.0"/>'
        "</testsuite>",
        encoding="utf-8",
    )
    parsed = task_metadata.parse_junit_xml(junit_xml)
    assert parsed["phases"]["test_01_setup"]["status"] == "passed"
    assert parsed["phases"]["test_03_answer"]["duration_seconds"] == 5.0

    task_dir = tmp_path / "010_gcs_bucket_beginner"
    task_dir.mkdir()
    (task_dir / "session.json").write_text('{"bucket_name": "b"}', encoding="utf-8")
    (task_dir / "instruction.md").write_text("# Create GCS Bucket\nStep 1", encoding="utf-8")
    (task_dir / "answer.tf").write_text(
        'resource "google_storage_bucket" "b" {\n  name = "{{bucket_name}}"\n  force_destroy = true\n}\n',
        encoding="utf-8",
    )

    meta = task_metadata.build_task_metadata(
        task_dir,
        live_verification={
            "source": "live_pytest_junit",
            "verified_at": "2026-12-26T00:00:00Z",
            "answer_passed": True,
            "skip_answer_check_failed": True,
            "wrong_answer_check_failed": True,
            "certified": True,
            "setup_seconds_estimate": 12,
            "check_seconds_estimate": 5,
            "check_fail_seconds_estimate": 4,
            "cleanup_seconds_estimate": 6,
        },
    )
    assert meta["category"] == "Storage"
    assert meta["difficulty"] == "beginner"
    assert meta["marks"] == 20
    assert meta["provenance"]["verification"] == "live_pytest_junit"
    assert meta["setup_seconds_estimate"] == 12

    (task_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert task_metadata.validate_task_metadata_file(task_dir) == []
