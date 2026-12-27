from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from agents import gcp_task_validator


def _write_valid_task(task_dir: Path) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "__init__.py").write_text("", encoding="utf-8")
    (task_dir / "concept.md").write_text(
        "# Cloud Storage Bucket Concept\nLearn how Cloud Storage buckets store objects safely.",
        encoding="utf-8",
    )
    (task_dir / "challenge.md").write_text(
        "# Challenge\n\nCreate a Cloud Storage bucket named `{{bucket_name}}` with uniform bucket-level access.",
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "## Overview\n"
        "In this task you will create a Cloud Storage bucket named `{{bucket_name}}` in the Google Cloud Console.\n\n"
        "## Step-by-Step Guide (Google Cloud Console)\n"
        "1. Open the Google Cloud Console and navigate to **Cloud Storage > Buckets**.\n"
        "2. Click **Create** and enter the bucket name `{{bucket_name}}`.\n"
        "3. Under **Access control**, select **Uniform** and click **Create**.\n\n"
        "## Verify Before Submitting\n"
        "Confirm in the Google Cloud Console that `{{bucket_name}}` exists and shows Uniform access control.\n",
        encoding="utf-8",
    )
    (task_dir / "session.json").write_text(
        json.dumps(
            {
                "stack_name": "gcp-game-{{random_name()}}-{{random_number(100,999)}}",
                "answer_stack_name": "gcp-game-ans-{{random_name()}}-{{random_number(100,999)}}",
                "bucket_name": "gcp-game-bkt-{{random_name()}}-{{random_number(100,999)}}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (task_dir / "setup.tf").write_text("", encoding="utf-8")
    tf_header = (
        'variable "project_id" {}\n'
        'variable "gcp_region" {}\n'
        'provider "google" {\n'
        "  project = var.project_id\n"
        "  region  = var.gcp_region\n"
        "}\n"
    )
    (task_dir / "answer.tf").write_text(
        tf_header
        + 'resource "google_storage_bucket" "bucket" {\n'
        '  name                        = "{{bucket_name}}"\n'
        '  location                    = "US"\n'
        "  force_destroy               = true\n"
        "  uniform_bucket_level_access = true\n"
        "}\n",
        encoding="utf-8",
    )
    (task_dir / "wrong_answer.tf").write_text(
        tf_header
        + 'resource "google_storage_bucket" "bucket" {\n'
        '  name                        = "{{bucket_name}}"\n'
        '  location                    = "US"\n'
        "  force_destroy               = true\n"
        "  uniform_bucket_level_access = false\n"
        "}\n",
        encoding="utf-8",
    )
    (task_dir / "test_01_setup.py").write_text(
        "from helper.gcp_tf_helper import deploy_setup\n\ndef test_setup(json_input):\n    deploy_setup(json_input)\n",
        encoding="utf-8",
    )
    (task_dir / "test_02_ready.py").write_text(
        "from helper.gcp_tf_helper import wait_setup_ready\n\ndef test_ready(json_input):\n    wait_setup_ready(json_input)\n",
        encoding="utf-8",
    )
    (task_dir / "test_03_answer.py").write_text(
        "from helper.gcp_tf_helper import deploy_answer\n\ndef test_answer(json_input):\n    deploy_answer(json_input)\n",
        encoding="utf-8",
    )
    (task_dir / "test_05_check.py").write_text(
        "from google.cloud import storage\n\n"
        "def test_check(json_input):\n"
        "    client = storage.Client(project=json_input['project_id'])\n"
        "    bucket = client.get_bucket(json_input['bucket_name'])\n"
        "    assert bucket.iam_configuration.uniform_bucket_level_access_enabled\n",
        encoding="utf-8",
    )
    (task_dir / "test_06_cleanup.py").write_text(
        "from google.api_core.exceptions import NotFound\n"
        "from google.cloud import storage\n"
        "from helper.gcp_tf_helper import destroy_task_infra\n\n"
        "def test_cleanup(json_input):\n"
        "    destroy_task_infra(json_input)\n"
        "    client = storage.Client(project=json_input['project_id'])\n"
        "    try:\n"
        "        client.get_bucket(json_input['bucket_name']).delete(force=True)\n"
        "    except NotFound:\n"
        "        pass\n",
        encoding="utf-8",
    )


def test_validate_task_directory_passes_with_mocked_terraform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "001_gcs_uniform_beginner"
    _write_valid_task(task_dir)

    monkeypatch.setattr(gcp_task_validator.shutil, "which", lambda name: "/usr/bin/terraform")
    monkeypatch.setattr(
        gcp_task_validator.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""),
    )

    res = gcp_task_validator.validate_task_directory(task_dir.name, task_dir)
    assert res.is_valid is True, res.reason

    local_res = gcp_task_validator.validate_task_local(str(task_dir))
    assert local_res["is_valid"] is True


def test_validate_task_directory_rejects_gcloud_cli_in_instruction_and_bad_tf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "002_bad_task"
    _write_valid_task(task_dir)
    (task_dir / "instruction.md").write_text(
        "## Overview\nRun `gcloud storage buckets create gs://{{bucket_name}}`.\n"
        "## Step-by-Step Guide (Google Cloud Console)\n1. Open Console.\n"
        "## Verify Before Submitting\nCheck {{bucket_name}}.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(gcp_task_validator.shutil, "which", lambda name: None)
    res = gcp_task_validator.validate_task_directory(task_dir.name, task_dir)
    assert res.is_valid is False
    assert "CLI" in res.reason or "too short" in res.reason


def test_validate_task_directory_allows_project_service_in_create_setup_tf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "003_create_with_api"
    _write_valid_task(task_dir)
    (task_dir / "setup.tf").write_text(
        'variable "project_id" {}\n'
        'variable "gcp_region" {}\n'
        'provider "google" {\n'
        "  project = var.project_id\n"
        "  region  = var.gcp_region\n"
        "}\n"
        'resource "google_project_service" "storage_api" {\n'
        "  project            = var.project_id\n"
        '  service            = "storage.googleapis.com"\n'
        "  disable_on_destroy = false\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gcp_task_validator.shutil, "which", lambda name: "/usr/bin/terraform")
    monkeypatch.setattr(
        gcp_task_validator.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr=""),
    )
    res = gcp_task_validator.validate_task_directory(task_dir.name, task_dir)
    assert res.is_valid is True, res.reason

    # If disable_on_destroy is true, validator must reject it
    (task_dir / "setup.tf").write_text(
        'variable "project_id" {}\n'
        'variable "gcp_region" {}\n'
        'provider "google" {\n'
        "  project = var.project_id\n"
        "  region  = var.gcp_region\n"
        "}\n"
        'resource "google_project_service" "storage_api" {\n'
        "  project            = var.project_id\n"
        '  service            = "storage.googleapis.com"\n'
        "  disable_on_destroy = true\n"
        "}\n",
        encoding="utf-8",
    )
    bad_res = gcp_task_validator.validate_task_directory(task_dir.name, task_dir)
    assert bad_res.is_valid is False
    assert "disable_on_destroy = false" in bad_res.reason
