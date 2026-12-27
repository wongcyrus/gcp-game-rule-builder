from __future__ import annotations

import hcl2

from agents.gcp_policy import (
    ALLOWED_REGIONS,
    CURRICULUM_APIS,
    FORBIDDEN_TF_RESOURCE_TYPES,
    check_gcp_tf_policy,
    format_concise_policy_prompt,
)


def test_policy_constants_present() -> None:
    assert "us-central1" in ALLOWED_REGIONS
    assert "storage.googleapis.com" in CURRICULUM_APIS
    assert "google_project_service" not in FORBIDDEN_TF_RESOURCE_TYPES
    assert "google_project_services" in FORBIDDEN_TF_RESOURCE_TYPES
    assert "google_project_iam_policy" in FORBIDDEN_TF_RESOURCE_TYPES
    assert "google_project_iam_binding" in FORBIDDEN_TF_RESOURCE_TYPES
    assert "google_kms_key_ring" in FORBIDDEN_TF_RESOURCE_TYPES
    assert "google_kms_crypto_key" in FORBIDDEN_TF_RESOURCE_TYPES


def test_check_gcp_tf_policy_accepts_compliant_hcl() -> None:
    tf_text = """
    resource "google_project_service" "storage_api" {
      project                    = var.project_id
      service                    = "storage.googleapis.com"
      disable_on_destroy         = false
      disable_dependent_services = false
    }

    resource "google_compute_network" "vpc" {
      name                    = "gcp-game-vpc-123"
      auto_create_subnetworks = false
    }

    resource "google_storage_bucket" "bucket" {
      name          = "gcp-game-bucket-123"
      location      = "US"
      force_destroy = true
    }

    resource "google_bigquery_dataset" "ds" {
      dataset_id                 = "gcp_game_ds_123"
      delete_contents_on_destroy = true
    }

    resource "google_compute_instance" "vm" {
      name                      = "gcp-game-vm-123"
      machine_type              = "e2-micro"
      zone                      = "us-central1-a"
      allow_stopping_for_update = true
      boot_disk {
        initialize_params {
          size = 20
        }
      }
    }

    resource "google_service_account" "sa" {
      account_id = "gcp-game-sa-123"
    }

    resource "google_project_iam_member" "sa_role" {
      project = var.project_id
      role    = "roles/storage.objectViewer"
      member  = "serviceAccount:${google_service_account.sa.email}"
    }
    """
    parsed = hcl2.loads(tf_text)
    violations = check_gcp_tf_policy(parsed, difficulty="beginner")
    assert violations == []


def test_check_gcp_tf_policy_rejects_forbidden_and_unsafe_resources() -> None:
    tf_text = """
    resource "google_project_service" "api" {
      service                    = "pubsub.googleapis.com"
      disable_on_destroy         = true
      disable_dependent_services = true
    }

    resource "google_project_services" "bulk_api" {
      services = ["pubsub.googleapis.com"]
    }

    resource "google_project_iam_policy" "wipe" {
      project     = var.project_id
      policy_data = "{}"
    }

    resource "google_kms_crypto_key" "perm" {
      name     = "perm-key"
      key_ring = "kr"
    }

    resource "google_compute_network" "auto_vpc" {
      name                    = "bad-vpc"
      auto_create_subnetworks = true
    }

    resource "google_storage_bucket" "locked" {
      name          = "bad-bucket"
      location      = "US"
      force_destroy = false
      retention_policy {
        retention_period = 100
        is_locked        = true
      }
    }

    resource "google_bigquery_dataset" "ds" {
      dataset_id = "bad_ds"
    }

    resource "google_sql_database_instance" "sql" {
      name                = "bad-sql"
      database_version    = "POSTGRES_15"
      deletion_protection = true
    }

    resource "google_compute_instance" "big_vm" {
      name         = "big-vm"
      machine_type = "n2-standard-64"
      boot_disk {
        initialize_params {
          size = 250
        }
      }
    }

    resource "google_service_account" "short_sa" {
      account_id = "ab"
    }
    """
    parsed = hcl2.loads(tf_text)
    violations = check_gcp_tf_policy(parsed, difficulty="beginner")
    joined = "\n".join(violations)
    assert "disable_on_destroy = false" in joined
    assert "disable_dependent_services" in joined
    assert "google_project_services" in joined
    assert "google_project_iam_policy" in joined
    assert "google_kms_crypto_key" in joined
    assert "auto_create_subnetworks = false" in joined
    assert "force_destroy = true" in joined
    assert "is_locked = true" in joined
    assert "delete_contents_on_destroy = true" in joined
    assert "restricted to ADVANCED tasks" in joined
    assert "deletion_protection = false" in joined
    assert "allow_stopping_for_update = true" in joined
    assert "n2-standard-64" in joined
    assert "250GB exceeds max 100GB" in joined
    assert "6-30 characters" in joined


def test_check_gcp_tf_policy_allows_sql_in_advanced_when_deletion_protection_false() -> None:
    tf_text = """
    resource "google_sql_database_instance" "sql" {
      name                = "adv-sql"
      database_version    = "POSTGRES_15"
      deletion_protection = false
    }
    """
    parsed = hcl2.loads(tf_text)
    assert check_gcp_tf_policy(parsed, difficulty="advanced") == []


def test_format_concise_policy_prompt() -> None:
    prompt = format_concise_policy_prompt()
    assert "google_project_service" in prompt
    assert "disable_on_destroy = false" in prompt
    assert "force_destroy = true" in prompt
    assert "us-central1" in prompt
