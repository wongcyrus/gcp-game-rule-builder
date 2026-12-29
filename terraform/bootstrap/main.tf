terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.0.0"
    }
  }
}

resource "google_project" "project_b" {
  count               = var.create_project_b ? 1 : 0
  name                = var.project_b_name
  project_id          = var.project_b_id
  billing_account     = var.billing_account
  org_id              = var.org_id != "" ? var.org_id : null
  folder_id           = var.folder_id != "" ? var.folder_id : null
  auto_create_network = true
  deletion_policy     = "DELETE"

  lifecycle {
    precondition {
      condition     = trimspace(var.project_b_id) != "" && trimspace(var.billing_account) != ""
      error_message = "Both project_b_id and billing_account must be set when create_project_b = true."
    }
  }
}

locals {
  resolved_project_b_id = var.create_project_b ? google_project.project_b[0].project_id : var.project_b_id

  project_a_apis = toset([
    "aiplatform.googleapis.com",
    "cloudbilling.googleapis.com",
    "developerknowledge.googleapis.com",
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ])

  project_b_core_apis = toset([
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ])

  # Full set of GCP lab APIs used by generated tasks across game01/game02/game03
  project_b_sandbox_apis = toset([
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "iam.googleapis.com",
    "storage.googleapis.com",
    "pubsub.googleapis.com",
    "bigquery.googleapis.com",
    "compute.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "cloudscheduler.googleapis.com",
    "cloudtasks.googleapis.com",
    "eventarc.googleapis.com",
    "workflows.googleapis.com",
    "firestore.googleapis.com",
  ])

  project_b_apis = (
    local.resolved_project_b_id == ""
    ? toset([])
    : (var.enable_all_sandbox_apis ? local.project_b_sandbox_apis : local.project_b_core_apis)
  )
}

resource "google_project_service" "project_a_apis" {
  for_each                   = local.project_a_apis
  project                    = var.project_a_id
  service                    = each.value
  disable_on_destroy         = false
  disable_dependent_services = false
}

resource "google_project_service" "project_b_apis" {
  for_each                   = local.project_b_apis
  project                    = local.resolved_project_b_id
  service                    = each.value
  disable_on_destroy         = false
  disable_dependent_services = false
  depends_on                 = [google_project.project_b]
}

resource "google_project_iam_member" "project_b_grader_editor" {
  count      = local.resolved_project_b_id != "" && var.grader_member != "" ? 1 : 0
  project    = local.resolved_project_b_id
  role       = "roles/editor"
  member     = var.grader_member
  depends_on = [google_project_service.project_b_apis]
}

resource "google_project_iam_member" "project_b_grader_iam_admin" {
  count      = local.resolved_project_b_id != "" && var.grader_member != "" && var.grant_project_b_iam_admin ? 1 : 0
  project    = local.resolved_project_b_id
  role       = "roles/resourcemanager.projectIamAdmin"
  member     = var.grader_member
  depends_on = [google_project_service.project_b_apis]
}

resource "google_firestore_database" "project_b_default" {
  count           = local.resolved_project_b_id != "" && var.init_firestore_default_db ? 1 : 0
  project         = local.resolved_project_b_id
  name            = "(default)"
  location_id     = var.firestore_location
  type            = "FIRESTORE_NATIVE"
  deletion_policy = "DELETE"
  depends_on      = [google_project_service.project_b_apis]
}
