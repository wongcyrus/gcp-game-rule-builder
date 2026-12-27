terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.0.0"
    }
  }
}

locals {
  project_a_apis = toset([
    "aiplatform.googleapis.com",
    "cloudbilling.googleapis.com",
    "developerknowledge.googleapis.com",
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ])

  project_b_apis = var.project_b_id != "" ? toset([
    "serviceusage.googleapis.com",
    "cloudresourcemanager.googleapis.com",
  ]) : toset([])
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
  project                    = var.project_b_id
  service                    = each.value
  disable_on_destroy         = false
  disable_dependent_services = false
}

resource "google_project_iam_member" "project_b_grader_editor" {
  count   = var.project_b_id != "" && var.grader_member != "" ? 1 : 0
  project = var.project_b_id
  role    = "roles/editor"
  member  = var.grader_member
}
