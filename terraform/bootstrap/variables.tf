variable "project_a_id" {
  type        = string
  description = "Project A (AI / Generator) GCP project ID where Vertex AI, Cloud Billing Catalog, and Developer Knowledge APIs are enabled."
}

variable "project_b_id" {
  type        = string
  default     = ""
  description = "Project B (Target Sandbox) GCP project ID for task-generator live calibration and pytest verification."
}

variable "create_project_b" {
  type        = bool
  default     = false
  description = "Set true to have Terraform create Project B from scratch (requires billing_account). Leave false to initialize an existing sandbox project."
}

variable "project_b_name" {
  type        = string
  default     = "GCP Game Rule Sandbox"
  description = "Display name when create_project_b = true."
}

variable "billing_account" {
  type        = string
  default     = ""
  description = "GCP Billing Account ID (000000-000000-000000) required only when create_project_b = true."
}

variable "org_id" {
  type        = string
  default     = ""
  description = "Optional GCP Organization ID when create_project_b = true."
}

variable "folder_id" {
  type        = string
  default     = ""
  description = "Optional GCP Folder ID when create_project_b = true (mutually exclusive with org_id)."
}

variable "enable_all_sandbox_apis" {
  type        = bool
  default     = true
  description = "Enable all 17 core GCP lab APIs (Storage, Pub/Sub, BigQuery, Cloud Run, Compute, IAM, Secret Manager, Artifact Registry, Logging, Monitoring, Scheduler, Tasks, Eventarc, Workflows, Firestore) on Project B up front."
}

variable "grader_member" {
  type        = string
  default     = ""
  description = "Optional IAM member (e.g. serviceAccount:grader@project-a.iam.gserviceaccount.com or user:you@example.com) granted additive roles on Project B."
}

variable "grant_project_b_iam_admin" {
  type        = bool
  default     = true
  description = "Also grant roles/resourcemanager.projectIamAdmin alongside roles/editor when grader_member is set (required for IAM/SA lab tasks)."
}

variable "init_firestore_default_db" {
  type        = bool
  default     = false
  description = "Optional: pre-create the (default) Firestore Native database in Project B."
}

variable "firestore_location" {
  type        = string
  default     = "nam5"
  description = "Location for the optional (default) Firestore Native database in Project B."
}
