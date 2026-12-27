variable "project_a_id" {
  type        = string
  description = "Project A (AI / Generator) GCP project ID where Vertex AI, Cloud Billing Catalog, and Developer Knowledge APIs are enabled."
}

variable "project_b_id" {
  type        = string
  default     = ""
  description = "Optional Project B (Target Sandbox) GCP project ID for preflight/task verification."
}

variable "grader_member" {
  type        = string
  default     = ""
  description = "Optional IAM member (e.g. serviceAccount:grader@project-a.iam.gserviceaccount.com) granted roles/editor on Project B via additive IAM."
}
