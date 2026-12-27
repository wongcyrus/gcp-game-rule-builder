output "project_a_enabled_apis" {
  description = "APIs enabled on Project A."
  value       = sort(keys(google_project_service.project_a_apis))
}

output "project_b_enabled_apis" {
  description = "APIs enabled on Project B (when project_b_id is set)."
  value       = sort(keys(google_project_service.project_b_apis))
}

output "project_b_grader_iam_bound" {
  description = "Whether additive roles/editor was bound for grader_member on Project B."
  value       = var.project_b_id != "" && var.grader_member != ""
}
