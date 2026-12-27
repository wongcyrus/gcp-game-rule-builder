"""GCP single-project reuse policy constants and Terraform HCL2 guardrails."""
from __future__ import annotations

from typing import Any

ALLOWED_REGIONS: tuple[str, ...] = (
    "us-central1",
    "us-east1",
    "us-west1",
    "europe-west1",
)

# Pre-enabled once on Target Project B during setup/preflight.
# Tasks MUST NEVER declare google_project_service in Terraform because
# `terraform destroy` would disable the API for the entire reused project.
CURRICULUM_APIS: tuple[str, ...] = (
    "storage.googleapis.com",
    "pubsub.googleapis.com",
    "run.googleapis.com",
    "cloudfunctions.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "eventarc.googleapis.com",
    "firestore.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudscheduler.googleapis.com",
    "cloudtasks.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "compute.googleapis.com",
    "iam.googleapis.com",
    "bigquery.googleapis.com",
    "workflows.googleapis.com",
)

# Resources banned in all task Terraform templates to protect the reused project
# and sibling tasks from authoritative overwrites or permanent leaks.
FORBIDDEN_TF_RESOURCE_TYPES: tuple[str, ...] = (
    "google_project_services",
    "google_project_iam_policy",
    "google_project_iam_binding",
    "google_project_iam_audit_config",
    "google_project",
    "google_folder",
    "google_folder_iam_policy",
    "google_folder_iam_binding",
    "google_organization_policy",
    "google_org_policy_policy",
    "google_billing_budget",
    "google_kms_key_ring",
    "google_kms_crypto_key",
    "google_kms_crypto_key_version",
)

# Slow-provisioning resources (5-10+ min create/delete, or 7-day name cooldowns)
# restricted to ADVANCED tasks only.
SLOW_ADVANCED_ONLY_RESOURCE_TYPES: tuple[str, ...] = (
    "google_sql_database_instance",
    "google_container_cluster",
    "google_container_node_pool",
    "google_vpc_access_connector",
    "google_compute_router_nat",
)

ALLOWED_COMPUTE_MACHINE_TYPES: tuple[str, ...] = (
    "e2-micro",
    "e2-small",
    "e2-medium",
    "e2-standard-2",
    "f1-micro",
    "g1-small",
    "n1-standard-1",
    "n1-standard-2",
    "n2-standard-2",
)
MAX_COMPUTE_DISK_SIZE_GB = 100

BUDGET_SAFE_PREFERRED_SERVICES: tuple[str, ...] = (
    "Cloud Storage (GCS)",
    "Pub/Sub",
    "Cloud Run v2",
    "Firestore",
    "Secret Manager",
    "Cloud Scheduler",
    "Cloud Tasks",
    "Eventarc",
    "Cloud Logging",
    "Cloud Monitoring",
    "BigQuery",
    "Workflows",
    "VPC / Subnets / Firewall Rules",
    "IAM Service Accounts & Additive Bindings",
)


def _strip_hcl_quotes(value: str) -> str:
    """Strip surrounding double quotes emitted by python-hcl2 >= 8.x."""
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def _unwrap_hcl_value(val: Any) -> Any:
    """Unwrap python-hcl2 single-element list wrappers and surrounding quotes."""
    if isinstance(val, list) and len(val) == 1:
        val = val[0]
    if isinstance(val, str):
        return _strip_hcl_quotes(val)
    return val


def _to_bool(val: Any) -> bool | None:
    val = _unwrap_hcl_value(val)
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _to_int(val: Any) -> int | None:
    val = _unwrap_hcl_value(val)
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _iter_hcl_resources(hcl_dict: dict[str, Any]):
    """Yield (resource_type, logical_name, props_dict) from python-hcl2 or flat dict."""
    raw_resources = hcl_dict.get("resource", hcl_dict)
    if isinstance(raw_resources, list):
        for block in raw_resources:
            if not isinstance(block, dict):
                continue
            for res_type, instances in block.items():
                if not isinstance(instances, dict):
                    continue
                for logical_name, props in instances.items():
                    if isinstance(props, dict):
                        yield _strip_hcl_quotes(str(res_type)), _strip_hcl_quotes(str(logical_name)), props
    elif isinstance(raw_resources, dict):
        for res_type, instances in raw_resources.items():
            if not isinstance(instances, dict):
                continue
            for logical_name, props in instances.items():
                if isinstance(props, dict):
                    yield _strip_hcl_quotes(str(res_type)), _strip_hcl_quotes(str(logical_name)), props


def check_gcp_tf_policy(
    hcl_dict: dict[str, Any],
    *,
    difficulty: str = "beginner",
    forbidden_types: tuple[str, ...] = FORBIDDEN_TF_RESOURCE_TYPES,
) -> list[str]:
    """Validate parsed Terraform HCL2 resources against GCP single-project reuse policies."""
    violations: list[str] = []
    norm_difficulty = (difficulty or "beginner").strip().lower()

    for res_type, logical_name, props in _iter_hcl_resources(hcl_dict):
        label = f"{res_type}.{logical_name}"

        if res_type in forbidden_types:
            violations.append(
                f"Resource '{label}' uses forbidden type '{res_type}' "
                "(banned for single-project reuse safety / permanent KMS retention / authoritative IAM wipe)"
            )

        if norm_difficulty == "beginner" and res_type in SLOW_ADVANCED_ONLY_RESOURCE_TYPES:
            violations.append(
                f"Resource '{label}' uses slow resource type '{res_type}' which is restricted to ADVANCED tasks"
            )

        # Universal single-project teardown guards across ALL resource types
        any_del_policy = _unwrap_hcl_value(props.get("deletion_policy"))
        if isinstance(any_del_policy, str) and any_del_policy.strip().upper() in {
            "ABANDON",
            "RETAIN",
        }:
            violations.append(
                f"Resource '{label}' sets deletion_policy = \"{any_del_policy}\" which is banned on any resource (would leak in reused project)"
            )

        lifecycles = props.get("lifecycle")
        if isinstance(lifecycles, dict):
            lifecycles = [lifecycles]
        if isinstance(lifecycles, list):
            for lc in lifecycles:
                if isinstance(lc, dict) and _to_bool(lc.get("prevent_destroy")) is True:
                    violations.append(
                        f"Resource '{label}' sets lifecycle.prevent_destroy = true which is banned on any resource"
                    )

        if res_type == "google_project_service":
            disable_on_destroy = _to_bool(props.get("disable_on_destroy"))
            if disable_on_destroy is not False:
                violations.append(
                    f"Resource '{label}' must set disable_on_destroy = false so terraform destroy never disables APIs on a reused project"
                )
            if "disable_dependent_services" in props:
                disable_dep = _to_bool(props.get("disable_dependent_services"))
                if disable_dep is not False:
                    violations.append(
                        f"Resource '{label}' sets disable_dependent_services; if present it must be false"
                    )

        elif res_type == "google_compute_network":
            auto_create = _to_bool(props.get("auto_create_subnetworks"))
            if auto_create is not False:
                violations.append(
                    f"Resource '{label}' must explicitly set auto_create_subnetworks = false (never use auto-mode or default VPC)"
                )

        elif res_type == "google_storage_bucket":
            force_destroy = _to_bool(props.get("force_destroy"))
            if force_destroy is not True:
                violations.append(
                    f"Resource '{label}' must set force_destroy = true for clean single-project teardown"
                )
            ret_policies = props.get("retention_policy")
            if isinstance(ret_policies, dict):
                ret_policies = [ret_policies]
            if isinstance(ret_policies, list):
                for rp in ret_policies:
                    if isinstance(rp, dict) and _to_bool(rp.get("is_locked")) is True:
                        violations.append(
                            f"Resource '{label}' sets retention_policy.is_locked = true (irreversible bucket lock)"
                        )

        elif res_type == "google_bigquery_dataset":
            delete_contents = _to_bool(props.get("delete_contents_on_destroy"))
            if delete_contents is not True:
                violations.append(
                    f"Resource '{label}' must set delete_contents_on_destroy = true for clean teardown"
                )

        elif res_type == "google_sql_database_instance":
            del_prot = _to_bool(props.get("deletion_protection"))
            if del_prot is not False:
                violations.append(
                    f"Resource '{label}' must set deletion_protection = false so terraform destroy succeeds"
                )

        elif res_type == "google_compute_instance":
            allow_stop = _to_bool(props.get("allow_stopping_for_update"))
            if allow_stop is not True:
                violations.append(
                    f"Resource '{label}' must set allow_stopping_for_update = true for update_setup tasks"
                )
            machine_type = _unwrap_hcl_value(props.get("machine_type"))
            if (
                isinstance(machine_type, str)
                and "{{" not in machine_type
                and "${" not in machine_type
                and machine_type not in ALLOWED_COMPUTE_MACHINE_TYPES
            ):
                violations.append(
                    f"Resource '{label}' machine_type '{machine_type}' is not in allowed budget-safe types {ALLOWED_COMPUTE_MACHINE_TYPES}"
                )
            boot_disks = props.get("boot_disk")
            if isinstance(boot_disks, dict):
                boot_disks = [boot_disks]
            if isinstance(boot_disks, list):
                for bd in boot_disks:
                    if not isinstance(bd, dict):
                        continue
                    init_params = bd.get("initialize_params")
                    if isinstance(init_params, dict):
                        init_params = [init_params]
                    if isinstance(init_params, list):
                        for ip in init_params:
                            if isinstance(ip, dict):
                                size = _to_int(ip.get("size"))
                                if size is not None and size > MAX_COMPUTE_DISK_SIZE_GB:
                                    violations.append(
                                        f"Resource '{label}' boot disk size {size}GB exceeds max {MAX_COMPUTE_DISK_SIZE_GB}GB"
                                    )

        elif res_type == "google_service_account":
            account_id = _unwrap_hcl_value(props.get("account_id"))
            if (
                isinstance(account_id, str)
                and "{{" not in account_id
                and "${" not in account_id
                and not (6 <= len(account_id) <= 30)
            ):
                violations.append(
                    f"Resource '{label}' account_id '{account_id}' must be 6-30 characters"
                )

        elif res_type == "google_firestore_database":
            db_name = _unwrap_hcl_value(props.get("name"))
            if isinstance(db_name, str) and db_name.strip() == "(default)":
                violations.append(
                    f"Resource '{label}' must NOT use name = \"(default)\"; use a randomized named database ({{database_id}}) to avoid 409 collisions across tasks"
                )
            del_policy = _unwrap_hcl_value(props.get("deletion_policy"))
            if not isinstance(del_policy, str) or del_policy.strip().upper() != "DELETE":
                violations.append(
                    f"Resource '{label}' must set deletion_policy = \"DELETE\" (never \"ABANDON\" or omitted) so tasks tear down cleanly in a reused project"
                )

    return violations


def format_concise_policy_prompt() -> str:
    """Return a compact GCP single-project reuse guardrail summary for agent prompts."""
    return (
        "=== GCP SINGLE-PROJECT REUSE & SANDBOX CONSTRAINTS ===\n"
        f"- Allowed regions: {', '.join(ALLOWED_REGIONS)}. Never hardcode project IDs, regions, or zones in .tf files; "
        "always declare `variable \"project_id\" {}` and `variable \"gcp_region\" {}` and pass them to `provider \"google\"`.\n"
        "- Normal GCP IAM is ALLOWED: You may create task-scoped `google_service_account`, `google_project_iam_custom_role`, "
        "and additive `google_project_iam_member` / resource `*_iam_member` bindings.\n"
        "- Authoritative IAM & API mutations are BANNED: NEVER use `google_project_services` (authoritative), "
        "`google_project_iam_policy`, `google_project_iam_binding`, or org/folder/billing resources. "
        "To enable required GCP APIs per-task on fresh student projects, use `google_project_service` in `setup.tf` "
        "with `disable_on_destroy = false` (and `disable_dependent_services = false`).\n"
        "- Permanent / Irreversible resources are BANNED: NEVER use `google_kms_key_ring` or `google_kms_crypto_key` (cannot be deleted), "
        "and NEVER set `retention_policy { is_locked = true }` on GCS buckets.\n"
        "- Mandatory cleanup flags: `google_compute_network` MUST set `auto_create_subnetworks = false` (never touch `default` VPC); "
        "`google_storage_bucket` MUST set `force_destroy = true`; `google_bigquery_dataset` MUST set `delete_contents_on_destroy = true`; "
        "`google_sql_database_instance` MUST set `deletion_protection = false`; `google_compute_instance` MUST set `allow_stopping_for_update = true`; "
        "`google_firestore_database` MUST use a randomized named database (`name = \"{{database_id}}\"`, NEVER `\"(default)\"`) and `deletion_policy = \"DELETE\"` (NEVER `\"ABANDON\"`), "
        "and `google_firestore_field` should set `skip_wait = true` so TTL/index creation does not block 10+ min.\n"
        "- Quotas & Speed: Default project limits are 5 VPCs and 100 Service Accounts—always clean up in `test_06_cleanup.py`. "
        "Prefer Cloud Run v2 (`google_cloud_run_v2_service`) over Cloud Functions Gen 2 when possible; restrict Cloud SQL and GKE to ADVANCED tasks.\n"
        f"- Preferred fast, low-cost services: {', '.join(BUDGET_SAFE_PREFERRED_SERVICES)}.\n"
    )
