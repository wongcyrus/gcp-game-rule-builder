"""GCP dual-project preflight checks, billing/API verification, orphan sweep, and quarantine detection."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

from agents.config import (
    ADK_CONFIG,
    AUTO_ENABLE_TARGET_APIS,
    GCP_TARGET_CONFIG,
    PATHS,
    AdkModelConfig,
    GcpTargetConfig,
)
from agents.gcp_policy import ALLOWED_REGIONS, CURRICULUM_APIS
from workflow.models import SessionExpiredError

logger = logging.getLogger(__name__)

_EXPIRED_AUTH_TOKENS = (
    "invalid_grant",
    "Token has been expired or revoked",
    "Reauthentication failed",
    "UNAUTHENTICATED",
    "Unable to impersonate",
    "could not find default credentials",
)


class GcpConnectivityError(Exception):
    """Raised when Project A Vertex AI or Project B target GCP project cannot be reached or is misconfigured."""


class QuarantinedTaskError(Exception):
    """Raised when a task directory has been quarantined due to environment failure."""


@dataclass(frozen=True)
class GcpPreflightInfo:
    vertex_project_id: str
    vertex_location: str
    target_project_id: str
    target_region: str
    impersonate_sa: str | None
    lab_sa_email: str | None
    billing_enabled: bool
    enabled_apis: tuple[str, ...]
    swept_vpcs: int = 0
    swept_service_accounts: int = 0


def is_auth_expired_error(exc: BaseException) -> bool:
    """Return True if an exception indicates missing, expired, or unrefreshable GCP ADC/OAuth credentials."""
    cls_name = type(exc).__name__
    if cls_name in {"DefaultCredentialsError", "RefreshError", "Unauthenticated"}:
        return True
    text = str(exc)
    return any(tok in text for tok in _EXPIRED_AUTH_TOKENS)


def ensure_task_not_quarantined(task_directory: str | Path) -> None:
    """Fail fast if a task directory exists in environment_failed."""
    task_name = Path(task_directory).name
    env_failed_dir = (
        Path(PATHS.unsuccessful_game_root).parent.parent
        / "environment_failed"
        / PATHS.game_name
        / task_name
    )
    if env_failed_dir.exists():
        raise QuarantinedTaskError(
            f"Task '{task_name}' is quarantined under {env_failed_dir}."
        )


def _verify_vertex_project_a(adk_cfg: AdkModelConfig) -> None:
    """Verify Project A Vertex AI environment and ADC credentials."""
    adk_cfg.validate_vertex_env()
    try:
        import google.auth
        from google.auth.transport.requests import Request

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not getattr(creds, "valid", True):
            creds.refresh(Request())
    except Exception as exc:
        if is_auth_expired_error(exc):
            raise SessionExpiredError(
                f"Project A Vertex AI ADC credentials missing or expired: {exc}"
            ) from exc
        raise GcpConnectivityError(
            f"Project A Vertex AI ADC verification failed for '{adk_cfg.project_id}': {exc}"
        ) from exc


def _verify_target_billing(creds: Any, target_project_id: str) -> bool:
    """Confirm an active billing account is linked to Project B."""
    try:
        from google.cloud import billing_v1

        client = billing_v1.CloudBillingClient(credentials=creds)
        info = client.get_project_billing_info(name=f"projects/{target_project_id}")
        enabled = bool(getattr(info, "billing_enabled", False))
    except Exception as exc:
        if is_auth_expired_error(exc):
            raise SessionExpiredError(
                f"Project B credentials expired during billing check: {exc}"
            ) from exc
        raise GcpConnectivityError(
            f"Cloud Billing check failed for target project '{target_project_id}': {exc}"
        ) from exc

    if not enabled:
        raise GcpConnectivityError(
            f"Billing is not enabled on target project '{target_project_id}'. "
            "Link an active billing account before running tasks."
        )
    return True


def _verify_and_enable_curriculum_apis(
    creds: Any,
    target_project_id: str,
    *,
    auto_enable: bool = False,
) -> tuple[str, ...]:
    """Verify CURRICULUM_APIS are enabled on Project B (optionally enabling missing ones)."""
    try:
        from google.cloud import service_usage_v1

        client = service_usage_v1.ServiceUsageClient(credentials=creds)
        parent = f"projects/{target_project_id}"
        service_names = [f"{parent}/services/{api}" for api in CURRICULUM_APIS]
        resp = client.batch_get_services(
            request={"parent": parent, "names": service_names}
        )

        enabled: list[str] = []
        missing: list[str] = []
        state_enabled = service_usage_v1.State.ENABLED
        for svc in getattr(resp, "services", []) or []:
            config = getattr(svc, "config", None)
            api_name = str(getattr(config, "name", "") or "").strip()
            if not api_name:
                raw_name = str(getattr(svc, "name", ""))
                api_name = raw_name.rsplit("/", 1)[-1]
            if getattr(svc, "state", None) == state_enabled:
                enabled.append(api_name)
            elif api_name:
                missing.append(api_name)

        # Fallback if batch_get_services omitted any requested service
        known = set(enabled) | set(missing)
        for api in CURRICULUM_APIS:
            if api not in known:
                missing.append(api)

        if missing and auto_enable:
            logger.info(
                "Auto-enabling %d missing curriculum APIs on %s: %s",
                len(missing),
                target_project_id,
                ", ".join(missing),
            )
            op = client.batch_enable_services(
                request={"parent": parent, "service_ids": missing}
            )
            op.result(timeout=180)
            enabled.extend(missing)
            missing = []

        if missing:
            logger.info(
                "Target project '%s' has %d curriculum APIs not pre-enabled (%s); "
                "per-task setup.tf will enable required APIs via google_project_service (disable_on_destroy = false).",
                target_project_id,
                len(missing),
                ", ".join(missing),
            )
        return tuple(sorted(set(enabled)))
    except GcpConnectivityError:
        raise
    except Exception as exc:
        if is_auth_expired_error(exc):
            raise SessionExpiredError(
                f"Project B credentials expired during Service Usage API check: {exc}"
            ) from exc
        raise GcpConnectivityError(
            f"Service Usage API check failed for target project '{target_project_id}': {exc}"
        ) from exc


def _wait_compute_op(op: Any) -> None:
    result_fn = getattr(op, "result", None)
    if callable(result_fn):
        result_fn(timeout=120)


def sweep_orphaned_game_resources(
    creds: Any,
    target_project_id: str,
    *,
    prefix: str = "gcp-game-",
) -> tuple[int, int]:
    """Delete orphaned gcp-game-* VPCs (5-VPC quota) and Service Accounts (100-SA quota)."""
    swept_vpcs = 0
    swept_sas = 0

    # 1. Sweep orphaned gcp-game-* VPC networks (firewalls -> subnets -> network)
    try:
        from google.cloud import compute_v1

        networks_client = compute_v1.NetworksClient(credentials=creds)
        firewalls_client = compute_v1.FirewallsClient(credentials=creds)
        subnets_client = compute_v1.SubnetworksClient(credentials=creds)

        orphan_networks = [
            net
            for net in networks_client.list(project=target_project_id)
            if str(getattr(net, "name", "")).startswith(prefix)
            and str(getattr(net, "name", "")) != "default"
        ]
        if orphan_networks:
            orphan_self_links = {
                str(getattr(net, "self_link", "")): str(getattr(net, "name", ""))
                for net in orphan_networks
            }
            for fw in firewalls_client.list(project=target_project_id):
                fw_net = str(getattr(fw, "network", ""))
                fw_name = str(getattr(fw, "name", ""))
                if fw_net in orphan_self_links or any(
                    fw_net.endswith(f"/networks/{n}") for n in orphan_self_links.values()
                ):
                    try:
                        _wait_compute_op(
                            firewalls_client.delete(
                                project=target_project_id, firewall=fw_name
                            )
                        )
                    except Exception as exc:
                        logger.warning("Failed to delete orphan firewall %s: %s", fw_name, exc)

            for region, scoped_list in subnets_client.aggregated_list(
                project=target_project_id
            ):
                region_name = str(region).rsplit("/", 1)[-1]
                for sub in getattr(scoped_list, "subnetworks", []) or []:
                    sub_net = str(getattr(sub, "network", ""))
                    sub_name = str(getattr(sub, "name", ""))
                    if sub_net in orphan_self_links or any(
                        sub_net.endswith(f"/networks/{n}") for n in orphan_self_links.values()
                    ):
                        try:
                            _wait_compute_op(
                                subnets_client.delete(
                                    project=target_project_id,
                                    region=region_name,
                                    subnetwork=sub_name,
                                )
                            )
                        except Exception as exc:
                            logger.warning(
                                "Failed to delete orphan subnetwork %s/%s: %s",
                                region_name,
                                sub_name,
                                exc,
                            )

            for net in orphan_networks:
                net_name = str(getattr(net, "name", ""))
                try:
                    _wait_compute_op(
                        networks_client.delete(
                            project=target_project_id, network=net_name
                        )
                    )
                    swept_vpcs += 1
                except Exception as exc:
                    logger.warning("Failed to delete orphan VPC %s: %s", net_name, exc)
    except Exception as exc:
        logger.warning("Orphan VPC sweep skipped for %s: %s", target_project_id, exc)

    # 2. Sweep orphaned gcp-game-* Service Accounts (100-SA quota)
    try:
        from google.auth.transport.requests import AuthorizedSession

        session = AuthorizedSession(creds)
        list_url = f"https://iam.googleapis.com/v1/projects/{target_project_id}/serviceAccounts"
        resp = session.get(list_url, timeout=30)
        if resp.status_code == 200:
            accounts = resp.json().get("accounts", []) or []
            for acct in accounts:
                email = str(acct.get("email", ""))
                local_part = email.split("@", 1)[0]
                if local_part.startswith(prefix):
                    del_url = f"https://iam.googleapis.com/v1/projects/{target_project_id}/serviceAccounts/{email}"
                    del_resp = session.delete(del_url, timeout=30)
                    if del_resp.status_code in (200, 204, 404):
                        swept_sas += 1
                    else:
                        logger.warning(
                            "Failed to delete orphan SA %s (HTTP %s): %s",
                            email,
                            del_resp.status_code,
                            del_resp.text[:200],
                        )
    except Exception as exc:
        logger.warning("Orphan SA sweep skipped for %s: %s", target_project_id, exc)

    # 3. Sweep orphaned gcp-game-* named Firestore databases (never touch "(default)")
    swept_dbs = 0
    try:
        from google.cloud import firestore_admin_v1

        fs_client = firestore_admin_v1.FirestoreAdminClient(credentials=creds)
        db_resp = fs_client.list_databases(parent=f"projects/{target_project_id}")
        for db in getattr(db_resp, "databases", []) or []:
            db_name = str(getattr(db, "name", "") or "")
            db_id = db_name.rsplit("/", 1)[-1]
            if db_id.startswith(prefix) and db_id != "(default)":
                try:
                    op = fs_client.delete_database(name=db_name)
                    result_fn = getattr(op, "result", None)
                    if callable(result_fn):
                        result_fn(timeout=120)
                    swept_dbs += 1
                except Exception as exc:
                    logger.warning("Failed to delete orphan Firestore database %s: %s", db_id, exc)
    except Exception as exc:
        logger.warning("Orphan Firestore database sweep skipped for %s: %s", target_project_id, exc)

    if swept_vpcs or swept_sas or swept_dbs:
        logger.info(
            "Swept orphaned resources in %s: vpcs=%d service_accounts=%d firestore_dbs=%d",
            target_project_id,
            swept_vpcs,
            swept_sas,
            swept_dbs,
        )
    return swept_vpcs, swept_sas


def run_gcp_preflight_check(
    target_config: GcpTargetConfig | None = None,
    adk_config: AdkModelConfig | None = None,
    *,
    auto_enable_apis: bool | None = None,
    sweep_orphans: bool = True,
) -> GcpPreflightInfo:
    """Verify Project A Vertex AI ADC, Project B Cross-Project IAM/Impersonation, billing, APIs, and orphan quotas."""
    cfg = target_config or GCP_TARGET_CONFIG
    adk_cfg = adk_config or ADK_CONFIG

    if cfg.target_region not in ALLOWED_REGIONS:
        raise GcpConnectivityError(
            f"Unsupported GCP target region '{cfg.target_region}'; allowed regions: {ALLOWED_REGIONS}"
        )

    _verify_vertex_project_a(adk_cfg)

    try:
        creds, resolved_project = cfg.create_credentials()
    except Exception as exc:
        if is_auth_expired_error(exc):
            raise SessionExpiredError(
                f"Project B GCP credentials or SA impersonation failed: {exc}"
            ) from exc
        raise GcpConnectivityError(
            f"Failed to resolve Project B credentials for '{cfg.target_project_id}': {exc}"
        ) from exc

    billing_ok = _verify_target_billing(creds, resolved_project)
    do_auto_enable = AUTO_ENABLE_TARGET_APIS if auto_enable_apis is None else auto_enable_apis
    enabled_apis = _verify_and_enable_curriculum_apis(
        creds, resolved_project, auto_enable=do_auto_enable
    )

    swept_vpcs = 0
    swept_sas = 0
    if sweep_orphans:
        swept_vpcs, swept_sas = sweep_orphaned_game_resources(creds, resolved_project)

    logger.info(
        "GCP preflight OK: vertex_project=%s target_project=%s region=%s impersonate_sa=%s apis=%d",
        adk_cfg.project_id,
        resolved_project,
        cfg.target_region,
        cfg.target_impersonate_sa or "none",
        len(enabled_apis),
    )
    return GcpPreflightInfo(
        vertex_project_id=adk_cfg.project_id,
        vertex_location=adk_cfg.location,
        target_project_id=resolved_project,
        target_region=cfg.target_region,
        impersonate_sa=cfg.target_impersonate_sa,
        lab_sa_email=cfg.lab_sa_email,
        billing_enabled=billing_ok,
        enabled_apis=enabled_apis,
        swept_vpcs=swept_vpcs,
        swept_service_accounts=swept_sas,
    )
