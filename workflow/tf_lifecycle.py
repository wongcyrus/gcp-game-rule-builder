"""Deterministic /tmp-isolated Terraform deploy/destroy lifecycle targeting Project B."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from agents.config import GCP_TARGET_CONFIG, GcpTargetConfig
from workflow.models import SessionExpiredError

logger = logging.getLogger(__name__)

_AUTH_ERROR_TOKENS = (
    "invalid_grant",
    "Reauthentication failed",
    "Token has been expired or revoked",
    "Unable to impersonate",
    "UNAUTHENTICATED",
    "could not find default credentials",
    "RefreshError",
)


@dataclass
class TfDeployResult:
    """Result of running Terraform init/apply/destroy in an isolated /tmp state dir."""

    success: bool
    state_dir: str
    status: str
    reason: str
    outputs: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""


def _default_plugin_cache_dir() -> Path:
    env_dir = os.getenv("TF_PLUGIN_CACHE_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
    else:
        path = Path(tempfile.gettempdir()) / "gcp-game-tf-plugin-cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _tf_root_dir() -> Path:
    root = Path(tempfile.gettempdir()) / "gcp-game-tf"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _is_auth_error(output: str) -> bool:
    return any(tok in output for tok in _AUTH_ERROR_TOKENS)


def _build_tf_env(
    *,
    project_id: str,
    gcp_region: str,
    target_config: GcpTargetConfig | None = None,
) -> dict[str, str]:
    cfg = target_config or GCP_TARGET_CONFIG
    env = os.environ.copy()
    env["TF_IN_AUTOMATION"] = "1"
    env["TF_INPUT"] = "0"
    env["TF_PLUGIN_CACHE_DIR"] = str(_default_plugin_cache_dir())
    env["GOOGLE_PROJECT"] = project_id
    env["GOOGLE_REGION"] = gcp_region

    impersonate_sa = (
        getattr(cfg, "target_impersonate_sa", "") or ""
    ).strip() or os.getenv("GCP_TARGET_IMPERSONATE_SA", "").strip()
    if impersonate_sa:
        env["GOOGLE_IMPERSONATE_SERVICE_ACCOUNT"] = impersonate_sa
    else:
        env.pop("GOOGLE_IMPERSONATE_SERVICE_ACCOUNT", None)
    return env


def _run_tf_cmd(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: int = 300,
) -> subprocess.CompletedProcess[str]:
    cmd = ["terraform", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 and _is_auth_error(combined):
        raise SessionExpiredError(
            f"GCP credentials expired or invalid during `{' '.join(cmd)}`: {combined[-600:]}"
        )
    return proc


def _write_tfvars(
    state_dir: Path,
    *,
    project_id: str,
    gcp_region: str,
    extra_vars: dict[str, Any] | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "project_id": project_id,
        "gcp_region": gcp_region,
    }
    if extra_vars:
        for k, v in extra_vars.items():
            if k not in ("project_id", "gcp_region") and isinstance(
                v, (str, int, float, bool, list, dict)
            ):
                payload[k] = v
    tfvars_path = state_dir / "terraform.tfvars.json"
    tfvars_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return tfvars_path


def _stage_tf_file(source_tf: Path, state_dir: Path, target_name: str = "main.tf") -> None:
    """Copy a single .tf file into state_dir, removing stale .tf files first."""
    state_dir.mkdir(parents=True, exist_ok=True)
    for existing in state_dir.glob("*.tf"):
        existing.unlink(missing_ok=True)
    shutil.copy2(source_tf, state_dir / target_name)


def _read_tf_outputs(state_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    proc = _run_tf_cmd(["output", "-json"], cwd=state_dir, env=env, timeout_seconds=30)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v.get("value")
        for k, v in raw.items()
        if isinstance(v, dict) and "value" in v
    }


def resolve_state_dir(seed: str, phase: str) -> Path:
    """Return isolated /tmp state directory for a given task seed and phase ('setup' or 'answer')."""
    safe_seed = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(seed))
    return _tf_root_dir() / safe_seed / phase


def deploy_tf_phase(
    tf_file: Path,
    *,
    seed: str,
    phase: str,
    project_id: str,
    gcp_region: str,
    extra_vars: dict[str, Any] | None = None,
    target_config: GcpTargetConfig | None = None,
    timeout_seconds: int = 300,
) -> TfDeployResult:
    """Stage ``tf_file`` in /tmp/<seed>/<phase>, inject terraform.tfvars.json, init, and apply."""
    if not tf_file.is_file():
        return TfDeployResult(
            success=False,
            state_dir="",
            status="MISSING_FILE",
            reason=f"Terraform file not found: {tf_file}",
        )

    state_dir = resolve_state_dir(seed, phase)
    _stage_tf_file(tf_file, state_dir, target_name="main.tf")
    _write_tfvars(
        state_dir,
        project_id=project_id,
        gcp_region=gcp_region,
        extra_vars=extra_vars,
    )
    env = _build_tf_env(
        project_id=project_id,
        gcp_region=gcp_region,
        target_config=target_config,
    )

    init_proc = _run_tf_cmd(
        ["init", "-no-color", "-upgrade=false"],
        cwd=state_dir,
        env=env,
        timeout_seconds=min(timeout_seconds, 180),
    )
    if init_proc.returncode != 0:
        return TfDeployResult(
            success=False,
            state_dir=str(state_dir),
            status="INIT_FAILED",
            reason=f"terraform init failed: {(init_proc.stderr or init_proc.stdout)[-800:]}",
            stdout=init_proc.stdout,
            stderr=init_proc.stderr,
        )

    apply_proc = _run_tf_cmd(
        ["apply", "-auto-approve", "-no-color"],
        cwd=state_dir,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    if apply_proc.returncode != 0:
        return TfDeployResult(
            success=False,
            state_dir=str(state_dir),
            status="APPLY_FAILED",
            reason=f"terraform apply failed: {(apply_proc.stderr or apply_proc.stdout)[-1000:]}",
            stdout=apply_proc.stdout,
            stderr=apply_proc.stderr,
        )

    outputs = _read_tf_outputs(state_dir, env)
    return TfDeployResult(
        success=True,
        state_dir=str(state_dir),
        status="APPLY_COMPLETE",
        reason=f"Terraform apply succeeded in {state_dir}",
        outputs=outputs,
        stdout=apply_proc.stdout,
        stderr=apply_proc.stderr,
    )


def deploy_setup(
    task_dir: Path,
    json_input: dict[str, Any],
    *,
    target_config: GcpTargetConfig | None = None,
    timeout_seconds: int = 300,
) -> TfDeployResult:
    """Deploy setup.tf into /tmp/<seed>/setup (or wrong_seed when testing wrong_answer)."""
    seed = str(
        json_input.get("wrong_seed")
        if json_input.get("use_wrong_seed")
        else json_input.get("seed") or task_dir.name
    )
    return deploy_tf_phase(
        Path(task_dir) / "setup.tf",
        seed=seed,
        phase="setup",
        project_id=str(json_input["project_id"]),
        gcp_region=str(json_input["gcp_region"]),
        extra_vars=json_input,
        target_config=target_config,
        timeout_seconds=timeout_seconds,
    )


def deploy_answer(
    task_dir: Path,
    json_input: dict[str, Any],
    *,
    wrong_answer: bool = False,
    target_config: GcpTargetConfig | None = None,
    timeout_seconds: int = 300,
) -> TfDeployResult:
    """Deploy answer.tf or wrong_answer.tf, reusing setup state when answer_mode == 'update_setup'."""
    tf_name = "wrong_answer.tf" if wrong_answer else "answer.tf"
    if wrong_answer:
        seed = str(json_input.get("wrong_seed") or f"{json_input.get('seed', task_dir.name)}_wrong")
    else:
        seed = str(json_input.get("seed") or task_dir.name)

    answer_mode = str(json_input.get("answer_mode") or "create").strip().lower()
    phase = "setup" if answer_mode == "update_setup" else "answer"

    return deploy_tf_phase(
        Path(task_dir) / tf_name,
        seed=seed,
        phase=phase,
        project_id=str(json_input["project_id"]),
        gcp_region=str(json_input["gcp_region"]),
        extra_vars=json_input,
        target_config=target_config,
        timeout_seconds=timeout_seconds,
    )


def destroy_state_dir(
    state_dir: Path,
    *,
    project_id: str,
    gcp_region: str,
    target_config: GcpTargetConfig | None = None,
    timeout_seconds: int = 300,
) -> tuple[bool, str]:
    """Run `terraform destroy -auto-approve` in state_dir and remove the temp directory on success."""
    if not state_dir.exists():
        return True, f"State directory {state_dir} does not exist"

    tfstate = state_dir / "terraform.tfstate"
    if not tfstate.exists():
        shutil.rmtree(state_dir, ignore_errors=True)
        return True, f"Removed empty state directory {state_dir}"

    env = _build_tf_env(
        project_id=project_id,
        gcp_region=gcp_region,
        target_config=target_config,
    )
    if not (state_dir / ".terraform").exists():
        init_proc = _run_tf_cmd(
            ["init", "-no-color", "-upgrade=false"],
            cwd=state_dir,
            env=env,
            timeout_seconds=min(timeout_seconds, 180),
        )
        if init_proc.returncode != 0:
            return False, f"terraform init before destroy failed: {init_proc.stderr[-600:]}"

    proc = _run_tf_cmd(
        ["destroy", "-auto-approve", "-no-color"],
        cwd=state_dir,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    if proc.returncode != 0:
        return False, f"terraform destroy failed in {state_dir}: {(proc.stderr or proc.stdout)[-800:]}"

    shutil.rmtree(state_dir, ignore_errors=True)
    return True, f"Destroyed and removed {state_dir}"


def destroy_task_infra(
    json_input: dict[str, Any],
    *,
    target_config: GcpTargetConfig | None = None,
    timeout_seconds: int = 300,
) -> tuple[bool, str]:
    """Destroy all active Terraform state dirs (answer, setup, wrong_seed) for a task."""
    project_id = str(json_input["project_id"])
    gcp_region = str(json_input["gcp_region"])
    seeds = [str(json_input.get("seed") or "")]
    if json_input.get("wrong_seed"):
        seeds.append(str(json_input["wrong_seed"]))

    errors: list[str] = []
    for seed in [s for s in seeds if s]:
        for phase in ("answer", "setup"):
            sdir = resolve_state_dir(seed, phase)
            if sdir.exists():
                ok, msg = destroy_state_dir(
                    sdir,
                    project_id=project_id,
                    gcp_region=gcp_region,
                    target_config=target_config,
                    timeout_seconds=timeout_seconds,
                )
                if not ok:
                    errors.append(msg)
        seed_root = resolve_state_dir(seed, "setup").parent
        if seed_root.exists() and not any(seed_root.iterdir()):
            seed_root.rmdir()

    if errors:
        return False, "; ".join(errors)
    return True, "All task Terraform state dirs destroyed"
