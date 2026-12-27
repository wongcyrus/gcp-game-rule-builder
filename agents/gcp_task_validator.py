"""Pure-Python validator for stateful Python + Terraform GCP game tasks."""
from __future__ import annotations

import ast
import base64
import difflib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import hcl2
from jinja2 import Environment, StrictUndefined, TemplateSyntaxError

from agents.config import VALIDATION_CONFIG
from agents.gcp_policy import ALLOWED_REGIONS, check_gcp_tf_policy
from workflow.models import ValidationResult

_JINJA_FUNC_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\([^)]*\)\s*\}\}")
_JINJA_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
_JSON_INPUT_KEY_RE = re.compile(
    r"""\bjson_input(?:\[['"]([a-zA-Z0-9_]+)['"]\]|\.get\(\s*['"]([a-zA-Z0-9_]+)['"])"""
)
_TEST_HARNESS_REF_RE = re.compile(
    r"\btest_0[1-6]_[a-z_]+\.py\b|\b(?:deploy_setup|wait_setup_ready|deploy_answer|destroy_task_infra)\b|"
    r"\b(?:setup|answer|wrong_answer)\.tf\b|\bsession\.json\b|\banswer_stack_name\b|\bpytest\b",
    re.IGNORECASE,
)
_TF_IN_INSTRUCTION_RE = re.compile(
    r"\b(?:terraform\s+(?:init|plan|apply|destroy)|tfvars|terraform\.tfstate)\b",
    re.IGNORECASE,
)
_HARDCODED_PROJECT_NUM_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
_HARDCODED_REGION_RE = re.compile(
    r"\b(?:us|europe|asia|northamerica|southamerica|australia|me|africa)-(?:central|east|west|north|south|northeast|northwest|southeast|southwest)\d+(?:-[a-z])?\b",
    re.IGNORECASE,
)
_HARDCODED_SA_KEY_RE = re.compile(r'"type"\s*:\s*"service_account"', re.IGNORECASE)
_GCP_PROJECT_INPUT_RE = re.compile(
    r"""json_input(?:\[['"]project_id['"]\]|\.get\(\s*['"]project_id['"])"""
)
_CROSS_TASK_DIR_RE = re.compile(r"(?:\.\./|tests/game\d+/)")
_TASK_ID_TOKEN_RE = re.compile(r"\b(\d{3}_[a-z][a-z0-9_]{3,})\b")
_TF_REMOTE_STATE_RE = re.compile(r"\bterraform_remote_state\b")
_GCLOUD_CLI_SHELL_RE = re.compile(r"\b(?:gcloud|gsutil|bq)\s+[a-z][a-z0-9-]+", re.IGNORECASE)

_BUILTIN_SESSION_KEYS = frozenset(
    {
        "stack_name",
        "answer_stack_name",
        "answer_mode",
        "task_type",
        "project_id",
        "gcp_region",
        "lab_sa_email",
        "task_dir",
        "credentials",
        "session_seed",
        "impersonate_sa",
    }
)

_RANDOMIZED_SESSION_KEY_SUFFIXES: tuple[str, ...] = (
    "stack_name",
    "bucket_name",
    "topic_name",
    "subscription_name",
    "service_name",
    "function_name",
    "secret_id",
    "secret_name",
    "job_name",
    "queue_name",
    "dataset_id",
    "dataset_name",
    "table_id",
    "table_name",
    "network_name",
    "vpc_name",
    "subnet_name",
    "firewall_name",
    "route_name",
    "service_account_id",
    "account_id",
    "sa_id",
    "repository_id",
    "repo_name",
    "workflow_name",
    "sink_name",
    "alert_policy_name",
    "database_id",
    "instance_name",
    "cluster_name",
    "trigger_name",
)

_CHALLENGE_FORBIDDEN_VAR_PREFIXES: tuple[str, ...] = (
    "wrong_",
    "decoy_",
    "broken_",
    "bad_",
)
_CHALLENGE_INTERNAL_VAR_PREFIXES: tuple[str, ...] = (
    "challenge_",
    "wrong_",
    "decoy_",
    "broken_",
    "bad_",
)
_CHALLENGE_FORBIDDEN_LITERAL_RE = re.compile(
    r"\b(?:wrong|decoy|broken|bad)_[a-zA-Z0-9_]+\b"
)

_INSTRUCTION_MIN_NON_WS_CHARS = 200
_INSTRUCTION_CONSOLE_RE = re.compile(
    r"(?:google\s+cloud\s+console|\bconsole\b)", re.IGNORECASE
)
_INSTRUCTION_CLI_SECTION_RE = re.compile(
    r"(?m)^#{1,4}\s*(?:Option\s*B\b[^\n]*\bCLI\b|[^\n]*\bgcloud\s+CLI\b)",
    re.IGNORECASE,
)
_INSTRUCTION_CLI_CMD_RE = re.compile(
    r"\b(?:gcloud|gsutil|bq)\s+(?:[a-z][a-z0-9-]+\s+[a-z][a-z0-9-]+|[a-z][a-z0-9-]+\s+--[a-z])",
    re.IGNORECASE,
)
_INSTRUCTION_VERIFY_RE = re.compile(
    r"(?:^|\n)#{1,4}\s*verify\b|\bverify\s+before\s+submitting\b", re.IGNORECASE
)


def _sample_jinja_func(match: re.Match[str]) -> str:
    """Return compact deterministic lowercase replacement text for Jinja helper calls."""
    func_name = match.group(1).lower()
    if any(tok in func_name for tok in ("number", "int", "port")):
        return "123"
    if any(tok in func_name for tok in ("hex", "uuid", "id")):
        return "a1b2c3"
    return "sample"


def _dummy_session_context(session_data: dict[str, Any]) -> dict[str, str]:
    """Build deterministic dummy values for Jinja2 rendering during static validation."""
    ctx: dict[str, str] = {
        "project_id": "sample-gcp-project-123",
        "gcp_region": "us-central1",
        "lab_sa_email": "gcp-game-lab@sample-gcp-project-123.iam.gserviceaccount.com",
    }
    for key, raw in session_data.items():
        if isinstance(raw, str):
            rendered = _JINJA_FUNC_RE.sub(_sample_jinja_func, raw)
            ctx[key] = rendered.replace("{{", "").replace("}}", "") or f"sample-{key[:20]}"
        else:
            ctx[key] = str(raw)
    return ctx


def _validate_python_ast(py_path: Path) -> list[str]:
    """Validate Python syntax using ast.parse."""
    try:
        source = py_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_path))
        return []
    except SyntaxError as exc:
        return [f"{py_path.name} Python syntax error (line {exc.lineno}): {exc.msg}"]


def _validate_jinja_syntax(path: Path) -> list[str]:
    """Validate Jinja2 template syntax without rendering."""
    try:
        env = Environment()
        env.parse(path.read_text(encoding="utf-8"))
        return []
    except TemplateSyntaxError as exc:
        return [f"{path.name} Jinja2 syntax error (line {exc.lineno}): {exc.message}"]


def _extract_json_input_keys(source: str) -> set[str]:
    """Extract all session.json key names accessed via json_input['k'] or json_input.get('k')."""
    return {m1 or m2 for m1, m2 in _JSON_INPUT_KEY_RE.findall(source) if (m1 or m2)}


def _validate_session_key_references(py_path: Path, session_keys: set[str]) -> list[str]:
    """Ensure every literal json_input['key'] / json_input.get('key') exists in session.json or built-ins."""
    source = py_path.read_text(encoding="utf-8")
    allowed = session_keys | _BUILTIN_SESSION_KEYS
    missing = sorted({k for k in _extract_json_input_keys(source) if k not in allowed})
    if not missing:
        return []
    return [
        f"{py_path.name} references undefined session.json key(s): {', '.join(missing)}"
    ]


def _validate_portability(
    path: Path,
    raw_text: str,
    *,
    check_region: bool = True,
) -> list[str]:
    """Reject hardcoded 12-digit project numbers, GCP regions/zones, and embedded SA JSON keys."""
    errors: list[str] = []

    if _HARDCODED_SA_KEY_RE.search(raw_text):
        errors.append(
            f"{path.name} embeds a Service Account JSON key; use ADC / cross-project IAM or impersonation"
        )

    num_match = _HARDCODED_PROJECT_NUM_RE.search(raw_text)
    if num_match:
        errors.append(
            f"{path.name} hardcodes 12-digit project number '{num_match.group(0)}'; "
            "use var.project_id in Terraform or json_input['project_id'] in Python"
        )

    if check_region:
        region_match = _HARDCODED_REGION_RE.search(raw_text)
        if region_match:
            errors.append(
                f"{path.name} hardcodes GCP region/zone '{region_match.group(0)}'; "
                "use var.gcp_region in Terraform, json_input['gcp_region'] in Python, or {{gcp_region}} in instructions"
            )

    return errors


def _validate_no_cross_task_references(
    path: Path, raw_text: str, current_task_id: str
) -> list[str]:
    """Reject cross-task paths, sibling task IDs, or terraform_remote_state references."""
    errors: list[str] = []
    dir_match = _CROSS_TASK_DIR_RE.search(raw_text)
    if dir_match:
        errors.append(
            f"{path.name} contains cross-task path reference '{dir_match.group(0)}'; "
            "tasks must be completely self-contained and independent"
        )
    if _TF_REMOTE_STATE_RE.search(raw_text):
        errors.append(
            f"{path.name} uses terraform_remote_state; cross-task state coupling is forbidden"
        )
    for m in _TASK_ID_TOKEN_RE.finditer(raw_text):
        found_id = m.group(1)
        if found_id != current_task_id:
            errors.append(
                f"{path.name} references sibling task ID '{found_id}' (current task '{current_task_id}'); "
                "tasks must not depend on or reference other tasks"
            )
            break
    return errors


def _has_numeric_or_unique_entropy(template_str: str) -> bool:
    """Return True if a randomized session.json value includes numeric/uuid entropy alongside random_name()."""
    if "{{" not in template_str:
        return False
    lowered = template_str.lower()
    if "random_name" in lowered:
        return any(
            tok in lowered
            for tok in ("random_number", "uuid", "hex", "random_int", "student_id")
        )
    return True


def _validate_session_jinja_rendering(session_data: dict[str, Any]) -> list[str]:
    """Render every string value in session.json with StrictUndefined using only real session helpers."""
    errors: list[str] = []
    strict_env = Environment(undefined=StrictUndefined)

    def _dummy_random_name() -> str:
        return "sample-name"

    def _dummy_random_number(min_val: int, max_val: int) -> int:
        lo, hi = int(min_val), int(max_val)
        if lo > hi:
            raise ValueError(f"random_number min ({lo}) > max ({hi})")
        return lo

    def _dummy_student_id() -> str:
        return "std01"

    def _dummy_base64_encode(value: Any) -> str:
        return base64.b64encode(str(value).encode("utf-8")).decode("ascii")

    helpers: dict[str, Any] = {
        "random_name": _dummy_random_name,
        "random_number": _dummy_random_number,
        "student_id": _dummy_student_id,
        "base64_encode": _dummy_base64_encode,
        "project_id": "sample-gcp-project-123",
        "gcp_region": "us-central1",
        "lab_sa_email": "gcp-game-lab@sample-gcp-project-123.iam.gserviceaccount.com",
    }

    for key, val in session_data.items():
        key_str = str(key)
        if key_str.startswith("$") or not isinstance(val, str):
            continue
        try:
            rendered = strict_env.from_string(val).render(**helpers)
        except Exception as exc:
            errors.append(
                f"session.json key '{key_str}' failed Jinja2 StrictUndefined render: {exc}"
            )
            continue
        if "{{" in rendered or "}}" in rendered:
            errors.append(
                f"session.json key '{key_str}' leaves unrendered Jinja braces ('{{{{' or '}}}}') after rendering"
            )
    return errors


def _validate_session_randomization(session_data: dict[str, Any]) -> list[str]:
    """Ensure stack names and top-level GCP resource names use lowercase [a-z0-9-] dual-entropy Jinja."""
    errors: list[str] = []
    for key, val in session_data.items():
        if not isinstance(val, str):
            continue
        if key in {"answer_mode", "task_type"}:
            continue
        lower_key = key.lower()
        needs_random = any(
            lower_key == suffix or lower_key.endswith(f"_{suffix}")
            for suffix in _RANDOMIZED_SESSION_KEY_SUFFIXES
        )
        if needs_random:
            if "{{" not in val:
                errors.append(
                    f"session.json key '{key}' hardcodes static value '{val}'; "
                    "use lowercase Jinja randomization ({{random_name()}}-{{random_number(100,999)}}) for task independence"
                )
            elif not _has_numeric_or_unique_entropy(val):
                errors.append(
                    f"session.json key '{key}' uses random_name() without numeric entropy; "
                    "add {{random_number(100,999)}} to prevent birthday collisions across random-order runs"
                )
            else:
                literal_part = re.sub(r"\{\{.*?\}\}", "", val)
                if re.search(r"[A-Z_]", literal_part):
                    errors.append(
                        f"session.json key '{key}' contains uppercase or underscores ('{val}'); "
                        "GCP resource names must use lowercase [a-z0-9-] only"
                    )

    answer_mode = str(session_data.get("answer_mode") or "").strip().lower()
    task_type = str(session_data.get("task_type") or "").strip().lower()
    if answer_mode == "update_setup" and task_type not in {"modify", "debug"}:
        errors.append(
            "session.json sets answer_mode='update_setup' and must also set task_type to 'modify' or 'debug'"
        )
    return errors


def _validate_instruction_md(instruction_path: Path, session_data: dict[str, Any]) -> list[str]:
    """Ensure instruction.md is a student-facing, portable, 3-section Google Cloud Console guide without CLI solutions."""
    raw_text = instruction_path.read_text(encoding="utf-8")
    errors: list[str] = []

    harness_match = _TEST_HARNESS_REF_RE.search(raw_text)
    if harness_match:
        errors.append(
            f"instruction.md must be student-facing and must not reference internal test harness item '{harness_match.group(0)}'"
        )

    task_name_lower = instruction_path.parent.name.lower()
    if "terraform" not in task_name_lower:
        tf_match = _TF_IN_INSTRUCTION_RE.search(raw_text)
        if tf_match:
            errors.append(
                "instruction.md must be tool-agnostic (students use Google Cloud Console) "
                f"and must not require Terraform or mention '{tf_match.group(0)}'"
            )

    errors.extend(_validate_portability(instruction_path, raw_text, check_region=True))

    forbidden_lit = _CHALLENGE_FORBIDDEN_LITERAL_RE.search(raw_text)
    if forbidden_lit:
        errors.append(
            f"instruction.md must not leak internal fixture variable or identifier '{forbidden_lit.group(0)}'"
        )

    jinja_syntax_errors = _validate_jinja_syntax(instruction_path)
    if not jinja_syntax_errors:
        strict_env = Environment(undefined=StrictUndefined)
        try:
            rendered = strict_env.from_string(raw_text).render(**_dummy_session_context(session_data))
            if "{{" in rendered or "}}" in rendered:
                errors.append(
                    "instruction.md leaves unrendered Jinja braces ('{{' or '}}') after rendering"
                )
        except Exception as exc:
            errors.append(
                f"instruction.md Jinja2 render error (undefined variable or expression): {exc}"
            )

    for key in session_data:
        if key in _BUILTIN_SESSION_KEYS or key.startswith(_CHALLENGE_INTERNAL_VAR_PREFIXES):
            continue
        if not re.search(rf"\{{\{{\s*{re.escape(key)}\s*\}}\}}", raw_text):
            errors.append(
                f"instruction.md must include session variable '{{{{{key}}}}}' so students know the expected value"
            )

    non_ws_len = len(re.sub(r"\s+", "", raw_text))
    if non_ws_len < _INSTRUCTION_MIN_NON_WS_CHARS:
        errors.append(
            f"instruction.md is too thin ({non_ws_len} non-whitespace chars; minimum {_INSTRUCTION_MIN_NON_WS_CHARS}) "
            "to serve as a -50% marks Detailed Guide; include Diagnosis/Overview, Step-by-Step Guide (Google Cloud Console), and Verify Before Submitting"
        )

    has_numbered_steps = all(
        re.search(rf"(?m)^\s*{step}\.\s+\S", raw_text) for step in (1, 2, 3)
    )
    if not has_numbered_steps:
        errors.append(
            "instruction.md Detailed Guide must contain numbered step-by-step instructions (1., 2., 3., ...)"
        )

    if not _INSTRUCTION_CONSOLE_RE.search(raw_text):
        errors.append(
            "instruction.md Detailed Guide must include a Google Cloud Console walkthrough (Step-by-Step Guide (Google Cloud Console))"
        )

    cli_cmd_match = _INSTRUCTION_CLI_CMD_RE.search(raw_text)
    cli_section_match = _INSTRUCTION_CLI_SECTION_RE.search(raw_text)
    if cli_cmd_match:
        errors.append(
            "instruction.md must be a Google Cloud Console guide and must NOT include copy-paste gcloud CLI commands "
            f"(found '{cli_cmd_match.group(0)}')"
        )
    elif cli_section_match:
        errors.append(
            "instruction.md must be a Google Cloud Console guide and must NOT include a gcloud CLI solution section "
            f"(found '{cli_section_match.group(0).strip()}')"
        )

    if not _INSTRUCTION_VERIFY_RE.search(raw_text):
        errors.append(
            "instruction.md Detailed Guide must include a 'Verify Before Submitting' section so students can verify in Google Cloud Console before grading"
        )

    return errors


def _validate_challenge_md(
    challenge_path: Path,
    instruction_path: Path,
    session_data: dict[str, Any],
    *,
    check_path: Path | None = None,
) -> list[str]:
    """Validate challenge.md (100% marks brief) for fairness, zero leaks, strict Jinja render, and distinctness."""
    raw_text = challenge_path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        return ["challenge.md is empty"]

    errors: list[str] = []
    jinja_syntax_errors = _validate_jinja_syntax(challenge_path)
    errors.extend(jinja_syntax_errors)

    harness_match = _TEST_HARNESS_REF_RE.search(raw_text)
    if harness_match:
        errors.append(
            f"challenge.md must be student-facing and must not reference internal test harness item '{harness_match.group(0)}'"
        )

    task_name_lower = challenge_path.parent.name.lower()
    if "terraform" not in task_name_lower:
        tf_match = _TF_IN_INSTRUCTION_RE.search(raw_text)
        if tf_match:
            errors.append(
                "challenge.md must be tool-agnostic and must not require Terraform or mention "
                f"'{tf_match.group(0)}'"
            )

    errors.extend(_validate_portability(challenge_path, raw_text, check_region=True))
    errors.extend(_validate_no_cross_task_references(challenge_path, raw_text, challenge_path.parent.name))

    allowed_vars = set(session_data.keys()) | _BUILTIN_SESSION_KEYS
    referenced_vars = set(_JINJA_VAR_RE.findall(raw_text))
    for var_name in sorted(referenced_vars):
        if var_name.startswith(_CHALLENGE_FORBIDDEN_VAR_PREFIXES) or var_name in {
            "stack_name",
            "answer_stack_name",
        }:
            errors.append(
                f"challenge.md must not leak internal fixture variable '{{{{{var_name}}}}}'"
            )
        elif var_name not in allowed_vars:
            errors.append(
                f"challenge.md references undefined session.json variable '{{{{{var_name}}}}}'"
            )

    if not jinja_syntax_errors:
        strict_env = Environment(undefined=StrictUndefined)
        try:
            rendered = strict_env.from_string(raw_text).render(**_dummy_session_context(session_data))
            if "{{" in rendered or "}}" in rendered:
                errors.append(
                    "challenge.md leaves unrendered Jinja braces ('{{' or '}}') after rendering"
                )
        except Exception as exc:
            errors.append(f"challenge.md Jinja2 render error (undefined variable or expression): {exc}")

    forbidden_lit = _CHALLENGE_FORBIDDEN_LITERAL_RE.search(raw_text)
    if forbidden_lit:
        errors.append(
            f"challenge.md must not reference internal 'wrong_*'/'decoy_*'/'broken_*'/'bad_*' fixture name '{forbidden_lit.group(0)}'"
        )

    resolved_check = check_path if check_path is not None else (challenge_path.parent / "test_05_check.py")
    if resolved_check.exists():
        check_keys = _extract_json_input_keys(resolved_check.read_text(encoding="utf-8"))
        challenge_py = challenge_path.parent / "test_04_challenge.py"
        challenge_injected = (
            _extract_json_input_keys(challenge_py.read_text(encoding="utf-8"))
            if challenge_py.exists()
            else set()
        )
        required_keys = [
            k
            for k in session_data
            if k in check_keys
            and k not in _BUILTIN_SESSION_KEYS
            and not k.startswith(_CHALLENGE_FORBIDDEN_VAR_PREFIXES)
            and not (k.startswith("challenge_") and k in challenge_injected)
        ]
    else:
        required_keys = [
            k
            for k in session_data
            if k not in _BUILTIN_SESSION_KEYS
            and not k.startswith(_CHALLENGE_INTERNAL_VAR_PREFIXES)
        ]

    for key in required_keys:
        if not re.search(rf"\{{\{{\s*{re.escape(key)}\s*\}}\}}", raw_text):
            errors.append(
                f"challenge.md must include required session variable '{{{{{key}}}}}' so students can earn 100% marks fairly"
            )

    if instruction_path.exists():
        norm_ch = re.sub(r"\s+", " ", stripped)
        norm_inst = re.sub(r"\s+", " ", instruction_path.read_text(encoding="utf-8").strip())
        if norm_ch == norm_inst or (
            len(norm_inst) >= 80
            and difflib.SequenceMatcher(None, norm_ch, norm_inst).ratio() >= 0.90
        ):
            errors.append(
                "challenge.md must be distinct from instruction.md (concise 100%-marks brief without step-by-step guide spoilers)"
            )

    return errors


def _run_terraform_fmt_and_validate(rendered_tf: str, filename: str) -> list[str]:
    """Run `terraform fmt -check` and `terraform validate` in an isolated temp dir if terraform is installed."""
    tf_bin = shutil.which("terraform")
    if tf_bin is None:
        return []

    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tf_val_") as tmpdir:
        tmp_path = Path(tmpdir)
        tf_file = tmp_path / filename
        tf_file.write_text(rendered_tf, encoding="utf-8")

        fmt_proc = subprocess.run(
            [tf_bin, "fmt", "-check", "-no-color", str(tf_file)],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if fmt_proc.returncode != 0:
            detail = (fmt_proc.stderr or fmt_proc.stdout or "").strip()
            errors.append(f"{filename} failed `terraform fmt -check`: {detail or 'formatting mismatch'}")

        init_proc = subprocess.run(
            [tf_bin, "init", "-backend=false", "-no-color"],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if init_proc.returncode == 0:
            val_proc = subprocess.run(
                [tf_bin, "validate", "-no-color"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if val_proc.returncode != 0:
                detail = (val_proc.stderr or val_proc.stdout or "").strip()
                errors.append(f"{filename} failed `terraform validate`: {detail}")

    return errors


def _validate_tf_file(
    tf_path: Path,
    session_context: dict[str, str],
    *,
    allow_empty: bool = False,
    difficulty: str = "beginner",
    run_terraform_cli: bool = True,
) -> list[str]:
    """Render Jinja2, parse with python-hcl2, check GCP policy, and optionally run terraform fmt/validate."""
    errors: list[str] = []
    raw_text = tf_path.read_text(encoding="utf-8")

    if not raw_text.strip():
        if allow_empty:
            return []
        return [f"{tf_path.name} is empty"]

    errors.extend(_validate_jinja_syntax(tf_path))
    if errors:
        return errors

    try:
        strict_env = Environment(undefined=StrictUndefined)
        rendered = strict_env.from_string(raw_text).render(**session_context)
    except Exception as exc:
        return [f"{tf_path.name} Jinja2 render error: {exc}"]

    if not rendered.strip():
        if allow_empty:
            return []
        return [f"{tf_path.name} rendered to empty content"]

    errors.extend(_validate_portability(tf_path, rendered, check_region=True))
    errors.extend(_validate_no_cross_task_references(tf_path, rendered, tf_path.parent.name))

    try:
        parsed = hcl2.loads(rendered)
    except Exception as exc:
        return [*errors, f"{tf_path.name} HCL2 parse error: {exc}"]

    if not isinstance(parsed, dict):
        return [*errors, f"{tf_path.name} did not parse to a valid HCL2 object"]

    resources = parsed.get("resource") or []
    if not resources and not allow_empty:
        errors.append(f"{tf_path.name} defines no Terraform resource blocks")

    errors.extend(check_gcp_tf_policy(parsed, difficulty=difficulty))

    if run_terraform_cli and not errors:
        errors.extend(_run_terraform_fmt_and_validate(rendered, tf_path.name))

    return errors


def _validate_init_py(init_path: Path) -> list[str]:
    """Ensure __init__.py is empty or contains only comments/module docstring."""
    source = init_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(init_path))
    except SyntaxError:
        return []
    if not tree.body:
        return []
    if (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        return []
    return [
        "__init__.py must be empty (or contain only comments/module docstring); "
        "remove executable statements or placeholder identifiers"
    ]


def _validate_test_04_challenge(challenge_path: Path) -> list[str]:
    source = challenge_path.read_text(encoding="utf-8")
    errors: list[str] = []
    if "def test_challenge" not in source:
        errors.append("test_04_challenge.py must define def test_challenge(json_input):")
    if _GCLOUD_CLI_SHELL_RE.search(source):
        errors.append("test_04_challenge.py must use pure google-cloud-* Python SDKs, never gcloud CLI")
    if "__main__" in source:
        errors.append("test_04_challenge.py must not contain an if __name__ == '__main__' block")
    return errors


def _validate_test_05_check(check_path: Path, session_keys: set[str]) -> list[str]:
    source = check_path.read_text(encoding="utf-8")
    errors: list[str] = []
    if "google.cloud" not in source and "googleapiclient" not in source:
        errors.append("test_05_check.py must use pure google-cloud-* Python SDKs to verify live GCP resources")
    if _GCLOUD_CLI_SHELL_RE.search(source):
        errors.append("test_05_check.py must use pure google-cloud-* Python SDKs, never gcloud CLI")
    if "assert " not in source:
        errors.append("test_05_check.py must contain assert statements")
    if not _GCP_PROJECT_INPUT_RE.search(source):
        errors.append(
            "test_05_check.py must pass project=json_input['project_id'] (or read json_input['project_id']) for multi-project portability"
        )
    if "__main__" in source:
        errors.append("test_05_check.py must not contain an if __name__ == '__main__' block")
    task_keys = session_keys - _BUILTIN_SESSION_KEYS
    if task_keys:
        referenced = _extract_json_input_keys(source)
        if not (referenced & task_keys):
            errors.append(
                "test_05_check.py must verify resources using task-specific session.json key(s) via json_input[...]"
            )
    try:
        tree = ast.parse(source, filename=str(check_path))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if assert_nodes and all(isinstance(n.test, ast.Constant) for n in assert_nodes):
            errors.append(
                "test_05_check.py must contain non-trivial assertions against live GCP state (not assert True)"
            )
    except SyntaxError:
        pass
    return errors


def _validate_test_06_cleanup(
    cleanup_path: Path,
    *,
    is_update_setup: bool,
) -> list[str]:
    source = cleanup_path.read_text(encoding="utf-8")
    errors: list[str] = []
    if "def test_cleanup" not in source:
        errors.append("test_06_cleanup.py must define def test_cleanup(json_input):")
    if "destroy_task_infra" not in source:
        errors.append("test_06_cleanup.py must call destroy_task_infra(json_input)")
    if _GCLOUD_CLI_SHELL_RE.search(source):
        errors.append("test_06_cleanup.py must use pure google-cloud-* Python SDKs, never gcloud CLI")
    if "__main__" in source:
        errors.append("test_06_cleanup.py must not contain an if __name__ == '__main__' block")
    if not is_update_setup and "google.cloud" not in source and "googleapiclient" not in source:
        errors.append(
            "test_06_cleanup.py for 'create' tasks must idempotently delete student-created resources via google-cloud-* SDKs (not a destroy_task_infra-only stub)"
        )
    return errors


def validate_tf_local(task_directory: str, filename: str = "answer.tf") -> dict[str, Any]:
    """Run local Terraform fmt/validate, HCL2 parse, portability, and GCP policy checks on one .tf file."""
    task_dir = Path(task_directory)
    tf_path = task_dir / filename
    if not tf_path.exists():
        return {
            "is_valid": False,
            "file": str(tf_path),
            "errors": [f"{filename} does not exist in {task_dir}"],
        }

    session_path = task_dir / "session.json"
    session_data: dict[str, Any] = {}
    if session_path.exists():
        try:
            loaded = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                session_data = loaded
        except Exception as exc:
            return {
                "is_valid": False,
                "file": str(tf_path),
                "errors": [f"Invalid session.json: {exc}"],
            }

    context = _dummy_session_context(session_data)
    is_update_setup = str(session_data.get("answer_mode") or "").strip().lower() == "update_setup"
    allow_empty = filename == "setup.tf" and not is_update_setup
    difficulty = "advanced" if "advanced" in task_dir.name.lower() else "beginner"

    errors = _validate_tf_file(
        tf_path,
        context,
        allow_empty=allow_empty,
        difficulty=difficulty,
        run_terraform_cli=True,
    )
    return {
        "is_valid": len(errors) == 0,
        "file": str(tf_path),
        "regions_checked": list(ALLOWED_REGIONS),
        "errors": errors,
    }


def validate_task_directory(task_id: str, task_directory: str | Path) -> ValidationResult:
    """Validate required 13 files, session.json, Python AST, Jinja2 syntax, and Terraform templates."""
    task_dir = Path(task_directory)
    if not task_dir.is_dir():
        return ValidationResult(
            is_valid=False,
            reason=f"Task directory does not exist: {task_dir}",
            task_id=task_id,
            task_directory=str(task_dir),
        )

    missing = [f for f in VALIDATION_CONFIG.required_files if not (task_dir / f).exists()]
    if missing:
        return ValidationResult(
            is_valid=False,
            reason=f"Missing required files: {', '.join(missing)}",
            task_id=task_id,
            task_directory=str(task_dir),
        )

    session_path = task_dir / "session.json"
    session_raw = session_path.read_text(encoding="utf-8")
    try:
        session_data = json.loads(session_raw)
        if not isinstance(session_data, dict):
            raise ValueError("session.json must be a JSON object")
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            reason=f"Invalid session.json: {exc}",
            task_id=task_id,
            task_directory=str(task_dir),
        )

    for required_key in ("stack_name", "answer_stack_name"):
        if required_key not in session_data:
            return ValidationResult(
                is_valid=False,
                reason=f"session.json must define '{required_key}'",
                task_id=task_id,
                task_directory=str(task_dir),
            )

    instruction_path = task_dir / "instruction.md"
    if not instruction_path.read_text(encoding="utf-8").strip():
        return ValidationResult(
            is_valid=False,
            reason="instruction.md is empty",
            task_id=task_id,
            task_directory=str(task_dir),
        )

    concept_path = task_dir / "concept.md"
    concept_text = concept_path.read_text(encoding="utf-8").strip()
    if not concept_text:
        return ValidationResult(
            is_valid=False,
            reason="concept.md is empty",
            task_id=task_id,
            task_directory=str(task_dir),
        )

    for key in session_data:
        if f"{{{{{key}}}}}" in concept_text:
            return ValidationResult(
                is_valid=False,
                reason=f"concept.md must not leak session variable '{{{{{key}}}}}'",
                task_id=task_id,
                task_directory=str(task_dir),
            )

    errors: list[str] = []
    errors.extend(_validate_portability(session_path, session_raw, check_region=True))
    errors.extend(_validate_no_cross_task_references(session_path, session_raw, task_dir.name))
    errors.extend(_validate_session_jinja_rendering(session_data))
    errors.extend(_validate_session_randomization(session_data))

    errors.extend(_validate_portability(concept_path, concept_text, check_region=False))
    errors.extend(_validate_jinja_syntax(instruction_path))
    errors.extend(_validate_instruction_md(instruction_path, session_data))
    errors.extend(
        _validate_no_cross_task_references(
            instruction_path, instruction_path.read_text(encoding="utf-8"), task_dir.name
        )
    )
    errors.extend(_validate_challenge_md(task_dir / "challenge.md", instruction_path, session_data))

    session_keys = set(session_data.keys())
    for py_file in sorted(task_dir.glob("*.py")):
        py_text = py_file.read_text(encoding="utf-8")
        errors.extend(_validate_python_ast(py_file))
        errors.extend(_validate_session_key_references(py_file, session_keys))
        errors.extend(_validate_portability(py_file, py_text, check_region=True))
        errors.extend(_validate_no_cross_task_references(py_file, py_text, task_dir.name))
        if py_file.name == "__init__.py":
            errors.extend(_validate_init_py(py_file))

    errors.extend(_validate_test_05_check(task_dir / "test_05_check.py", session_keys))
    challenge_path = task_dir / "test_04_challenge.py"
    if challenge_path.exists():
        errors.extend(_validate_test_04_challenge(challenge_path))

    answer_mode = str(session_data.get("answer_mode") or "").strip().lower()
    is_update_setup = answer_mode == "update_setup"
    errors.extend(
        _validate_test_06_cleanup(
            task_dir / "test_06_cleanup.py",
            is_update_setup=is_update_setup,
        )
    )

    context = _dummy_session_context(session_data)
    difficulty = "advanced" if "advanced" in task_dir.name.lower() else "beginner"
    setup_path = task_dir / "setup.tf"
    answer_path = task_dir / "answer.tf"
    wrong_answer_path = task_dir / "wrong_answer.tf"

    errors.extend(
        _validate_tf_file(
            setup_path,
            context,
            allow_empty=not is_update_setup,
            difficulty=difficulty,
            run_terraform_cli=False,
        )
    )
    errors.extend(
        _validate_tf_file(
            answer_path,
            context,
            allow_empty=False,
            difficulty=difficulty,
            run_terraform_cli=True,
        )
    )

    if is_update_setup:
        setup_norm = "\n".join(
            line.strip()
            for line in setup_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        ans_norm = "\n".join(
            line.strip()
            for line in answer_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        if setup_norm == ans_norm:
            errors.append(
                "answer.tf must differ from setup.tf when answer_mode == 'update_setup'"
            )

    errors.extend(
        _validate_tf_file(
            wrong_answer_path,
            context,
            allow_empty=False,
            difficulty=difficulty,
            run_terraform_cli=True,
        )
    )
    ans_norm = "\n".join(
        line.strip()
        for line in answer_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    wrong_norm = "\n".join(
        line.strip()
        for line in wrong_answer_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    if wrong_norm == ans_norm:
        errors.append(
            "wrong_answer.tf must differ from answer.tf by intentionally misconfiguring a required property"
        )

    if errors:
        return ValidationResult(
            is_valid=False,
            reason="; ".join(errors[:6]),
            task_id=task_id,
            task_directory=str(task_dir),
        )

    return ValidationResult(
        is_valid=True,
        reason="All required files, session.json, Python AST, Jinja2, and Terraform templates passed validation",
        task_id=task_id,
        task_directory=str(task_dir),
    )


def validate_task_local(task_directory: str) -> dict[str, Any]:
    """Run full offline validation on every file in a task directory (Terraform, instruction.md, session.json, pytest AST)."""
    task_dir = Path(task_directory)
    res = validate_task_directory(task_dir.name, task_dir)
    return {
        "is_valid": res.is_valid,
        "task_id": res.task_id,
        "reason": res.reason,
    }
