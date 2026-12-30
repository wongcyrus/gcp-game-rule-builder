"""Centralized configuration for Vertex AI ADK agents and Target Project B testing."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from agents.gcp_policy import FORBIDDEN_TF_RESOURCE_TYPES


def _parse_dotenv_value(raw: str, line_number: int) -> str:
    value = raw.strip()
    if value == "":
        return ""
    if value[0] in {"'", '"'}:
        quote = value[0]
        if len(value) < 2 or value[-1] != quote:
            raise RuntimeError(f"Invalid .env line {line_number}: unmatched quote")
        return value[1:-1]
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def _load_dotenv_if_exists() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return

    for line_number, line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if stripped == "" or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].strip()
        if "=" not in stripped:
            raise RuntimeError(f"Invalid .env line {line_number}: expected KEY=VALUE")
        key, raw_value = stripped.split("=", 1)
        env_key = key.strip()
        if env_key == "":
            raise RuntimeError(f"Invalid .env line {line_number}: missing key")
        env_value = _parse_dotenv_value(raw_value, line_number)
        os.environ.setdefault(env_key, env_value)


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value.strip()


def _optional_env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() != "" else default


def _required_absolute_path_env(name: str) -> Path:
    raw = _required_env(name)
    value = Path(raw)
    if not (value.is_absolute() or raw.startswith("/")):
        raise RuntimeError(
            f"Environment variable {name} must be an absolute path, got: {value}"
        )
    return value


def _split_extra_roots(raw: str) -> tuple[Path, ...]:
    if not raw.strip():
        return ()
    roots: list[Path] = []
    for chunk in raw.split(os.pathsep):
        for piece in chunk.split(","):
            cleaned = piece.strip()
            if cleaned:
                roots.append(Path(cleaned))
    return tuple(roots)


@dataclass(frozen=True)
class Paths:
    tests_root: Path
    game_name: str
    pytest_rootdir: Path
    gcp_docs_root: Path
    unsuccessful_root: Path
    extra_memory_roots: tuple[Path, ...] = ()

    @property
    def game_root(self) -> Path:
        """Dynamic game root based on game_name."""
        return self.tests_root / self.game_name

    @property
    def unsuccessful_game_root(self) -> Path:
        """Unsuccessful tasks directory for the current game."""
        return self.unsuccessful_root / self.game_name

    @property
    def unsuccessful_game_name(self) -> str:
        """Unsuccessful game folder name for filesystem operations."""
        return f"unsuccessful/{self.game_name}"

    @property
    def reports_root(self) -> Path:
        """Base directory for workflow reports and artifacts."""
        return self.pytest_rootdir


@dataclass(frozen=True)
class AdkModelConfig:
    """Configuration for Project A (Vertex AI GCP + Google ADK — no AI Studio)."""

    project_id: str
    location: str = "global"
    use_vertexai: bool = True
    model_id: str = "gemini-4-carbon"
    idea_model_id: str = "gemini-3.8-flash"
    curriculum_planner_model_id: str = "gemini-3.8-flash"
    novelty_judge_model_id: str = "gemini-3.8-flash"
    generator_model_id: str = "gemini-4-carbon"
    fixer_model_id: str = "gemini-4-carbon"
    reviewer_model_id: str = "gemini-4-carbon"
    embedding_model_id: str = "gemini-embedding-001"
    max_tokens: int = 8192
    idea_max_tokens: int = 32768
    curriculum_planner_max_tokens: int = 8192
    novelty_judge_max_tokens: int = 4096
    generator_max_tokens: int = 32768
    fixer_max_tokens: int = 32768
    reviewer_max_tokens: int = 32768
    temperature: float = 0.2
    idea_temperature: float = 0.5
    curriculum_planner_temperature: float = 0.4
    novelty_judge_temperature: float = 0.1
    thinking_level: str | None = None

    def validate_vertex_env(self) -> None:
        """Enforce Vertex AI GCP routing (no AI Studio API keys) and export env vars."""
        if not self.use_vertexai:
            raise RuntimeError(
                "AI Studio is disabled; GOOGLE_GENAI_USE_VERTEXAI must be TRUE."
            )
        if not self.project_id:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set for Vertex AI.")
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
        os.environ["GOOGLE_CLOUD_PROJECT"] = self.project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = self.location

    def get_model_id_for_role(self, role: str) -> str:
        """Return the configured Gemini model ID for an ADK agent role."""
        normalized = role.strip().lower()
        if normalized == "idea":
            return self.idea_model_id or self.model_id
        if normalized == "curriculum_planner":
            return self.curriculum_planner_model_id or self.idea_model_id or self.model_id
        if normalized == "novelty_judge":
            return self.novelty_judge_model_id or self.idea_model_id or self.model_id
        if normalized == "generator":
            return self.generator_model_id or self.model_id
        if normalized == "fixer":
            return self.fixer_model_id or self.model_id
        if normalized == "reviewer":
            return self.reviewer_model_id or self.fixer_model_id or self.model_id
        raise ValueError(
            f"Unknown ADK agent role {role!r}; expected 'idea', 'curriculum_planner', 'novelty_judge', 'generator', 'fixer', or 'reviewer'."
        )

    def get_max_tokens_for_role(self, role: str) -> int:
        normalized = role.strip().lower()
        if normalized == "idea":
            return self.idea_max_tokens
        if normalized == "curriculum_planner":
            return self.curriculum_planner_max_tokens
        if normalized == "novelty_judge":
            return self.novelty_judge_max_tokens
        if normalized == "generator":
            return self.generator_max_tokens
        if normalized == "fixer":
            return self.fixer_max_tokens
        if normalized == "reviewer":
            return self.reviewer_max_tokens
        raise ValueError(f"Unknown ADK agent role {role!r}")

    def get_temperature_for_role(self, role: str) -> float:
        normalized = role.strip().lower()
        if normalized == "idea":
            return self.idea_temperature
        if normalized == "curriculum_planner":
            return self.curriculum_planner_temperature
        if normalized == "novelty_judge":
            return self.novelty_judge_temperature
        return self.temperature

    def get_generate_content_config_for_role(self, role: str) -> Any:
        """Build a google.genai.types.GenerateContentConfig for the given agent role."""
        from google.genai import types

        kwargs: dict[str, Any] = {
            "max_output_tokens": self.get_max_tokens_for_role(role),
            "temperature": self.get_temperature_for_role(role),
        }
        if self.thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )
        return types.GenerateContentConfig(**kwargs)

    def create_genai_client(self) -> Any:
        """Instantiate a Vertex AI google.genai.Client for embeddings or direct calls."""
        self.validate_vertex_env()
        from google import genai

        return genai.Client(
            vertexai=True,
            project=self.project_id,
            location=self.location,
        )


@dataclass(frozen=True)
class GcpTargetConfig:
    """Configuration for Project B (Sandbox test project via Cross-Project IAM / SA Impersonation)."""

    target_project_id: str
    target_region: str = "us-central1"
    target_impersonate_sa: str | None = None
    lab_sa_email: str | None = None

    @property
    def impersonate_sa(self) -> str | None:
        return self.target_impersonate_sa

    def create_credentials(self, scopes: tuple[str, ...] | None = None) -> tuple[Any, str]:
        """Resolve ADC credentials, optionally impersonating target_impersonate_sa (no JSON keys)."""
        import google.auth

        resolved_scopes = list(scopes) if scopes else ["https://www.googleapis.com/auth/cloud-platform"]
        source_creds, _ = google.auth.default(scopes=resolved_scopes)
        if self.target_impersonate_sa:
            from google.auth import impersonated_credentials

            creds = impersonated_credentials.Credentials(
                source_credentials=source_creds,
                target_principal=self.target_impersonate_sa,
                target_scopes=resolved_scopes,
            )
            return creds, self.target_project_id
        return source_creds, self.target_project_id

    def to_env_dict(self) -> dict[str, str]:
        """Return environment variables for subprocess pytest / terraform runs targeting Project B."""
        env = {
            "GCP_TARGET_PROJECT_ID": self.target_project_id,
            "GCP_TARGET_REGION": self.target_region,
            "GOOGLE_PROJECT": self.target_project_id,
            "GOOGLE_REGION": self.target_region,
        }
        if self.target_impersonate_sa:
            env["GCP_TARGET_IMPERSONATE_SA"] = self.target_impersonate_sa
            env["GOOGLE_IMPERSONATE_SERVICE_ACCOUNT"] = self.target_impersonate_sa
        if self.lab_sa_email:
            env["GCP_LAB_SA_EMAIL"] = self.lab_sa_email
        return env


def load_gcp_target_config() -> GcpTargetConfig:
    """Load Project B target configuration from environment (no SA JSON key files)."""
    return GcpTargetConfig(
        target_project_id=_required_env("GCP_TARGET_PROJECT_ID"),
        target_region=_optional_env("GCP_TARGET_REGION", "us-central1"),
        target_impersonate_sa=_optional_env("GCP_TARGET_IMPERSONATE_SA") or None,
        lab_sa_email=_optional_env("GCP_LAB_SA_EMAIL") or None,
    )


@dataclass(frozen=True)
class ValidationConfig:
    base_task_root: Path
    required_files: tuple[str, ...] = (
        "__init__.py",
        "challenge.md",
        "instruction.md",
        "concept.md",
        "session.json",
        "setup.tf",
        "answer.tf",
        "wrong_answer.tf",
        "test_01_setup.py",
        "test_02_ready.py",
        "test_03_answer.py",
        "test_05_check.py",
        "test_06_cleanup.py",
    )
    tf_files: tuple[str, ...] = ("setup.tf", "answer.tf", "wrong_answer.tf")
    template_files: tuple[str, ...] = (
        "setup.tf",
        "answer.tf",
        "wrong_answer.tf",
        "challenge.md",
        "instruction.md",
    )
    restricted_tf_resource_types: tuple[str, ...] = FORBIDDEN_TF_RESOURCE_TYPES


_load_dotenv_if_exists()

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DOCS_ROOT_RAW = _optional_env("GCP_RULE_DOCS_ROOT")
_RESOLVED_DOCS_ROOT = (
    Path(_DOCS_ROOT_RAW) if _DOCS_ROOT_RAW else (_REPO_ROOT / "docs")
)

PATHS = Paths(
    tests_root=_required_absolute_path_env("GCP_RULE_TESTS_ROOT"),
    game_name=_required_env("GCP_RULE_GAME_NAME"),
    pytest_rootdir=_required_absolute_path_env("GCP_RULE_PYTEST_ROOTDIR"),
    gcp_docs_root=_RESOLVED_DOCS_ROOT,
    unsuccessful_root=_required_absolute_path_env("GCP_RULE_UNSUCCESSFUL_ROOT"),
    extra_memory_roots=_split_extra_roots(_optional_env("GCP_RULE_EXTRA_MEMORY_ROOTS", "")),
)

_USE_VERTEX_RAW = _optional_env("GOOGLE_GENAI_USE_VERTEXAI", "TRUE").lower()
if _USE_VERTEX_RAW not in {"1", "true", "yes"}:
    raise RuntimeError(
        "GOOGLE_GENAI_USE_VERTEXAI must be TRUE (Vertex AI GCP only; AI Studio is not supported)."
    )

ADK_CONFIG = AdkModelConfig(
    project_id=_required_env("GOOGLE_CLOUD_PROJECT"),
    location=_optional_env("GOOGLE_CLOUD_LOCATION", "global"),
    use_vertexai=True,
    model_id=_optional_env("ADK_MODEL_ID", "gemini-4-carbon"),
    idea_model_id=_optional_env("ADK_IDEA_MODEL_ID", "gemini-3.8-flash"),
    curriculum_planner_model_id=_optional_env(
        "ADK_CURRICULUM_PLANNER_MODEL_ID",
        _optional_env("ADK_IDEA_MODEL_ID", "gemini-3.8-flash"),
    ),
    novelty_judge_model_id=_optional_env(
        "ADK_NOVELTY_JUDGE_MODEL_ID",
        _optional_env("ADK_IDEA_MODEL_ID", "gemini-3.8-flash"),
    ),
    generator_model_id=_optional_env("ADK_GENERATOR_MODEL_ID", "gemini-4-carbon"),
    fixer_model_id=_optional_env("ADK_FIXER_MODEL_ID", "gemini-4-carbon"),
    reviewer_model_id=_optional_env("ADK_REVIEWER_MODEL_ID", "gemini-4-carbon"),
    embedding_model_id=_optional_env("ADK_EMBEDDING_MODEL_ID", "gemini-embedding-001"),
    max_tokens=int(_optional_env("ADK_MAX_TOKENS", "8192")),
    idea_max_tokens=int(_optional_env("ADK_IDEA_MAX_TOKENS", "32768")),
    curriculum_planner_max_tokens=int(_optional_env("ADK_CURRICULUM_PLANNER_MAX_TOKENS", "8192")),
    novelty_judge_max_tokens=int(_optional_env("ADK_NOVELTY_JUDGE_MAX_TOKENS", "4096")),
    generator_max_tokens=int(_optional_env("ADK_GENERATOR_MAX_TOKENS", "32768")),
    fixer_max_tokens=int(_optional_env("ADK_FIXER_MAX_TOKENS", "32768")),
    reviewer_max_tokens=int(_optional_env("ADK_REVIEWER_MAX_TOKENS", "32768")),
    temperature=float(_optional_env("ADK_TEMPERATURE", "0.2")),
    idea_temperature=float(_optional_env("ADK_IDEA_TEMPERATURE", "0.5")),
    curriculum_planner_temperature=float(_optional_env("ADK_CURRICULUM_PLANNER_TEMPERATURE", "0.4")),
    novelty_judge_temperature=float(_optional_env("ADK_NOVELTY_JUDGE_TEMPERATURE", "0.1")),
    thinking_level=_optional_env("ADK_THINKING_LEVEL") or None,
)

ENABLE_GOOGLE_DOCS_MCP = _optional_env("ENABLE_GOOGLE_DOCS_MCP", "true").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_CURRICULUM_PLANNER = _optional_env("ENABLE_CURRICULUM_PLANNER", "true").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_NOVELTY_JUDGE = _optional_env("ENABLE_NOVELTY_JUDGE", "true").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_FAIRNESS_REVIEW = _optional_env("ENABLE_FAIRNESS_REVIEW", "true").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_WRONG_ANSWER_CHECK = _optional_env("ENABLE_WRONG_ANSWER_CHECK", "true").lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_AGENT_SKILLS = _optional_env("ENABLE_AGENT_SKILLS", "true").lower() in {
    "1",
    "true",
    "yes",
}
AUTO_ENABLE_TARGET_APIS = _optional_env("AUTO_ENABLE_TARGET_APIS", "false").lower() in {
    "1",
    "true",
    "yes",
}
MAX_COST_USD = float(_optional_env("MAX_COST_USD", "50.0"))
GCP_SKILLS_DIRS = _optional_env("GCP_SKILLS_DIRS", "")
GCP_OFFICIAL_SKILLS = _optional_env("GCP_OFFICIAL_SKILLS", "")

GCP_TARGET_CONFIG = load_gcp_target_config()
TARGET_CONFIG = GCP_TARGET_CONFIG

VALIDATION_CONFIG = ValidationConfig(base_task_root=PATHS.game_root)
