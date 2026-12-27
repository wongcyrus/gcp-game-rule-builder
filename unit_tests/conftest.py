import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GCP_RULE_TESTS_ROOT", "/tmp/gcp-game-rule/tests")
os.environ.setdefault("GCP_RULE_GAME_NAME", "game01")
os.environ.setdefault("GCP_RULE_PYTEST_ROOTDIR", "/tmp/gcp-game-rule")
os.environ.setdefault("GCP_RULE_DOCS_ROOT", "/tmp/gcp-docs")
os.environ.setdefault("GCP_RULE_UNSUCCESSFUL_ROOT", "/tmp/gcp-game-rule/unsuccessful")

os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-vertex-project-a")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")

os.environ.setdefault("ADK_IDEA_MODEL_ID", "gemini-3.8-flash")
os.environ.setdefault("ADK_GENERATOR_MODEL_ID", "gemini-4-carbon")
os.environ.setdefault("ADK_FIXER_MODEL_ID", "gemini-4-carbon")
os.environ.setdefault("ADK_REVIEWER_MODEL_ID", "gemini-4-carbon")
os.environ.setdefault("ADK_EMBEDDING_MODEL_ID", "gemini-embedding-001")

os.environ.setdefault("GCP_TARGET_PROJECT_ID", "test-target-project-b")
os.environ.setdefault("GCP_TARGET_REGION", "us-central1")
