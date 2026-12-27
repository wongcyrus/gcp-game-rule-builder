from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import pytest_runner
from workflow.models import SessionExpiredError


def test_derive_task_session_seed_and_shuffle() -> None:
    s1 = pytest_runner.derive_task_session_seed("001_gcs", phase="answer", base_seed=42)
    s2 = pytest_runner.derive_task_session_seed("001_gcs", phase="answer", base_seed=42)
    s3 = pytest_runner.derive_task_session_seed("001_gcs", phase="wrong_answer", base_seed=42)
    assert s1 == s2
    assert s1 != s3

    dirs = [Path("003_c"), Path("001_a"), Path("002_b")]
    shuffled1 = pytest_runner.shuffle_task_directories(dirs, seed=99)
    shuffled2 = pytest_runner.shuffle_task_directories(dirs, seed=99)
    assert shuffled1 == shuffled2
    assert set(shuffled1) == set(dirs)


def _mock_popen_with_junit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    returncode: int,
    junit_xml_body: str,
    stdout_text: str = "pytest output",
):
    captured_envs: list[dict[str, str]] = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured_envs.append(dict(kwargs.get("env") or {}))
            stdout_fh = kwargs.get("stdout")
            if stdout_fh is not None:
                stdout_fh.write(stdout_text)
                stdout_fh.flush()
            for arg in cmd:
                if isinstance(arg, str) and arg.startswith("--junitxml="):
                    xml_path = Path(arg.split("=", 1)[1])
                    xml_path.write_text(junit_xml_body, encoding="utf-8")
            self._rc = returncode
            self.returncode = returncode

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(pytest_runner.subprocess, "Popen", FakePopen)
    return captured_envs


def test_run_task_pytest_full_skip_and_wrong_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "001_gcs_bucket"
    task_dir.mkdir()
    (task_dir / "wrong_answer.tf").write_text("# wrong", encoding="utf-8")

    # 1. full_answer mode: all pass
    full_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="5">'
        '<testcase classname="test_01_setup" name="test_setup" time="1.0"/>'
        '<testcase classname="test_02_ready" name="test_ready" time="0.5"/>'
        '<testcase classname="test_03_answer" name="test_answer" time="2.0"/>'
        '<testcase classname="test_05_check" name="test_check" time="1.0"/>'
        '<testcase classname="test_06_cleanup" name="test_cleanup" time="1.0"/>'
        "</testsuite>"
    )
    envs_full = _mock_popen_with_junit(monkeypatch, returncode=0, junit_xml_body=full_xml)
    res_full = pytest_runner.run_task_pytest("001_gcs_bucket", task_dir, session_seed=7)
    assert res_full.is_valid is True
    assert "SKIP_ANSWER_TESTS" not in envs_full[0]
    assert "ANSWER_TEMPLATE_FILE" not in envs_full[0]

    # 2. skip_answer mode: test_03 skipped, test_05 failed, test_06 passed -> valid!
    skip_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="5">'
        '<testcase classname="test_01_setup" name="test_setup" time="1.0"/>'
        '<testcase classname="test_02_ready" name="test_ready" time="0.5"/>'
        '<testcase classname="test_03_answer" name="test_answer" time="0.0"><skipped/></testcase>'
        '<testcase classname="test_05_check" name="test_check" time="1.0"><failure message="missing"/></testcase>'
        '<testcase classname="test_06_cleanup" name="test_cleanup" time="1.0"/>'
        "</testsuite>"
    )
    envs_skip = _mock_popen_with_junit(monkeypatch, returncode=1, junit_xml_body=skip_xml)
    res_skip = pytest_runner.run_task_pytest(
        "001_gcs_bucket", task_dir, skip_answer=True, session_seed=7
    )
    assert res_skip.is_valid is True
    assert envs_skip[0]["SKIP_ANSWER_TESTS"] == "True"

    # 3. wrong_answer mode: test_03 passed, test_05 failed, test_06 passed -> valid!
    wrong_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuite tests="5">'
        '<testcase classname="test_01_setup" name="test_setup" time="1.0"/>'
        '<testcase classname="test_02_ready" name="test_ready" time="0.5"/>'
        '<testcase classname="test_03_answer" name="test_answer" time="2.0"/>'
        '<testcase classname="test_05_check" name="test_check" time="1.0"><failure message="wrong prop"/></testcase>'
        '<testcase classname="test_06_cleanup" name="test_cleanup" time="1.0"/>'
        "</testsuite>"
    )
    envs_wrong = _mock_popen_with_junit(monkeypatch, returncode=1, junit_xml_body=wrong_xml)
    res_wrong = pytest_runner.run_task_pytest(
        "001_gcs_bucket", task_dir, wrong_answer=True, session_seed=7
    )
    assert res_wrong.is_valid is True
    assert envs_wrong[0]["ANSWER_TEMPLATE_FILE"] == "wrong_answer.tf"


def test_run_task_pytest_detects_expired_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "001_gcs_bucket"
    task_dir.mkdir()
    _mock_popen_with_junit(
        monkeypatch,
        returncode=1,
        junit_xml_body='<testsuite tests="0"/>',
        stdout_text="google.auth.exceptions.RefreshError: Reauthentication is needed",
    )
    with pytest.raises(SessionExpiredError):
        pytest_runner.run_task_pytest("001_gcs_bucket", task_dir)
