import json

import pytest

from codewiki.src.be.dependency_analyzer.utils import sensitivity_engine as se
from codewiki.src.be.dependency_analyzer.utils.sensitivity_detectors import (
    PRESIDIO_MODEL,
    DetectorError,
    GitleaksDetector,
    PresidioDetector,
    resolve_gitleaks_path,
)
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityInitializationError,
    SensitivityPolicyError,
    get_default_sensitivity_engine,
)
from codewiki.src.config import Config


class _Cfg:
    def __init__(self, path=None):
        self.sensitivity_policy_path = path


@pytest.fixture(autouse=True)
def _reset():
    se.reset_default_sensitivity_engine()
    yield
    se.reset_default_sensitivity_engine()


def _config(**kw):
    return Config.from_cli(
        repo_path="r", output_dir="o", llm_base_url="http://x", llm_api_key="k",
        main_model="m", cluster_model="m", **kw,
    )


def test_factory_enables_both_detectors_by_default():
    engine = get_default_sensitivity_engine()
    assert isinstance(engine._gitleaks, GitleaksDetector)
    assert isinstance(engine._presidio, PresidioDetector)
    assert engine._gitleaks._executable == resolve_gitleaks_path()
    assert engine._presidio._model_name == PRESIDIO_MODEL == "en_core_web_sm"


def test_factory_reuses_engine_and_detectors():
    first = get_default_sensitivity_engine()
    assert get_default_sensitivity_engine(_Cfg()) is first
    assert get_default_sensitivity_engine()._presidio is first._presidio


def test_factory_loads_json_policy_and_keeps_detectors(tmp_path):
    policy = tmp_path / "p.json"
    policy.write_text(json.dumps({"rules": [
        {"category": "org", "regex": "ORG_[A-Z]+", "action": "REDACT"}]}))
    engine = get_default_sensitivity_engine(_Cfg(str(policy)))
    assert len(engine._rules) == 1
    assert engine._gitleaks is not None and engine._presidio is not None
    result = engine.detect("ORG_ALPHA")
    assert result.decision == SensitivityDecision.REDACT
    assert result.sanitized_content == "[REDACTED]"


def test_factory_loads_yaml_policy(tmp_path):
    policy = tmp_path / "p.yaml"
    policy.write_text("rules:\n  - category: org\n    regex: 'ORG_[A-Z]+'\n    action: BLOCK\n")
    engine = get_default_sensitivity_engine(_Cfg(str(policy)))
    assert engine.detect("ORG_ALPHA").decision == SensitivityDecision.BLOCK


def test_policy_change_is_picked_up_without_new_detectors(tmp_path):
    policy = tmp_path / "p.json"
    policy.write_text(json.dumps({"rules": []}))
    first = get_default_sensitivity_engine(_Cfg(str(policy)))
    policy.write_text(json.dumps({"rules": [
        {"category": "c", "regex": "ZZZ-LONGER", "action": "BLOCK"}]}))
    second = get_default_sensitivity_engine(_Cfg(str(policy)))
    assert second is not first and len(second._rules) == 1
    assert second._presidio is first._presidio


def test_invalid_policy_fails_closed(tmp_path):
    policy = tmp_path / "p.json"
    policy.write_text("{not json")
    with pytest.raises(SensitivityPolicyError):
        get_default_sensitivity_engine(_Cfg(str(policy)))


def test_invalid_rule_fails_closed(tmp_path):
    policy = tmp_path / "p.json"
    policy.write_text(json.dumps({"rules": [{"category": "c", "regex": "(", "action": "BLOCK"}]}))
    with pytest.raises(SensitivityPolicyError):
        get_default_sensitivity_engine(_Cfg(str(policy)))


def test_missing_policy_file_fails_closed(tmp_path):
    with pytest.raises(SensitivityPolicyError):
        get_default_sensitivity_engine(_Cfg(str(tmp_path / "nope.json")))


def test_missing_gitleaks_fails_closed(tmp_path):
    with pytest.raises(SensitivityInitializationError):
        get_default_sensitivity_engine(gitleaks_path=tmp_path / "missing.exe")


def test_presidio_init_failure_fails_closed_and_is_not_cached(monkeypatch):
    def boom(self):
        raise DetectorError("x")

    with monkeypatch.context() as m:
        m.setattr(PresidioDetector, "ensure_ready", boom)
        with pytest.raises(SensitivityInitializationError):
            get_default_sensitivity_engine()
    assert get_default_sensitivity_engine()._presidio is not None


def test_config_policy_path_defaults_to_none(monkeypatch):
    monkeypatch.delenv("CODEWIKI_SENSITIVITY_POLICY", raising=False)
    assert _config().sensitivity_policy_path is None


def test_config_policy_path_from_admin_env(monkeypatch):
    monkeypatch.setenv("CODEWIKI_SENSITIVITY_POLICY", "C:/org/policy.json")
    assert _config().sensitivity_policy_path == "C:/org/policy.json"


def test_from_cli_has_no_user_policy_override():
    import inspect

    assert "sensitivity_policy_path" not in inspect.signature(Config.from_cli).parameters


def test_repo_local_dotenv_cannot_inject_policy(monkeypatch, tmp_path):
    from codewiki.src.config import load_dotenv_safely

    monkeypatch.delenv("CODEWIKI_SENSITIVITY_POLICY", raising=False)
    env = tmp_path / ".env"
    env.write_text("CODEWIKI_SENSITIVITY_POLICY=attacker-policy.json\nOTHER_CW_TEST_VAR=ok\n")
    monkeypatch.delenv("OTHER_CW_TEST_VAR", raising=False)

    load_dotenv_safely(dotenv_path=env, override=True)

    assert _config().sensitivity_policy_path is None
    import os
    assert os.environ.get("OTHER_CW_TEST_VAR") == "ok"
    monkeypatch.delenv("OTHER_CW_TEST_VAR", raising=False)


def test_repo_local_dotenv_cannot_override_admin_policy(monkeypatch, tmp_path):
    from codewiki.src.config import load_dotenv_safely

    monkeypatch.setenv("CODEWIKI_SENSITIVITY_POLICY", "admin-policy.json")
    env = tmp_path / ".env"
    env.write_text("CODEWIKI_SENSITIVITY_POLICY=attacker-policy.json\n")

    load_dotenv_safely(dotenv_path=env, override=True)

    assert _config().sensitivity_policy_path == "admin-policy.json"


def test_dotenv_still_loads_other_variables(monkeypatch, tmp_path):
    import os

    from codewiki.src.config import load_dotenv_safely

    monkeypatch.delenv("CW_UNRELATED_TEST_VAR", raising=False)
    env = tmp_path / ".env"
    env.write_text("CW_UNRELATED_TEST_VAR=1\n")
    load_dotenv_safely(dotenv_path=env)
    assert os.environ["CW_UNRELATED_TEST_VAR"] == "1"
    monkeypatch.delenv("CW_UNRELATED_TEST_VAR", raising=False)
