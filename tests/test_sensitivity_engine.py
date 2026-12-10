import pytest

from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityEngine,
    SensitivityPolicyError,
)


def test_allow_when_no_rule_matches():
    engine = SensitivityEngine(policy={"rules": [{
        "category": "credentials",
        "regex": r"private[_-]?token=[A-Za-z0-9]+",
        "action": "REDACT",
    }]})

    result = engine.detect("ordinary source code")

    assert result.decision == SensitivityDecision.ALLOW
    assert result.detected_category is None
    assert result.finding_count == 0
    assert result.sanitized_content == "ordinary source code"


def test_redact_matches_without_returning_value():
    engine = SensitivityEngine(policy={"rules": [{
        "category": "organization-secret",
        "regex": r"CONFIDENTIAL_[A-Z]+=\S+",
        "action": "REDACT",
        "replacement": "[REDACTED]",
    }]})

    result = engine.detect("CONFIDENTIAL_REGION=alpha")

    assert result.decision == SensitivityDecision.REDACT
    assert result.detected_category == "organization-secret"
    assert result.finding_count == 1
    assert result.sanitized_content == "[REDACTED]"
    assert "alpha" not in result.reason


def test_block_matches_and_returns_no_sanitized_content():
    engine = SensitivityEngine(policy={"rules": [{
        "category": "restricted",
        "regex": r"internal-classified-marker",
        "action": "BLOCK",
    }]})

    result = engine.detect("prefix internal-classified-marker suffix")

    assert result.decision == SensitivityDecision.BLOCK
    assert result.detected_category == "restricted"
    assert result.finding_count == 1
    assert result.sanitized_content is None


def test_json_policy_loads(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(
        '{"rules":[{"category":"token","regex":"ORG_TOKEN=\\\\w+","action":"REDACT"}]}',
        encoding="utf-8",
    )
    engine = SensitivityEngine(policy_path=policy)

    result = engine.detect("ORG_TOKEN=sample")

    assert result.decision == SensitivityDecision.REDACT


def test_yaml_policy_loads(tmp_path):
    pytest.importorskip("yaml")
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "rules:\n"
        "  - category: confidential\n"
        "    regex: 'ORG_SECRET:\\S+'\n"
        "    action: REDACT\n"
        "    replacement: '[REMOVED]'\n",
        encoding="utf-8",
    )
    engine = SensitivityEngine(policy_path=policy)

    result = engine.detect("ORG_SECRET:value")

    assert result.decision == SensitivityDecision.REDACT
    assert result.sanitized_content == "[REMOVED]"


@pytest.mark.parametrize("policy", [
    {"rules": "not-a-list"},
    {"rules": [{"category": "x", "regex": "(", "action": "REDACT"}]},
    {"rules": [{"category": "x", "regex": "secret", "action": "UNKNOWN"}]},
])
def test_invalid_policy_fails_closed(policy):
    with pytest.raises(SensitivityPolicyError):
        SensitivityEngine(policy=policy)


def test_missing_policy_fails_closed(tmp_path):
    with pytest.raises(SensitivityPolicyError):
        SensitivityEngine(policy_path=tmp_path / "missing.json")


def test_detection_failure_returns_block(monkeypatch):
    engine = SensitivityEngine(policy={"rules": [{
        "category": "secret",
        "regex": "secret",
        "action": "REDACT",
    }]})

    def fail(_rule, _content):
        raise RuntimeError("detector unavailable")

    monkeypatch.setattr(engine, "_apply_redaction", fail)
    result = engine.detect("secret")

    assert result.decision == SensitivityDecision.BLOCK
    assert result.finding_count == 0
    assert result.sanitized_content is None
