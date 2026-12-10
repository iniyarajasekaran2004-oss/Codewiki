import pytest

from codewiki.src.be.dependency_analyzer.utils import sensitivity_detectors as sd
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityEngine,
)

# Synthetic values, assembled at runtime so no literal credential sits in the file.
FAKE_TOKEN = "ghp_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"
FAKE_CONTENT = f'github_token = "{FAKE_TOKEN}"\n'
FAKE_EMAIL = "jane.synthetic" + "@example.org"
FAKE_CARD = "4111 1111 1111 1111"


@pytest.fixture(scope="module")
def gitleaks():
    return sd.GitleaksDetector()


@pytest.fixture(scope="module")
def presidio():
    return sd.PresidioDetector()


class _StubGitleaks:
    def __init__(self, findings=(), error=False):
        self.findings, self.error = list(findings), error

    def scan(self, content):
        if self.error:
            raise sd.DetectorError("boom")
        return self.findings


class _StubPresidio:
    def __init__(self, findings=(), error=False):
        self.findings, self.error = list(findings), error

    def analyze(self, content):
        if self.error:
            raise sd.DetectorError("boom")
        return self.findings

    def anonymize(self, content, findings):
        return "[REDACTED]"


def test_gitleaks_detects_synthetic_secret(gitleaks):
    findings = gitleaks.scan(FAKE_CONTENT)
    assert findings
    assert FAKE_TOKEN not in repr(findings)


def test_gitleaks_clean_content(gitleaks):
    assert gitleaks.scan("def add(a, b):\n    return a + b\n") == []


def test_gitleaks_missing_executable_raises(tmp_path):
    with pytest.raises(sd.DetectorError):
        sd.GitleaksDetector(tmp_path / "missing.exe").scan("x")


def test_presidio_detects_email(presidio):
    findings = presidio.analyze(f"Contact {FAKE_EMAIL} for details")
    assert any(f.entity_type == "EMAIL_ADDRESS" for f in findings)
    assert FAKE_EMAIL not in repr(findings)


def test_presidio_uses_small_model_only():
    assert sd.PRESIDIO_MODEL == "en_core_web_sm"


def test_presidio_missing_model_fails_without_download():
    with pytest.raises(sd.DetectorError):
        sd.PresidioDetector(model_name="en_core_web_nonexistent_zz").analyze("hello")


def test_engine_redacts_pii(presidio):
    result = SensitivityEngine(presidio=presidio).detect(f"mail {FAKE_EMAIL} now")
    assert result.decision == SensitivityDecision.REDACT
    assert FAKE_EMAIL not in result.sanitized_content
    assert "[REDACTED]" in result.sanitized_content
    assert FAKE_EMAIL not in result.reason and FAKE_EMAIL not in (result.detected_category or "")


def test_engine_blocks_secret_via_gitleaks(gitleaks):
    result = SensitivityEngine(gitleaks=gitleaks).detect(FAKE_CONTENT)
    assert result.decision == SensitivityDecision.BLOCK
    assert result.sanitized_content is None
    assert FAKE_TOKEN not in result.reason and FAKE_TOKEN not in (result.detected_category or "")


def test_engine_blocks_high_risk_pii(presidio):
    result = SensitivityEngine(presidio=presidio).detect(f"card {FAKE_CARD}")
    assert result.decision == SensitivityDecision.BLOCK
    assert result.sanitized_content is None
    assert FAKE_CARD not in (result.detected_category or "")


def test_engine_combines_both_tools(gitleaks, presidio):
    result = SensitivityEngine(gitleaks=gitleaks, presidio=presidio).detect(
        FAKE_CONTENT + f"owner {FAKE_EMAIL}\n"
    )
    assert result.decision == SensitivityDecision.BLOCK
    assert "secret:" in result.detected_category and "pii:EMAIL_ADDRESS" in result.detected_category
    assert result.finding_count >= 2


def test_combined_clean_content_allowed(gitleaks, presidio):
    result = SensitivityEngine(gitleaks=gitleaks, presidio=presidio).detect("x = 1 + 2\n")
    assert result.decision == SensitivityDecision.ALLOW


def test_custom_rules_preserved_with_tools():
    engine = SensitivityEngine(
        policy={"rules": [{"category": "org", "regex": r"ORG_[A-Z]+", "action": "REDACT"}]},
        gitleaks=_StubGitleaks(),
        presidio=_StubPresidio(),
    )
    result = engine.detect("ORG_ALPHA")
    assert result.decision == SensitivityDecision.REDACT
    assert result.sanitized_content == "[REDACTED]"


def test_gitleaks_failure_fails_closed():
    result = SensitivityEngine(gitleaks=_StubGitleaks(error=True)).detect("anything")
    assert result.decision == SensitivityDecision.BLOCK
    assert result.sanitized_content is None


def test_presidio_failure_fails_closed():
    result = SensitivityEngine(presidio=_StubPresidio(error=True)).detect("anything")
    assert result.decision == SensitivityDecision.BLOCK


def test_gitleaks_nonzero_exit_is_error(monkeypatch, tmp_path):
    exe = tmp_path / "gl.exe"
    exe.write_text("")

    class _Proc:
        returncode = 1

    monkeypatch.setattr(sd.subprocess, "run", lambda *a, **k: _Proc())
    with pytest.raises(sd.DetectorError):
        sd.GitleaksDetector(exe).scan("x")


def test_one_tool_failing_blocks_even_if_other_clean():
    result = SensitivityEngine(
        gitleaks=_StubGitleaks(), presidio=_StubPresidio(error=True)
    ).detect("clean")
    assert result.decision == SensitivityDecision.BLOCK
