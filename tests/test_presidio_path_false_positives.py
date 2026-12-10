"""Synthetic tests: filesystem paths and component ids are not Presidio URL/ORGANIZATION
false positives, while genuine URLs, e-mail, secrets-like text and PII stay protected."""

import pytest

from codewiki.src.be.dependency_analyzer.utils.sensitivity_detectors import (
    DetectorError,
    PiiFinding,
    PresidioDetector,
    drop_path_false_positives,
    is_code_path_token,
)

SAFE_TOKENS = [
    "pkg/cli.py",
    "pkg\\cli.py",
    "cli.py",
    "alpha/f0.py::C0",
    "src/main/java/com/acme/App.java::App",
    "src/main/java/com/acme/App.java",
    "web/app.js",
    "lib/util.ts::helper",
    "C:\\repo\\src\\a.py",
    "C:/repo/src/a.py",
    "./pkg/cli.py",
    "../pkg/cli.py",
    "/usr/local/src/mod.py",
    "pkg/cli.py:42",
    "pkg/sub.dir/cli.py",
    "Makefile.am::Makefile.am",
]

UNSAFE_TOKENS = [
    "http://example.com/a.py",
    "https://example.com/x",
    "https://a.io/b.py",
    "www.example.com",
    "www.example.com/a.py",
    "example.com/page.py",
    "example.com",
    "example.org",
    "user@example.com",
    "a@b.com",
    "https://example.com/a.py?token=abc",
    "pkg/cli.py#frag",
    "ftp://host/a.py",
    "pkg/cli.exe",
    "pkg/data.bin",
]


@pytest.mark.parametrize("token", SAFE_TOKENS)
def test_code_paths_and_component_ids_recognized(token):
    assert is_code_path_token(token)


@pytest.mark.parametrize("token", UNSAFE_TOKENS)
def test_urls_hosts_and_emails_never_exempt(token):
    assert not is_code_path_token(token)


def _finding(content, needle, entity="URL"):
    start = content.index(needle)
    return PiiFinding(entity, start, start + len(needle), 0.5)


@pytest.mark.parametrize("entity", ["URL", "ORGANIZATION"])
def test_path_finding_dropped_for_path_entities(entity):
    text = "see pkg/cli.py::main for details"
    f = _finding(text, "cli.py", entity)
    assert drop_path_false_positives(text, [f]) == []


def test_other_entity_types_on_paths_are_never_dropped():
    text = "pkg/cli.py"
    for entity in ("EMAIL_ADDRESS", "PERSON", "PHONE_NUMBER", "US_SSN", "CREDIT_CARD"):
        f = _finding(text, "cli.py", entity)
        assert drop_path_false_positives(text, [f]) == [f]


def test_genuine_url_finding_kept():
    text = "fetch https://internal.example.com/a.py now"
    f = _finding(text, "https://internal.example.com/a.py")
    assert drop_path_false_positives(text, [f]) == [f]


def test_url_embedded_in_path_like_text_kept():
    text = "pkg/cli.py https://example.com/x"
    safe = _finding(text, "cli.py")
    real = _finding(text, "https://example.com/x")
    assert drop_path_false_positives(text, [safe, real]) == [real]


def test_email_url_fragment_kept():
    text = "contact a@b.com"
    f = _finding(text, "b.com")
    assert drop_path_false_positives(text, [f]) == [f]


@pytest.fixture(scope="module")
def presidio():
    detector = PresidioDetector()
    try:
        detector.ensure_ready()
    except DetectorError:
        pytest.skip("Presidio/spaCy model not available")
    return detector


@pytest.mark.parametrize("token", SAFE_TOKENS)
def test_real_presidio_does_not_flag_paths(presidio, token):
    findings = presidio.analyze(token)
    assert not [f for f in findings if f.entity_type in ("URL", "ORGANIZATION")]


@pytest.mark.parametrize(
    "text",
    [
        "see https://internal.example.com/dashboard for details",
        "http://example.com/a.py",
        "visit www.example.com today",
    ],
)
def test_real_presidio_still_flags_genuine_urls(presidio, text):
    assert any(f.entity_type == "URL" for f in presidio.analyze(text))


def test_real_presidio_still_flags_email_in_normal_text(presidio):
    text = "Edit pkg/cli.py and mail jane.doe@example.com about it"
    findings = presidio.analyze(text)
    assert any(f.entity_type == "EMAIL_ADDRESS" for f in findings)
    assert not any(f.entity_type in ("URL", "ORGANIZATION") and "cli.py" in text[f.start:f.end] for f in findings)


def test_real_presidio_still_flags_card_in_normal_text(presidio):
    text = "In pkg/cli.py the card 4111 1111 1111 1111 is used"
    assert any(f.entity_type == "CREDIT_CARD" for f in presidio.analyze(text))


def test_real_presidio_anonymize_keeps_paths_redacts_url(presidio):
    text = "pkg/cli.py::main calls https://internal.example.com/x"
    out = presidio.anonymize(text, presidio.analyze(text))
    assert "pkg/cli.py::main" in out and "internal.example.com" not in out
