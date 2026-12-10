"""Repository-wide sensitivity screening for the MCP ``analyze_repo`` flow.

Every eligible text file (including ``.env`` and ``.txt``, which the code-only
dependency graph never sees) is screened with the real ``IngestionGate``. Only
the relative path, decision and category are retained; file contents are never
stored, logged or returned, so REDACT/BLOCK content cannot reach LLM-facing data
through this report. If screening cannot complete, the error is raised and the
caller must fail closed.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from codewiki.src.be.dependency_analyzer.utils.ingestion_gate import (
    ALLOW,
    BLOCK,
    REDACT,
    IngestionGate,
)

logger = logging.getLogger(__name__)

REPORT_NAME = "repository_screening.json"

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".codewiki", ".idea", ".vscode",
    "node_modules", "venv", ".venv", "virtualenv", "site-packages",
    "__pycache__", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "dist", "build", "target", "coverage", "htmlcov",
})

_TEXT_SUFFIXES = frozenset({
    ".txt", ".env", ".md", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".conf", ".properties", ".csv", ".tsv", ".xml", ".html", ".sql", ".sh", ".ps1",
    ".bat", ".cmd", ".pem", ".key", ".log",
    ".py", ".java", ".js", ".jsx", ".ts", ".tsx", ".c", ".h", ".cpp", ".hpp", ".cc", ".hh",
    ".cs", ".kt", ".kts", ".rb", ".scala", ".sc", ".rs", ".dart", ".go", ".zig", ".lean",
    ".vue", ".php", ".swift",
})


class RepositoryScreeningError(RuntimeError):
    """Screening could not complete; the message never contains file contents."""


def _is_eligible(name: str) -> bool:
    lower = name.lower()
    return lower == ".env" or lower.startswith(".env.") or Path(lower).suffix in _TEXT_SUFFIXES


def discover_files(repo_path: Path, output_dir: Path | None = None) -> list[Path]:
    repo_path = repo_path.resolve()
    excluded = output_dir.resolve() if output_dir is not None else None
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not (current / d / "pyvenv.cfg").exists()
            and (excluded is None or (current / d).resolve() != excluded)
        )
        for filename in sorted(filenames):
            path = current / filename
            if _is_eligible(filename) and not path.is_symlink():
                files.append(path)
    return files


def screen_repository(
    repo_path: Path,
    output_dir: Path | None = None,
    gate: IngestionGate | None = None,
) -> dict[str, Any]:
    """Screen all eligible files; returns ``{"files": [...], "counts": {...}}``.

    Raises RepositoryScreeningError (without file contents) on any failure.
    """
    repo_path = repo_path.resolve()
    try:
        gate = gate or IngestionGate.default()
        entries: list[dict[str, Any]] = []
        counts = {ALLOW: 0, REDACT: 0, BLOCK: 0}
        for path in discover_files(repo_path, output_dir):
            raw = path.read_bytes()
            try:
                text: Any = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw  # the gate blocks non-text content
            result = gate.screen_text(text)
            counts[result.decision] += 1
            entries.append({
                "path": path.relative_to(repo_path).as_posix(),
                "decision": result.decision,
                "category": result.category,
            })
    except Exception as exc:  # noqa: BLE001 — fail closed without exposing contents
        logger.error("Repository screening failed (%s)", type(exc).__name__)
        raise RepositoryScreeningError(
            f"Repository screening failed ({type(exc).__name__}); analysis aborted"
        ) from None
    logger.info(
        "Repository screening: %d files, %d redacted, %d blocked",
        len(entries), counts[REDACT], counts[BLOCK],
    )
    return {"total_files": len(entries), "counts": counts, "files": entries}
