"""Delivery contract gate.

A reviewer clones this repository, installs ``requirements.txt`` and runs pytest. These
tests fail the build when that would not work:

* every third-party module imported by the code or the tests is declared in
  ``requirements.txt`` (test-only packages are marked);
* the README documents the install, run and test commands, and the acceptance table;
* the run record contains the keys the delivery promises;
* no module writes to the production weights file.
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DISTRIBUTION_NAMES = {"yaml": "pyyaml", "dotenv": "python-dotenv"}
STANDARD = set(sys.stdlib_module_names)
SKIP_PARTS = {"__pycache__", ".pytest_cache", "runs", "build", "dist"}


def python_files(*roots: Path) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in SKIP_PARTS]
            for name in sorted(filenames):
                if name.endswith(".py"):
                    files.append(Path(dirpath) / name)
    return files


def imports_of(files: list[Path]) -> set[str]:
    found: set[str] = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


def local_names() -> set[str]:
    names = set()
    for path in python_files(ROOT):
        names.add(path.stem)
        relative = path.relative_to(ROOT)
        if len(relative.parts) > 1:
            names.add(relative.parts[0])
    return names


def declared_requirements() -> tuple[set[str], set[str]]:
    runtime: set[str] = set()
    test_only: set[str] = set()
    section = runtime
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            if "# test" in line:
                section = test_only
            continue
        name = stripped.split("==")[0].split(">=")[0].split("[")[0].strip().lower()
        section.add(name)
    return runtime, test_only


def test_every_import_is_declared_or_local():
    local = local_names()
    runtime, test_only = declared_requirements()
    declared = runtime | test_only
    imported = imports_of(python_files(ROOT / "app", ROOT / "scripts", ROOT / "tests"))
    third_party = {
        DISTRIBUTION_NAMES.get(name, name).lower()
        for name in imported
        if name and name not in STANDARD and name not in local
    }
    missing = sorted(name for name in third_party if name not in declared)
    assert not missing, f"requirements.txt is missing: {missing}"


def test_runtime_dependencies_are_separated_from_test_only_ones():
    runtime, test_only = declared_requirements()
    runtime_imports = {
        DISTRIBUTION_NAMES.get(name, name).lower()
        for name in imports_of(python_files(ROOT / "app"))
        if name and name not in STANDARD
    }
    runtime_imports -= local_names()
    runtime_imports -= {"app"}
    assert runtime_imports <= runtime, f"runtime import not in the runtime list: {runtime_imports - runtime}"


def test_readme_documents_the_reviewer_commands():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for fragment in (
        "pip install -r requirements.txt",
        "python3 -m pytest",
        "search-health-weights",
        "Acceptance criteria",
        "Integration points",
        "scripts/verify.sh",
        "docs/acceptance-checklist.md",
        "HCW_OUTPUT_DIR",
    ):
        assert fragment in readme, f"README is missing {fragment!r}"


def test_the_repository_ships_the_files_a_reviewer_expects():
    for relative in (
        ".gitignore",
        ".github/workflows/ci.yml",
        "requirements-dev.txt",
        "docs/acceptance-checklist.md",
        "docs/sample-run.json",
        "docs/test-results.txt",
        "scripts/verify.sh",
        "scripts/generate_dataset.py",
    ):
        assert (ROOT / relative).exists(), f"missing {relative}"


def test_the_ci_workflow_runs_the_three_gates():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for command in ("ruff check", "mypy", "pytest"):
        assert command in workflow, f"CI does not run {command}"


def test_the_scripts_are_executable_and_start_with_a_shebang():
    for name in ("verify.sh", "generate_dataset.py"):
        path = ROOT / "scripts" / name
        mode = path.stat().st_mode & 0o777
        assert mode & 0o111, f"{name} is not executable (mode {oct(mode)})"
        assert path.read_text(encoding="utf-8").startswith("#!"), f"{name} has no shebang"


def test_dev_requirements_separate_ruff_and_mypy():
    text = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    for package in ("ruff", "mypy", "pytest"):
        assert package in text, f"requirements-dev.txt is missing {package}"


def test_run_record_carries_the_promised_keys(record):
    for key in ("run_id", "status", "policy", "health_score_module_version", "grid", "data", "candidates", "method_check"):
        assert key in record, f"run record is missing {key!r}"
    assert record["status"] == "pending_review"


def test_no_module_opens_the_production_weights_for_writing():
    offenders = []
    for path in python_files(ROOT / "app"):
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "production_weights" in line and any(token in line for token in ("write_text", "open(", "'w'", '"w"')):
                # reading the path is fine; writing it is not
                if "read_text" in line or "read_bytes" in line:
                    continue
                offenders.append(f"{path.relative_to(ROOT)}:{line_no}: {line.strip()}")
    assert not offenders, "a module appears to write production weights: " + "; ".join(offenders)


def test_dataset_is_fictional():
    header = (ROOT / "data" / "health_snapshots.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("company_pid,month,")
    sample = (ROOT / "data" / "health_snapshots.csv").read_text(encoding="utf-8").splitlines()[1]
    assert re.match(r"^c\d{5},", sample), "company ids must be synthetic c00000-style ids"
