"""Contract and security gate for the delivery.

The ticket's data and secrecy rules are checked here, not only described in the README:

* only fictional data — no e-mail address, phone number, resident or business number, and
  every company id is a synthetic ``c00000``-style handle;
* no customer or client name anywhere in the delivered tree;
* no third-party SDK that would send data overseas, and no network client at all in ``app``;
* configuration comes from files and one documented environment variable, never a secret
  literal in the source;
* no placeholder left in the deliverable.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STANDARD = set(sys.stdlib_module_names)

NETWORK_OR_FOREIGN_SDK = {
    "requests",
    "httpx",
    "aiohttp",
    "urllib3",
    "http",
    "urllib",
    "socket",
    "smtplib",
    "ftplib",
    "boto3",
    "botocore",
    "oss2",
    "cos",
    "openai",
    "anthropic",
    "sentry_sdk",
    "posthog",
    "segment",
    "mixpanel",
    "amplitude",
    "google",
    "azure",
    "aliyun",
    "tweepy",
}

TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".json", ".ini", ".sh", ".csv"}


def app_files() -> list[Path]:
    return sorted((ROOT / "app").rglob("*.py"))


def delivered_text_files() -> list[Path]:
    files: list[Path] = [ROOT / "README.md", ROOT / "requirements.txt", ROOT / "requirements-dev.txt"]
    for folder in ("app", "config", "data", "docs", "scripts", "tests", ".github"):
        base = ROOT / folder
        if not base.exists():
            continue
        files.extend(path for path in base.rglob("*") if path.is_file())
    return sorted({path for path in files if path.exists() and path.suffix in TEXT_SUFFIXES})


def imported_roots(files: list[Path]) -> set[tuple[Path, str]]:
    found: set[tuple[Path, str]] = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add((path, alias.name.split(".")[0]))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add((path, node.module.split(".")[0]))
    return found


def test_the_tool_makes_no_network_call_and_imports_no_foreign_sdk():
    offenders = sorted(
        f"{path.relative_to(ROOT)}: {name}"
        for path, name in imported_roots(app_files())
        if name in NETWORK_OR_FOREIGN_SDK
    )
    assert not offenders, "app must not reach the network or a data-exporting SDK: " + ", ".join(offenders)


def test_the_data_file_is_entirely_fictional():
    lines = (ROOT / "data" / "health_snapshots.csv").read_text(encoding="utf-8").splitlines()
    assert re.match(r"^company_pid,month,event,interaction,resource,opportunity,space,label$", lines[0])
    company_ids = {line.split(",", 1)[0] for line in lines[1:] if line}
    assert company_ids, "the snapshot must not be empty"
    assert all(re.fullmatch(r"c\d{5}", company_id) for company_id in company_ids)
    assert lines[1:]


def test_no_personal_or_corporate_identifier_leaks_into_the_delivery():
    patterns = {
        "email": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
        "korean-resident-number": re.compile(r"\b\d{6}-\d{7}\b"),
        "korean-business-number": re.compile(r"\b\d{3}-\d{2}-\d{5}\b"),
        "mobile-number": re.compile(r"\b01[016789]-?\d{3,4}-?\d{4}\b"),
        "landline-number": re.compile(r"\b0[2-6]\d?-?\d{3,4}-?\d{4}\b"),
        "card-or-account": re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3,4}\b"),
    }
    hits: list[str] = []
    for path in delivered_text_files():
        text = path.read_text(encoding="utf-8")
        for name, pattern in patterns.items():
            for match in pattern.findall(text):
                hits.append(f"{path.relative_to(ROOT)}: {name}: {match}")
    assert not hits, "personal or corporate identifiers in the delivery: " + "; ".join(hits[:5])


def test_no_customer_or_client_name_appears():
    # The ticket forbids naming the client; these are the ways a name would sneak in.
    forbidden = ("会员空间平台有限公司", "客户名称", "client name:", "ACME Corp", "홍길동", "김철수")
    hits = [
        f"{path.relative_to(ROOT)}: {token}"
        for path in delivered_text_files()
        if path.name != "test_contract_security.py"
        for token in forbidden
        if token in path.read_text(encoding="utf-8")
    ]
    assert not hits, "client/person name found: " + "; ".join(hits)


def test_no_secret_literal_is_committed():
    patterns = [
        re.compile(r"\bsk-[A-Za-z0-9]{12,}"),
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
        re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)\b\s*[:=]\s*['\"][^'\"]{4,}['\"]"),
    ]
    hits: list[str] = []
    for path in delivered_text_files():
        if path.name == "test_contract_security.py":
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            for match in pattern.findall(text):
                hits.append(f"{path.relative_to(ROOT)}: {match[:20]}")
    assert not hits, "a secret-looking literal is committed: " + "; ".join(hits[:5])


def test_configuration_is_read_from_one_documented_environment_variable():
    names: set[str] = set()
    for path in app_files():
        text = path.read_text(encoding="utf-8")
        names.update(re.findall(r"os\.environ(?:\.get)?\(\s*['\"]([A-Z0-9_]+)['\"]", text))
        names.update(re.findall(r"os\.environ\[\s*['\"]([A-Z0-9_]+)['\"]", text))
    assert names == {"HCW_OUTPUT_DIR"}
    assert "HCW_OUTPUT_DIR" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_no_placeholder_is_left_in_the_delivery():
    markers = ("TODO", "FIXME", "XXX", "CHANGEME", "lorem ipsum", "<placeholder>", "TBD")
    hits = [
        f"{path.relative_to(ROOT)}: {marker}"
        for path in delivered_text_files()
        if path.name != "test_contract_security.py"
        for marker in markers
        if marker.lower() in path.read_text(encoding="utf-8").lower()
    ]
    assert not hits, "placeholder text left in the delivery: " + "; ".join(hits)


def test_the_weights_and_snapshot_readers_never_write():
    """The two inputs are opened read-only; the only writer is the run-record function."""
    writers = ("write_text", "write_bytes", "open(\"w", "open('w", "csv.writer", "unlink", "rmtree")
    hits: list[str] = []
    for path in app_files():
        text = path.read_text(encoding="utf-8")
        for token in writers:
            if token in text and path.name != "calibrate.py":
                hits.append(f"{path.relative_to(ROOT)}: {token}")
    assert not hits, "an unexpected writer in app: " + "; ".join(hits)
