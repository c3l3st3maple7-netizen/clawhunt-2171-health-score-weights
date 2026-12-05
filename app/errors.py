"""Error codes and the single exception type used across the tool.

Every failure path that a reviewer can trigger (bad weights file, missing column,
leaking split, unwritable output) raises ``HcwError`` with a stable code, and the CLI
turns that code into a non-zero exit status. The tool never continues with a guessed
value: a broken input file stops the run.
"""

from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
    CONFIG_NOT_FOUND = "HCW_CONFIG_NOT_FOUND"
    CONFIG_INVALID = "HCW_CONFIG_INVALID"
    DATASET_NOT_FOUND = "HCW_DATASET_NOT_FOUND"
    DATASET_INVALID = "HCW_DATASET_INVALID"
    SPLIT_LEAKAGE = "HCW_SPLIT_LEAKAGE"
    EMPTY_VALIDATION = "HCW_EMPTY_VALIDATION"
    NO_CANDIDATE = "HCW_NO_CANDIDATE"
    OUTPUT_UNWRITABLE = "HCW_OUTPUT_UNWRITABLE"


class HcwError(Exception):
    """An error with a stable code and a human-readable message."""

    def __init__(self, code: ErrorCode, message: str, *, detail: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail or {}

    def as_dict(self) -> dict:
        return {"error": {"code": self.code.value, "message": self.message, "detail": self.detail}}

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code.value}: {self.message}"
