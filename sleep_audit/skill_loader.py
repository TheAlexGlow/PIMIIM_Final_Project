"""Discover two local skills and run only their approved scripts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import yaml

from .records import CODE_PATTERN
from .tool_contract import MAX_SECONDS
from .uploads import record_snapshot_environment


PROJECT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = PROJECT / "skills"
SCRIPTS = {
    "prepare-hypnogram": "prepare.py",
    "resolve-stage-code": "resolve.py",
}
EXPECTED_ERRORS = {
    "empty_window",
    "window_outside_record",
    "misaligned_window",
    "unknown_scheme",
    "unknown_record",
    "record_unreadable",
    "empty_record",
    "invalid_epoch",
    "duplicate_epoch",
    "overlapping_epochs",
    "gap",
    "ambiguous_scheme",
    "scheme_required",
}
MAX_RESPONSE_BYTES = 4096


class SkillError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class SkillInfo(TypedDict):
    name: str
    description: str


def _approved_file(name: str, *parts: str) -> Path:
    if type(name) is not str or name not in SCRIPTS:
        raise SkillError("unknown_skill")
    expected = SKILLS_ROOT.joinpath(name, *parts)
    try:
        actual = expected.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SkillError("missing_skill_file") from exc
    if actual != expected or not actual.is_file():
        raise SkillError("unsafe_skill_path")
    return actual


def _metadata(name: str) -> SkillInfo:
    try:
        with _approved_file(name, "SKILL.md").open(encoding="utf-8") as file:
            if file.readline(512).strip() != "---":
                raise SkillError("invalid_skill_metadata")
            frontmatter = []
            for _ in range(32):
                line = file.readline(2048)
                if line.strip() == "---":
                    break
                frontmatter.append(line)
            else:
                raise SkillError("invalid_skill_metadata")
        fields = yaml.safe_load("".join(frontmatter))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SkillError("invalid_skill_metadata") from exc
    if not isinstance(fields, dict) or fields.get("name") != name:
        raise SkillError("invalid_skill_metadata")
    description = fields.get("description")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise SkillError("invalid_skill_metadata")
    return {"name": name, "description": description}


def scan() -> tuple[SkillInfo, ...]:
    """Read only frontmatter from the approved entries under skills/."""
    return tuple(_metadata(name) for name in sorted(SCRIPTS))


def catalog() -> list[SkillInfo]:
    """Level 1 disclosure for the agent catalog."""
    return list(scan())


def read_skill(name: str) -> str:
    """Level 2 disclosure for one approved skill."""
    _metadata(name)
    try:
        return _approved_file(name, "SKILL.md").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SkillError("invalid_skill_instructions") from exc


def _validate_input(name: str, payload: object) -> dict:
    if type(payload) is not dict:
        raise SkillError("invalid_skill_input")
    if name == "prepare-hypnogram":
        fields = {"record_id", "start_s", "end_s"}
        if payload.keys() != fields:
            raise SkillError("invalid_skill_input")
        record_id = payload["record_id"]
        if type(record_id) is not str or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", record_id) is None:
            raise SkillError("invalid_skill_input")
        if any(type(payload[key]) is not int or not 0 <= payload[key] <= MAX_SECONDS
               for key in ("start_s", "end_s")):
            raise SkillError("invalid_skill_input")
        return payload

    if payload.keys() != {"code", "schemes"}:
        raise SkillError("invalid_skill_input")
    code = payload["code"]
    schemes = payload["schemes"]
    if (type(code) is not str or len(code) > 16
            or CODE_PATTERN.fullmatch(code.strip()) is None):
        raise SkillError("invalid_skill_input")
    if (type(schemes) is not list or len(schemes) > 8
            or any(type(item) is not str or re.fullmatch(r"[a-z][a-z0-9_]{0,31}", item) is None
                   for item in schemes)):
        raise SkillError("invalid_skill_input")
    return payload


def run_script(name: str, payload: object, *, uploaded_record: dict | None = None) -> dict:
    """Level 3 execution through an isolated Python subprocess."""
    if type(name) is not str or name not in SCRIPTS:
        raise SkillError("unknown_skill")
    arguments = _validate_input(name, payload)
    script = _approved_file(name, "scripts", SCRIPTS[name])
    # Platform runtime paths are sufficient. In particular, do not pass model secrets.
    environment = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TMP", "TEMP")
                   if key in os.environ}
    try:
        with record_snapshot_environment(uploaded_record) as snapshot:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(script)],
                input=json.dumps(arguments, ensure_ascii=True).encode("ascii"),
                capture_output=True,
                cwd=PROJECT,
                env=environment | snapshot,
                check=False,
                timeout=5,
            )
    except subprocess.TimeoutExpired as exc:
        raise SkillError("skill_timeout") from exc
    except OSError as exc:
        raise SkillError("skill_unavailable") from exc

    if result.returncode or len(result.stdout) > MAX_RESPONSE_BYTES:
        raise SkillError("skill_failed")
    try:
        response = json.loads(result.stdout)
    except (ValueError, UnicodeError) as exc:
        raise SkillError("skill_failed") from exc
    if not isinstance(response, dict):
        raise SkillError("skill_failed")
    if set(response) == {"error"}:
        code = response["error"]
        if isinstance(code, str) and code in EXPECTED_ERRORS:
            raise SkillError(code)
        raise SkillError("skill_failed")

    if name == "prepare-hypnogram":
        validated = _validate_input(name, response)
        if validated != arguments:
            raise SkillError("skill_failed")
    else:
        expected = set(arguments["schemes"])
        if (len(expected) != 1
                or response != {"scheme": next(iter(expected)), "code": arguments["code"].strip().upper()}):
            raise SkillError("skill_failed")
    return response
