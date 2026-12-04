"""Read approved records and compute deterministic summaries in seconds."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from .tool_contract import CONTINUITY, LOOKUP, MAX_SECONDS, SUMMARY, SUMMARY_VERSION, TRANSITIONS


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
STAGE_TABLE = DATA_DIR / "tables" / "stage_codes.json"
RECORD_IDS = ("sleep-edf-demo", "sleep-edf-open")
SCHEMES = ("sleep_edf_rk", "aasm_v3")
CODE_PATTERN = re.compile(r"[A-Za-z0-9?]{1,8}")
EVIDENCE_IDS = {"sleep_edf_rk": "physionet-stages", "aasm_v3": "aasm-v3-stages"}
CATEGORIES = ("wake", "sleep", "movement", "unscored")


class RecordError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _read_object(path, code, message):
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RecordError(code, message) from None
    if not isinstance(item, dict):
        raise RecordError(code, message)
    return item


def load_record(record_id: str) -> dict:
    if record_id not in RECORD_IDS:
        from .uploads import SNAPSHOT_ENV, UPLOAD_ID, load_record_snapshot

        snapshot = os.environ.get(SNAPSHOT_ENV)
        if snapshot and isinstance(record_id, str) and UPLOAD_ID.fullmatch(record_id):
            return load_record_snapshot(record_id, snapshot)
        raise RecordError("unknown_record", "Выберите учебную или загруженную запись.")
    message = "Не удалось прочитать утверждённую учебную запись."
    record = _read_object(DATA_DIR / "records" / f"{record_id}.json", "record_unreadable", message)
    if (
        record.get("record_id") != record_id
        or record.get("scheme") not in SCHEMES
        or record.get("unit") != "s"
        or not isinstance(record.get("title"), str)
        or not isinstance(record.get("provenance"), dict)
    ):
        raise RecordError("record_unreadable", message)
    record["epochs"] = _validate_epochs(record.get("epochs"))
    return record


def _validate_epochs(epochs) -> list:
    if not isinstance(epochs, list) or not epochs:
        raise RecordError("empty_record", "В записи нет размеченных интервалов.")
    for epoch in epochs:
        if not isinstance(epoch, dict) or set(epoch) != {"epoch_id", "start_s", "duration_s", "code"}:
            raise RecordError("invalid_epoch", "У эпохи повреждены поля ID, начала, длительности или кода.")
        start = epoch["start_s"]
        duration = epoch["duration_s"]
        if (
            not isinstance(epoch["epoch_id"], str)
            or not epoch["epoch_id"]
            or type(start) is not int
            or type(duration) is not int
            or start < 0
            or duration <= 0
            or start + duration > MAX_SECONDS
            or not isinstance(epoch["code"], str)
            or CODE_PATTERN.fullmatch(epoch["code"]) is None
        ):
            raise RecordError("invalid_epoch", "В записи есть эпоха с недопустимыми полями.")
    if len({epoch["epoch_id"] for epoch in epochs}) != len(epochs):
        raise RecordError("duplicate_epoch", "В записи повторяется идентификатор эпохи.")
    ordered = sorted(epochs, key=lambda epoch: epoch["start_s"])
    for previous, current in zip(ordered, ordered[1:]):
        if current["start_s"] < previous["start_s"] + previous["duration_s"]:
            raise RecordError("overlapping_epochs", "В записи пересекаются интервалы эпох.")
    return ordered


def load_stage_table() -> dict:
    message = "Учебная таблица кодов недоступна или повреждена."
    table = _read_object(STAGE_TABLE, "table_unreadable", message)
    if set(table) != set(SCHEMES):
        raise RecordError("table_unreadable", message)
    for scheme, entry in table.items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("version"), str)
            or not entry["version"]
            or not isinstance(entry.get("provenance"), dict)
            or entry.get("citation") != EVIDENCE_IDS[scheme]
            or not isinstance(entry.get("codes"), dict)
            or not entry["codes"]
        ):
            raise RecordError("table_unreadable", message)
        row_ids = set()
        for code, row in entry["codes"].items():
            if (
                CODE_PATTERN.fullmatch(code) is None
                or not isinstance(row, dict)
                or row.get("category") not in CATEGORIES
                or not isinstance(row.get("name"), str)
                or not row["name"]
                or not isinstance(row.get("row_id"), str)
                or not row["row_id"]
                or row["row_id"] in row_ids
            ):
                raise RecordError("table_unreadable", message)
            row_ids.add(row["row_id"])
    return table


def _envelope(tool, status, value, version, provenance, chunk_ids):
    return {
        "tool": tool,
        "status": status,
        "value": value,
        "version": version,
        "provenance": provenance,
        "chunk_ids": chunk_ids,
    }


def _error(tool, version, exc):
    provenance = {
        "kind": "local",
        "source_id": "pimiim",
        "url": None,
        "reference": "Проверка входа MCP и локальных данных",
    }
    return _envelope(
        tool, "error", {"error_code": exc.code, "message": str(exc)}, version, provenance, [],
    )


def _select_window(record: dict, start_s: int, end_s: int) -> list[dict]:
    """Select all scored intervals in an aligned, half-open window."""
    if type(start_s) is not int or type(end_s) is not int:
        raise RecordError("invalid_window", "Границы окна должны быть целыми секундами.")
    if start_s >= end_s:
        raise RecordError("empty_window", "Начало окна должно предшествовать концу.")
    epochs = _validate_epochs(record["epochs"])
    if start_s < epochs[0]["start_s"] or end_s > epochs[-1]["start_s"] + epochs[-1]["duration_s"]:
        raise RecordError("window_out_of_bounds", "Границы окна выходят за пределы записи.")
    boundaries = {boundary for epoch in epochs for boundary in (
        epoch["start_s"], epoch["start_s"] + epoch["duration_s"],
    )}
    if start_s not in boundaries or end_s not in boundaries:
        raise RecordError("unaligned_window", "Выберите окно по границам эпох.")

    return [epoch for epoch in epochs if start_s <= epoch["start_s"] < end_s]


def summarize_window(record: dict, start_s: int, end_s: int, stage_codes: dict) -> dict:
    included = _select_window(record, start_s, end_s)
    epoch_ids = [epoch["epoch_id"] for epoch in included]
    durations = defaultdict(int)
    row_epoch_ids = defaultdict(list)
    for epoch in included:
        code = epoch["code"]
        durations[code] += epoch["duration_s"]
        row_epoch_ids[code].append(epoch["epoch_id"])

    sleep_s = sum(
        seconds for code, seconds in durations.items()
        if stage_codes.get(code, {}).get("category") == "sleep"
    )
    rem_s = durations.get("R", 0) if stage_codes.get("R", {}).get("category") == "sleep" else 0
    stages = []
    quality = []
    unknown = {"name": "Неизвестный код", "category": "unknown_code"}
    for code, duration_s in durations.items():
        definition = stage_codes.get(code, unknown)
        category = definition["category"]
        row = {
            "code": code,
            "name": definition["name"],
            "category": category,
            "duration_s": duration_s,
            "epoch_ids": row_epoch_ids[code],
        }
        if category in {"wake", "sleep"}:
            row["fraction_of_sleep"] = duration_s / sleep_s if category == "sleep" and sleep_s else None
            stages.append(row)
        else:
            quality.append(row)

    window_s = end_s - start_s
    return {
        "record_id": record["record_id"],
        "scheme": record["scheme"],
        "start_s": start_s,
        "end_s": end_s,
        "window_s": window_s,
        "sleep_s": sleep_s,
        "rem_s": rem_s,
        "rem_fraction": rem_s / sleep_s if sleep_s else None,
        "denominator_s": sleep_s,
        "epoch_ids": epoch_ids,
        "stages": stages,
        "quality": quality,
        "gaps_s": window_s - sum(durations.values()),
    }


def calculate_hypnogram_summary(record_id: str, start_s: int, end_s: int) -> dict:
    try:
        record = load_record(record_id)
        definitions = load_stage_table()[record["scheme"]]
        value = summarize_window(record, start_s, end_s, definitions["codes"])
    except RecordError as exc:
        return _error(SUMMARY, SUMMARY_VERSION, exc)
    chunk_ids = [definitions["citation"]]
    if record_id in RECORD_IDS and record["scheme"] == "sleep_edf_rk":
        chunk_ids.append("physionet-files")
    return _envelope(SUMMARY, "ok", value, SUMMARY_VERSION, record["provenance"], chunk_ids)


def lookup_stage_code(scheme: str, code: str) -> dict:
    try:
        if scheme not in SCHEMES:
            raise RecordError("ambiguous_scheme", "Укажите точную схему sleep_edf_rk или aasm_v3.")
        definitions = load_stage_table()[scheme]
    except RecordError as exc:
        return _error(LOOKUP, "stage-table-unavailable", exc)
    row = definitions["codes"].get(code)
    status = "ok" if row else "not_found"
    citation = definitions["citation"]
    version = definitions["version"]
    value = {
        "scheme": scheme,
        "code": code,
        "name": row["name"] if row else None,
        "status": status,
        "version": version,
        "row_id": row["row_id"] if row else None,
        "citation": citation,
    }
    return _envelope(LOOKUP, status, value, version, definitions["provenance"], [citation])


def _category(epoch: dict, codes: dict) -> str | None:
    return codes.get(epoch["code"], {}).get("category")


def _epoch_end(epoch: dict) -> int:
    return epoch["start_s"] + epoch["duration_s"]


def _window_result(tool, version, record_id, start_s, end_s, compute) -> dict:
    try:
        record = load_record(record_id)
        definition = load_stage_table()[record["scheme"]]
        epochs = _select_window(record, start_s, end_s)
    except RecordError as exc:
        return _error(tool, version, exc)
    value = {"record_id": record_id, "scheme": record["scheme"], "start_s": start_s, "end_s": end_s}
    value.update(compute(epochs, definition["codes"], start_s, end_s))
    return _envelope(tool, "ok", value, version, record["provenance"], [definition["citation"]])


def _continuity(epochs, codes, start_s, end_s) -> dict:
    sleep = [epoch for epoch in epochs if _category(epoch, codes) == "sleep"]
    wake = [epoch for epoch in epochs if _category(epoch, codes) == "wake"]
    sleep_s = sum(epoch["duration_s"] for epoch in sleep)
    window_s = end_s - start_s
    return {
        "sleep_s": sleep_s,
        "sleep_latency_s": sleep[0]["start_s"] - start_s if sleep else None,
        "wake_after_sleep_onset_s": sum(
            epoch["duration_s"] for epoch in wake
            if sleep[0]["start_s"] <= epoch["start_s"] < _epoch_end(sleep[-1])
        ) if sleep else None,
        "sleep_fraction_of_window": sleep_s / window_s,
        "unknown_s": window_s - sleep_s - sum(epoch["duration_s"] for epoch in wake),
    }


def calculate_sleep_continuity(record_id: str, start_s: int, end_s: int) -> dict:
    return _window_result(CONTINUITY, "sleep-continuity-window-v1", record_id, start_s, end_s, _continuity)


def _transitions(epochs, codes, _start_s, _end_s) -> dict:
    counts = Counter()
    observed = excluded = 0
    known = {"wake", "sleep"}
    for left, right in zip(epochs, epochs[1:]):
        if (_epoch_end(left) != right["start_s"] or _category(left, codes) not in known
                or _category(right, codes) not in known):
            excluded += 1
            continue
        observed += 1
        if left["code"] != right["code"]:
            counts[left["code"], right["code"]] += 1
    return {
        "count": sum(counts.values()), "observed_boundaries": observed, "excluded_boundaries": excluded,
        "rows": [{"from_code": before, "to_code": after, "count": count}
                 for (before, after), count in sorted(counts.items())],
    }


def count_stage_transitions(record_id: str, start_s: int, end_s: int) -> dict:
    return _window_result(TRANSITIONS, "stage-transitions-v1", record_id, start_s, end_s, _transitions)
