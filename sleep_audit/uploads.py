"""Parse uploaded epochs and share a validated record with a local subprocess."""

from contextlib import contextmanager
import csv
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from .records import RecordError, _validate_epochs, load_stage_table


MAX_UPLOAD_BYTES = 1024 * 1024
MAX_UPLOAD_EPOCHS = 5_000
SNAPSHOT_ENV = "SLEEP_AUDIT_RECORD_SNAPSHOT"
UPLOAD_ID = re.compile(r"upload-[0-9a-f]{32}")
EPOCH_FIELDS = ("start_s", "duration_s", "code")
FILE_FORMATS = (".csv", ".json")
UPLOAD_TITLE = "Загруженная гипнограмма"


def _invalid_format():
    return RecordError("invalid_epoch", "Укажите только поля start_s, duration_s и code для каждой эпохи.")


def _csv_rows(text: str):
    header = text.partition("\n")[0]
    reader = csv.DictReader(io.StringIO(text, newline=""),
                            delimiter=";" if ";" in header else ",", strict=True)
    if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(EPOCH_FIELDS):
        raise RecordError("invalid_epoch", "Заголовок CSV должен содержать start_s, duration_s и code.")
    for row in reader:
        if row.keys() != set(EPOCH_FIELDS) or any(value is None for value in row.values()):
            raise _invalid_format()
        for field in ("start_s", "duration_s"):
            value = row[field].strip()
            if re.fullmatch(r"[0-9]{1,5}", value) is None:
                raise RecordError("invalid_epoch", "Начало и длительность задаются целыми секундами.")
            row[field] = int(value)
        yield row


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise RecordError("invalid_epoch", "В JSON повторяется имя поля.")
    return result


def _json_epochs(value):
    if not isinstance(value, dict) or set(value) != {"epochs"} or not isinstance(value["epochs"], list):
        raise RecordError("invalid_epoch", 'В JSON нужен объект с массивом "epochs".')
    return value["epochs"]


def _normalize_record(rows, scheme: str, record_id: str) -> dict:
    table = load_stage_table()
    if scheme not in table:
        raise RecordError("unknown_scheme", "Выберите схему разметки.")
    codes = table[scheme]["codes"]
    epochs = []
    for index, row in enumerate(rows, start=1):
        if index > MAX_UPLOAD_EPOCHS:
            raise RecordError("invalid_epoch", f"Допустимо не более {MAX_UPLOAD_EPOCHS} эпох.")
        if not isinstance(row, dict) or row.keys() != set(EPOCH_FIELDS):
            raise _invalid_format()
        code = row["code"]
        if not isinstance(code, str) or not code.isascii() or code.strip().upper() not in codes:
            raise RecordError("invalid_epoch", f"Эпоха {index} содержит код, которого нет в выбранной схеме.")
        epochs.append({**row, "code": code.strip().upper(), "epoch_id": f"epoch-{index:04d}"})
    epochs = _validate_epochs(epochs)
    for left, right in zip(epochs, epochs[1:]):
        if left["start_s"] + left["duration_s"] != right["start_s"]:
            raise RecordError("invalid_epoch", "Между эпохами есть пропуски. Интервалы должны идти подряд.")
    return {
        "record_id": record_id, "scheme": scheme, "unit": "s", "title": UPLOAD_TITLE,
        "provenance": {
            "kind": "local", "source_id": "session-upload", "url": None,
            "reference": "Разметка из файла, загруженного в текущей сессии.",
        },
        "epochs": epochs,
    }


def parse_uploaded_record(content: bytes, extension: str, scheme: str) -> dict:
    if extension not in FILE_FORMATS:
        raise RecordError("invalid_epoch", "Загрузите файл формата CSV или JSON.")
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise RecordError("invalid_epoch", "Размер файла должен быть от 1 байта до 1 МБ.")
    try:
        text = content.decode("utf-8-sig")
        rows = (_csv_rows(text) if extension == ".csv"
                else _json_epochs(json.loads(text, object_pairs_hook=_unique_object)))
        return _normalize_record(rows, scheme, f"upload-{uuid4().hex}")
    except UnicodeError:
        raise RecordError("invalid_epoch", "Сохраните файл в кодировке UTF-8.") from None
    except (csv.Error, ValueError, RecursionError) as exc:
        if isinstance(exc, RecordError):
            raise
        raise RecordError("invalid_epoch", "Не удалось прочитать файл. Сверьте его с примером.") from None


@contextmanager
def record_snapshot_environment(record: dict | None):
    """Pass normalized data for one local call without changing the host environment."""
    if record is None:
        yield {}
        return

    # Transmit normalized fields only. The original name and file are never written here.
    snapshot = {
        "record_id": record["record_id"], "scheme": record["scheme"],
        # Epoch IDs refer to the original row order, including for unsorted files.
        "epochs": [
            {key: epoch[key] for key in EPOCH_FIELDS}
            for epoch in sorted(record["epochs"], key=lambda epoch: epoch["epoch_id"])
        ],
    }
    with TemporaryDirectory(prefix="sleep-audit-record-") as directory:
        path = Path(directory) / "record.json"
        path.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
        yield {SNAPSHOT_ENV: str(path)}


def load_record_snapshot(record_id: str, path: str) -> dict:
    message = "Не удалось открыть запись текущей сессии."
    try:
        with Path(path).open("rb") as stream:
            content = stream.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError("invalid snapshot size")
        snapshot = json.loads(content)
        if (not isinstance(snapshot, dict) or set(snapshot) != {"record_id", "scheme", "epochs"}
                or snapshot["record_id"] != record_id or not isinstance(snapshot["scheme"], str)):
            raise ValueError("invalid snapshot")
        rows = _json_epochs({"epochs": snapshot["epochs"]})
        return _normalize_record(rows, snapshot["scheme"], record_id)
    except (ValueError, OSError, RecursionError):
        raise RecordError("record_unreadable", message) from None
