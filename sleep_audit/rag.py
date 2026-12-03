"""Persistent cosine retrieval using multilingual E5 and SQLite with sqlite-vec."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unicodedata
from urllib.request import Request, urlopen

from .corpus import ROOT, read_clinical_snapshot, read_snapshot

MODEL_ID = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_ASSETS = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_int8.onnx": "4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c",
}
DIMENSIONS = 384
METRIC = "cosine"
BUILD_LOCK = threading.Lock()
CACHE_DIR = ROOT / ".cache" / "sleep-audit"
INDEX_FILE = "index.sqlite3"


class IndexError(RuntimeError):
    """The corpus, embedding model or vector index is unavailable."""


def _download_asset(model_dir: Path, asset: str) -> Path:
    target = model_dir / asset
    expected = MODEL_ASSETS[asset]
    if target.is_file():
        with target.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == expected:
                return target

    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{asset}"
    digest = hashlib.sha256()
    staging = tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False)
    temporary = Path(staging.name)
    try:
        request = Request(url, headers={"User-Agent": "PIMIIM-Sleep-Audit/1.0"})
        with staging, urlopen(request, timeout=30) as response:
            total = 0
            while block := response.read(1_048_576):
                total += len(block)
                if total > 160_000_000:
                    raise IndexError("Превышен размер файла модели E5.")
                staging.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise IndexError("Контрольная сумма скачанного файла модели E5 не совпала.")
        os.replace(temporary, target)
    except OSError as exc:
        raise IndexError(
            "Не удалось получить модель E5. Для первого запуска нужен доступ к Hugging Face."
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
    return target


class _E5:
    def __init__(self, cache_dir: Path):
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise IndexError("Установите зависимости E5 из requirements.txt.") from exc

        model_dir = cache_dir / MODEL_REVISION
        model_path = _download_asset(model_dir, "onnx/model_int8.onnx")
        tokenizer_path = _download_asset(model_dir, "tokenizer.json")
        self.numpy = np
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {spec.name for spec in self.session.get_inputs()}

    def encode(self, texts: list[str], prefix: str) -> list[bytes]:
        np = self.numpy
        batch = self.tokenizer.encode_batch([f"{prefix}: {text}" for text in texts])
        mask = np.array([tokens.attention_mask for tokens in batch], dtype=np.int64)
        available = {
            "input_ids": np.array([tokens.ids for tokens in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(mask),
        }
        feeds = {name: available[name] for name in self.inputs}
        (hidden,) = self.session.run(["last_hidden_state"], feeds)
        if hidden.shape != (*mask.shape, DIMENSIONS):
            raise IndexError("Неожиданная форма выхода модели E5.")

        # The checkpoint's sentence-transformers recipe specifies masked mean pooling.
        expanded_mask = mask[:, :, None].astype(np.float32)
        pooled = (hidden * expanded_mask).sum(axis=1) / expanded_mask.sum(axis=1)
        lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
        if (lengths == 0).any() or not np.isfinite(lengths).all():
            raise IndexError("Индекс получил некорректный вектор E5.")
        return [row.astype("<f4").tobytes() for row in pooled / lengths]


@contextmanager
def _vector_db(path: Path, *, read_only: bool):
    try:
        import sqlite_vec
    except ImportError as exc:
        raise IndexError("Установите sqlite-vec из requirements.txt.") from exc
    uri = path.resolve().as_uri() + ("?mode=ro" if read_only else "?mode=rwc")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        try:
            db.enable_load_extension(True)
            sqlite_vec.load(db)
        except (AttributeError, sqlite3.Error) as exc:
            raise IndexError("SQLite не смог загрузить расширение sqlite-vec.") from exc
        finally:
            if hasattr(db, "enable_load_extension"):
                db.enable_load_extension(False)
        yield db


@dataclass(frozen=True)
class VectorIndex:
    path: Path
    chunks: tuple[dict, ...]
    active_rules: dict[str, str]
    metadata: dict[str, str]
    embedder: _E5

    def ranked(self, query: str) -> list[tuple[int, float]]:
        (vector,) = self.embedder.encode([query], "query")
        try:
            with _vector_db(self.path, read_only=True) as db:
                rows = db.execute(
                    "SELECT rowid, distance FROM vectors "
                    "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (vector, len(self.chunks)),
                ).fetchall()
        except sqlite3.Error as exc:
            raise IndexError("Не удалось прочитать векторный индекс. Выполните --rebuild.") from exc

        scores = [
            (rowid - 1, max(-1.0, min(1.0, 1.0 - distance)))
            for rowid, distance in rows
        ]
        return sorted(scores, key=lambda match: (-match[1], self.chunks[match[0]]["chunk_id"]))


def _assert_compatible(path: Path, expected: dict[str, str], size: int) -> None:
    try:
        with _vector_db(path, read_only=True) as db:
            actual = dict(db.execute("SELECT key, value FROM metadata"))
            (row_count,) = db.execute("SELECT count(*) FROM vectors").fetchone()
    except sqlite3.Error as exc:
        raise IndexError("Индекс SQLite повреждён. Выполните --rebuild.") from exc
    if actual != expected or row_count != size:
        raise IndexError("Индекс не соответствует версии модели или корпуса. Выполните --rebuild.")


def _write_index(index: VectorIndex) -> None:
    passages = [chunk["text"] for chunk in index.chunks]
    vectors = index.embedder.encode(passages, "passage")
    with tempfile.NamedTemporaryFile(dir=index.path.parent, suffix=".sqlite3", delete=False) as file:
        staging = Path(file.name)
    try:
        with _vector_db(staging, read_only=False) as db, db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES (?, ?)", index.metadata.items())
            db.execute(
                f"CREATE VIRTUAL TABLE vectors USING vec0("
                f"embedding float[{DIMENSIONS}] distance_metric={METRIC})"
            )
            db.executemany(
                "INSERT INTO vectors (rowid, embedding) VALUES (?, ?)",
                enumerate(vectors, start=1),
            )
        _assert_compatible(staging, index.metadata, len(index.chunks))
        os.replace(staging, index.path)
    except (OSError, sqlite3.Error) as exc:
        raise IndexError("Не удалось сохранить векторный индекс в кэш проекта.") from exc
    finally:
        staging.unlink(missing_ok=True)


def build_index(*, force: bool = False, cache_dir: Path = CACHE_DIR, clinical: bool = False) -> VectorIndex:
    """Open the approved corpus index, building it atomically on first use."""
    try:
        read = read_clinical_snapshot if clinical else read_snapshot
        chunks, active_rules, fingerprint = read()
        cache_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IndexError("Проверьте утверждённые файлы и контрольные суммы корпуса.") from exc
    metadata = {
        "corpus_sha256": fingerprint,
        "embedding_model": MODEL_ID,
        "embedding_revision": MODEL_REVISION,
        "model_asset_sha256": MODEL_ASSETS["onnx/model_int8.onnx"],
        "tokenizer_asset_sha256": MODEL_ASSETS["tokenizer.json"],
        "index_schema": "1",
        "dimensions": str(DIMENSIONS),
        "metric": METRIC,
        "embedding_recipe": "int8-mean-l2-query-passage",
    }
    path = cache_dir / (f"insomnia-{fingerprint[:16]}.sqlite3" if clinical else INDEX_FILE)
    with BUILD_LOCK:
        if path.exists() and not force:
            _assert_compatible(path, metadata, len(chunks))
        try:
            embedder = _E5(cache_dir)
        except IndexError:
            raise
        except Exception as exc:
            raise IndexError("Не удалось запустить CPU-модель E5. Проверьте зависимости.") from exc
        index = VectorIndex(path, tuple(chunks), active_rules, metadata, embedder)
        if force or not path.exists():
            _write_index(index)
    return index


def search(index: VectorIndex, query: str, top_k: int = 4,
           min_similarity: float = .65, *, topic: str | None = None,
           source_id: str | None = None) -> list[dict]:
    """Return vector candidates, including diagnostic siblings in versioned rule families."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Поисковый запрос пуст.")
    if type(top_k) is not int or not 1 <= top_k <= len(index.chunks):
        raise ValueError(f"Допустимый top_k: 1–{len(index.chunks)}.")
    if not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1:
        raise ValueError("Порог косинусного сходства должен быть в диапазоне от −1 до 1.")

    ranked = [
        (row, score) for row, score in index.ranked(query.strip())
        if (topic is None or index.chunks[row]["topic"] == topic)
        and (source_id is None or index.chunks[row]["source_id"] == source_id)
    ]
    top_ids = {row for row, _ in ranked[:top_k]}
    selected_rules = {index.chunks[row]["rule_id"] for row in top_ids} - {None}
    hits = []
    for row, score in ranked:
        chunk = index.chunks[row]
        rule = chunk["rule_id"]
        if row not in top_ids and rule not in selected_rules:
            continue
        if chunk["status"] == "archive" or (rule and index.active_rules[rule] != chunk["chunk_id"]):
            reason = "Архивная редакция. Разрешена только указанная в манифесте версия."
            eligible = False
        elif score < min_similarity:
            reason = "Косинусное сходство ниже порога."
            eligible = False
        else:
            reason = (
                "Текущая редакция семейства и сходство выше порога."
                if row not in top_ids else "Сходство достигает порога. Редакция разрешена."
            )
            eligible = True
        hits.append({**chunk, "score": score, "reason": reason, "eligible": eligible})
    return hits


def _normalize_quote(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def check_citations(citations: list[dict], hits: list[dict]) -> list[dict]:
    """Confirm IDs and exact excerpts against only eligible candidates of this run."""
    allowed = {
        hit["chunk_id"]: _normalize_quote(hit["text"])
        for hit in hits if hit["eligible"] and hit["status"] != "archive"
    }
    if not isinstance(citations, list) or len(citations) > len(allowed):
        raise ValueError("Недопустимый список цитат.")
    validated = []
    seen = set()
    for item in citations:
        if not isinstance(item, dict) or set(item) != {"chunk_id", "quote"}:
            raise ValueError("Недопустимая структура цитаты.")
        chunk_id, quote = item["chunk_id"], item["quote"]
        if not isinstance(chunk_id, str) or not isinstance(quote, str):
            raise ValueError("ID фрагмента и цитата должны быть строками.")
        normalized = _normalize_quote(quote)
        if chunk_id in seen or chunk_id not in allowed or not normalized:
            raise ValueError("Повторная, пустая или недопустимая цитата.")
        if normalized not in allowed[chunk_id]:
            raise ValueError("Выдержка отсутствует в допущенном фрагменте.")
        seen.add(chunk_id)
        validated.append({"chunk_id": chunk_id, "quote": normalized})
    return validated


# Historical entry point for callers of the retrieval module.
validate_citations = check_citations

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--clinical", action="store_true", help="Использовать корпус рекомендаций.")
    args = parser.parse_args()
    try:
        index = build_index(force=args.rebuild, clinical=args.clinical)
    except IndexError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Готов индекс SQLite + sqlite-vec, {len(index.chunks)} фрагментов, метрика {METRIC}.")


if __name__ == "__main__":
    main()
