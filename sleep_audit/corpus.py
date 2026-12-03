"""Read the approved snapshot and stage public sources for curatorial review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
CLINICAL_CORPUS_DIR = CORPUS_DIR / "insomnia"
PHYSIONET_URL = "https://physionet.org/content/sleep-edfx/1.0.0/"
AASM_SUMMARY_URL = (
    "https://aasm.org/wp-content/uploads/2023/05/Summary-of-Updates-Scoring-Manual-v3.pdf"
)
AASM_HELP_URL = "https://isr.aasm.org/helpv4/generalinstructions.html"


def _canonical_bytes(path: Path) -> bytes:
    """Keep provenance hashes stable on Windows checkouts with CRLF conversion."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def read_snapshot(root: Path = CORPUS_DIR) -> tuple[list[dict], dict[str, str], str]:
    return _read_snapshot(root, allowed_sources={"physionet", "aasm"})


def read_clinical_snapshot(root: Path = CLINICAL_CORPUS_DIR) -> tuple[list[dict], dict[str, str], str]:
    chunks, active_rules, fingerprint = _read_snapshot(root)
    if not chunks or any(not chunk["topic"].startswith("insomnia_") or not chunk.get("scope")
           or not chunk.get("strength") for chunk in chunks):
        raise ValueError("Клинический фрагмент должен содержать тему, применимость и силу рекомендации.")
    return chunks, active_rules, fingerprint


def _read_snapshot(root: Path, *, allowed_sources: set[str] | None = None) -> tuple[list[dict], dict[str, str], str]:
    manifest_bytes = _canonical_bytes(root / "manifest.json")
    manifest = json.loads(manifest_bytes)
    documents = manifest["documents"]
    if manifest["schema_version"] != 1 or not documents:
        raise ValueError("Ожидается непустой корпус схемы 1.")
    if allowed_sources is not None and (
        not 2 <= len(documents) <= 3 or {document["source_id"] for document in documents} != allowed_sources
    ):
        raise ValueError("Ожидаются ровно два канала корпуса: PhysioNet и AASM.")

    active_rules = manifest["active_rules"]
    chunks = []
    by_id = {}
    seen_sections = set()
    for document in documents:
        filename = document["file"]
        path = (root / filename).resolve()
        if path.parent != root.resolve() or path.suffix != ".json":
            raise ValueError("Недопустимый путь к документу корпуса.")
        raw = _canonical_bytes(path)
        if hashlib.sha256(raw).hexdigest() != document["sha256"]:
            raise ValueError(f"Контрольная сумма документа {filename} не совпадает с манифестом.")
        provenance = {
            field: document[field]
            for field in ("source_id", "url", "version", "retrieved_on", "license", "status")
        }
        if provenance["status"] not in {"current", "dataset", "archive"}:
            raise ValueError("Недопустимый статус документа корпуса.")
        for section in json.loads(raw):
            chunk = {**provenance, **{"rule_id": None}, **section}
            key = (chunk["source_id"], chunk["version"], chunk["section"], chunk["text"])
            if chunk["chunk_id"] in by_id:
                raise ValueError("Повтор ID фрагмента в корпусе.")
            if key in seen_sections or not chunk["text"].strip():
                raise ValueError("Фрагмент корпуса пуст или дублирует раздел.")
            if chunk["status"] == "archive" and not chunk["rule_id"]:
                raise ValueError("Архивный фрагмент должен ссылаться на семейство редакций.")
            chunks.append(chunk)
            by_id[chunk["chunk_id"]] = chunk
            seen_sections.add(key)

    for chunk in chunks:
        rule = chunk["rule_id"]
        if rule is not None:
            current = by_id.get(active_rules.get(rule))
            if current is None or current["status"] != "current" or current["rule_id"] != rule:
                raise ValueError("У семейства редакций отсутствует утверждённый актуальный фрагмент.")
    fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
    return chunks, active_rules, fingerprint


def _stage(origin: str, destination: Path, limit_bytes: int) -> str:
    request = Request(origin, headers={"User-Agent": "PIMIIM-Sleep-Audit/1.0"})
    with urlopen(request, timeout=30) as response:
        payload = response.read(limit_bytes + 1)
    if not payload or len(payload) > limit_bytes:
        raise ValueError("Неожиданный размер исходного документа.")
    with destination.open("xb") as target:
        target.write(payload)
    return hashlib.sha256(payload).hexdigest()


def stage_physionet(directory: Path) -> dict[str, str]:
    """Stage only the reviewed Sleep-EDF descriptive page."""
    name = "sleep-edfx-v1-source.html"
    return {name: _stage(PHYSIONET_URL, directory / name, 2_000_000)}


def stage_aasm(directory: Path) -> dict[str, str]:
    """Stage only the v3 public update summary and stage-label documentation."""
    materials = {
        "aasm-v3-updates-source.pdf": AASM_SUMMARY_URL,
        "aasm-stage-labels-source.html": AASM_HELP_URL,
    }
    return {
        name: _stage(url, directory / name, 4_000_000)
        for name, url in materials.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("physionet", "aasm"))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--clinical", action="store_true", help="Проверить корпус рекомендаций.")
    args = parser.parse_args()
    if args.stage:
        if not args.directory:
            parser.error("--stage требует --directory для отдельной папки материалов.")
        directory = args.directory.resolve()
        if directory == CORPUS_DIR or CORPUS_DIR in directory.parents:
            parser.error("Храните исходные файлы отдельно от утверждённого корпуса.")
        directory.mkdir(parents=True, exist_ok=True)
        adapter = {"physionet": stage_physionet, "aasm": stage_aasm}[args.stage]
        print(json.dumps(adapter(directory), indent=2))
    else:
        read = read_clinical_snapshot if args.clinical else read_snapshot
        chunks, _, fingerprint = read()
        print(f"Проверен локальный корпус: {len(chunks)} фрагментов, SHA-256 {fingerprint}")


if __name__ == "__main__":
    main()
