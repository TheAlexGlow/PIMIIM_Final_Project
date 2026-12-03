"""Curated guideline comparison and metadata-only PubMed discovery."""

import json
import re
from urllib.parse import urlencode
from urllib.request import build_opener, Request

from .clinical import CAPTIONS
from .corpus import read_clinical_snapshot
from .model import NoRedirect
from .privacy import permitted_source_text
from .records import RecordError, _envelope, _error
from .tool_contract import COMPARE, PUBMED


GUIDELINE_FIELDS = ("chunk_id", "source_id", "version", "section", "scope", "strength", "text", "url")
PUBMED_TERMS = {
    "insomnia_overview": "insomnia disorder",
    "insomnia_avoid": "insomnia pharmacotherapy harms",
    "insomnia_cbt": "insomnia cognitive behavioral therapy",
    "insomnia_onset": "insomnia sleep onset",
    "insomnia_maintenance": "insomnia sleep maintenance",
    "insomnia_trazodone": "insomnia trazodone",
    "insomnia_antihistamines": "insomnia antihistamines",
    "insomnia_ramelteon": "insomnia ramelteon",
    "insomnia_melatonin": "insomnia melatonin",
    "insomnia_benzodiazepines": "insomnia benzodiazepines",
    "insomnia_doxepin": "insomnia doxepin",
    "insomnia_orexin": "insomnia orexin receptor antagonists",
    "insomnia_zdrugs": "insomnia Z drugs",
}


def guideline_rows(topic: str) -> list[dict]:
    chunks, _, _ = read_clinical_snapshot()
    return [
        {key: chunk[key] for key in GUIDELINE_FIELDS}
        for chunk in chunks
        if chunk["topic"] == topic and chunk["status"] == "current"
        and all(permitted_source_text(chunk[key]) for key in GUIDELINE_FIELDS if key != "url")
    ]


def compare_insomnia_guidelines(topic: str) -> dict:
    version = "insomnia-guideline-comparison-v1"
    if topic not in CAPTIONS:
        return _error(COMPARE, version, RecordError("unknown_topic", "Тема отсутствует в каталоге."))
    try:
        rows = guideline_rows(topic)
    except (OSError, KeyError, ValueError, TypeError):
        return _error(COMPARE, version, RecordError("corpus_unavailable", "Корпус рекомендаций недоступен."))
    return _envelope(
        COMPARE, "ok" if rows else "not_found", {"topic": topic, "rows": rows}, version,
        {"kind": "local", "source_id": "clinical_catalog", "url": None,
         "reference": "Проверенный локальный корпус клинических рекомендаций"},
        [row["chunk_id"] for row in rows],
    )


PUBMED_ROOT = "https://pubmed.ncbi.nlm.nih.gov"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PMID = re.compile(r"[1-9][0-9]{0,8}")


def pubmed_query(topic: str) -> str:
    return f"{PUBMED_TERMS[topic]} AND (practice guideline[pt] OR systematic review[pt] OR meta-analysis[pt])"


def pubmed_search_url(topic: str) -> str:
    return f"{PUBMED_ROOT}/?{urlencode({'term': pubmed_query(topic)})}"


def _json_eutility(operation: str, parameters: dict) -> dict:
    query = urlencode({"db": "pubmed", "retmode": "json", "tool": "pimiim_sleep_audit", **parameters})
    request = Request(f"{EUTILS}/{operation}.fcgi?{query}", headers={"User-Agent": "PIMIIM-Sleep-Audit/1.0"})
    with build_opener(NoRedirect()).open(request, timeout=4) as response:
        payload = response.read(150_001)
    if len(payload) > 150_000:
        raise ValueError("PubMed response exceeds limit")
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise ValueError("Unexpected PubMed response")
    return result


def search_pubmed_evidence(topic: str, limit: int) -> dict:
    version = "pubmed-metadata-v1"
    if topic not in PUBMED_TERMS or type(limit) is not int or not 1 <= limit <= 5:
        return _error(PUBMED, version, RecordError("invalid_query", "Выберите утверждённую тему и до пяти результатов."))
    provenance = {
        "kind": "external_catalog", "source_id": "pubmed", "url": pubmed_search_url(topic),
        "reference": "Каталог NCBI PubMed · публикации для ручной проверки",
    }
    value = {"topic": topic, "limit": limit, "articles": []}
    try:
        found = _json_eutility("esearch", {"term": pubmed_query(topic), "retmax": limit, "sort": "relevance"})
        requested = found["esearchresult"]["idlist"]
        if not isinstance(requested, list) or not all(isinstance(item, str) and PMID.fullmatch(item) for item in requested):
            raise ValueError("Invalid PubMed identifiers")
        ids = tuple(dict.fromkeys(requested))[:limit]
        if ids:
            summaries = _json_eutility("esummary", {"id": ",".join(ids)})["result"]
            for ident in ids:
                item = summaries.get(ident, {})
                title = item.get("title", "")
                if not isinstance(title, str) or not title.strip() or len(title) > 500 or not permitted_source_text(title):
                    continue
                match = re.match(r"[0-9]{4}", str(item.get("pubdate", "")))
                value["articles"].append({"pmid": ident, "title": title.strip(), "year": match[0] if match else None,
                                          "url": f"{PUBMED_ROOT}/{ident}/"})
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return _envelope(PUBMED, "unavailable", {**value, "articles": []}, version, provenance, [])
    return _envelope(PUBMED, "ok" if value["articles"] else "not_found", value, version, provenance, [])
