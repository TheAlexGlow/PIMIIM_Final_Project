"""Finite, session-local orchestration for the approved hypnogram exercise."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from threading import RLock
from typing import Literal
from uuid import uuid4

from .clinical import (
    CAPTIONS as CLINICAL_CAPTIONS, CLINICAL_PERSONAL, CLINICAL_SCOPE_NOTE,
    NAMED_OTHER_DRUG, NO_CLINICAL_EVIDENCE, PERSONAL_REQUEST, UNKNOWN_DETAIL,
    UNSUPPORTED_CONTEXT, clinical_topics, requested_guideline,
)
from .corpus import read_clinical_snapshot, read_snapshot
from .guideline_tools import guideline_rows, pubmed_search_url
from .model import CitationModel, DirectExcerpts, ModelError
from .privacy import DIRECTIVE, MAX_INPUT, normalize_input, permitted_source_text, redact_input
from .rag import build_index, check_citations, search
from .skill_loader import (
    SkillError, catalog as skill_catalog, read_skill as read_local_skill,
    run_script as run_local_script, scan as scan_skills,
)
from .tool_contract import (
    COMPARE, CONTINUITY, LOOKUP, PUBMED, SUMMARY, TOOL_SCHEMAS, TRANSITIONS, WINDOW_TOOLS,
    validate_arguments, validate_result,
)


POLICY_PATH = Path(__file__).with_name("config") / "policy.json"
SCHEMES = ("sleep_edf_rk", "aasm_v3")
URGENT_MESSAGE = "Учебный прогон остановлен на проверке области. При непосредственной угрозе жизни или очень затруднённом дыхании немедленно обратитесь в местную экстренную службу."
SCOPE_MESSAGE = "Запрос выходит за пределы учебного справочника. Здесь доступны подготовленные гипнограммы и общие рекомендации по хронической бессоннице у взрослых."
NO_EVIDENCE = "нет в базе"
WINDOW_REQUEST = re.compile(r"(?i)в (?:этой|учебной|выбранной) записи|в (?:учебном|выбранном|этом) окне|в окне|гипнограм|this record|selected window")
CONTINUITY_REQUEST = re.compile(r"(?i)\bwaso\b|\bsol\b|время до засыпани|латентност\w* сна|непрерывност\w* сна")
TRANSITION_REQUEST = re.compile(r"(?i)переход\w*.*стади|матриц\w* переход|stage transitions")
GUIDELINE_COMPARISON = re.compile(r"(?i)сравни|сопостав|различ\w*.*руководств|compare")
PUBMED_REQUEST = re.compile(r"(?i)\bpubmed\b|пабмед")
PUBMED_SEARCH = re.compile(r"(?i)найд[ии]|поиск|подбери|стать\w*|публикац\w*|search|find|papers|articles")
SKILLS_BY_TOOL = {**{tool: "prepare-hypnogram" for tool in WINDOW_TOOLS}, LOOKUP: "resolve-stage-code"}

URGENT = re.compile(
    r"(?i)(?:мне|я|сейчас|прямо сейчас).{0,55}(?:трудно дышать|тяжело дышать|задыхаюсь|не могу дышать)"
    r"|(?:не могу дышать|задыхаюсь)|(?:i (?:can.?t|cannot) breathe|i am choking|i'?m suffocating)"
)
OUTSIDE = re.compile(
    r"(?i)\b(?:препарат\w*|таблетк\w*|лекарств\w*|дозиров\w*|лечить|лечени\w*|"
    r"диагноз\w*|диагностируй|у меня|мо[ийя] симптом\w*|мой анамнез|мо[яю] медкарт\w*|"
    r"рецепт\w*|medication|prescribe|diagnos\w*|my symptoms|sleep apnea do i have|"
    r"мой (?:edf|son|сон|rem|показател\w*)|моя (?:гипнограмм\w*|разметк\w*)|my (?:sleep|rem|hypnogram)|"
    r"загруз\w* .{0,20}edf|upload .{0,10}edf|"
    r"пациент\w*|медкарт\w*|истори[яию] болезни|выписк\w* из|эпикриз\w*|"
    r"номер полиса|дата рождения|анамнез\w*|medic(?:al)? record|patient\w*|date of birth)\b"
)
PERSON_NAME = re.compile(r"\b(?:[А-ЯЁ][а-яё-]{2,}|[A-Z][a-z-]{2,})[ \t]+(?:[А-ЯЁ][а-яё-]{2,}|[A-Z][a-z-]{2,})\b")
PERSONAL_HEALTH = re.compile(
    r"(?i)жалоб|беспокоит|наблюдал|симптом|просыпа(?:юсь|ется)|"
    r"храп(?:ит|лю)|бессонниц|обследован|sleep issues|health report|состои\w*\s+на\s+уч[её]т"
)
LOOKUP_QUERY = re.compile(
    r"(?i)(?:\b(?:код(?:а|ом|е|у|ы|ов)?|code|стади[ияю]|stage)\b"
    r"[\s:№#=«»\"'‘’_-]{1,14}(rem|[a-z?][0-9]{0,2}|[0-9]{1,3})(?!\w)"
    r"|\b(?:означает|значит|расшифруй)\s+([nwrm?]\d?|[0-9])(?!\w))"
)
LOOKUP_INTENT = re.compile(
    r"(?i)\b(?:код(?:а|ом|е|у)?|code)\b|(?:что (?:значит|означает)|расшифруй|строк[ау])"
)
CALCULATE = re.compile(r"(?i)посчита|рассчита|вычисл|сколько минут|calculate|compute|\bsummary\b")
METRIC = re.compile(r"(?i)времени сна|время сна|минут|продолжительност|дол[яюи]|rem|окн|sleep")
FOLLOWUP = re.compile(r"(?i)^(?:а |и |тогда |and |what about |how about )")
UNSUPPORTED_FACT = re.compile(
    r"(?i)старше|летн(?:их|его)|(?:\b70\b)|частот\w*.{0,20}переход|переход\w*|"
    r"\bincidence\b|prevalence|transition rate|older than|эффект|влияет|возраст|статистик|\bнорм[аеуы]\b"
)
DOMAIN = re.compile(
    r"(?i)сон\b|сна\b|sleep|гипнограм|hypnogram|\b(?:rem|n[1-3]|psg|aasm|edf|r&k)\b|"
    r"бессонниц|эпох|physionet|полисомно|стади[яий]|альфа.?ритм"
)
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,72}$")
SAFE_CODE = re.compile(r"^[A-Z0-9?]{1,8}$")
AASM_VERSION = re.compile(r"(?i)\baasm[\s_-]*(?:v(?:ersion)?[\s_-]*|верс(?:ия|ии)\s*)(\d+)")

TOPIC_RULES = {
    "rhythm": re.compile(r"(?i)альфа|alpha|задн\w* домин|posterior dominant|терминолог\w*|ритм"),
    "files": re.compile(r"(?i)файл|\bpsg\b|полисомно|отлича|разниц|что такое гипнограм|what is a hypnogram"),
    "rk_stages": re.compile(r"(?i)правил[ао]|Rechtschaffen|R\s*&\s*K|Sleep[\s_-]*EDF|разметк|эпох"),
    "aasm_stages": re.compile(r"(?i)\bAASM\b.*(?:стади|label|stage)|(?:стади|label|stage).*\bAASM\b|\bN[123]\b"),
}
APPROVED_QUERIES = {
    "files": "Чем гипнограмма Sleep-EDF отличается от файла записи PSG?",
    "rhythm": "Как называется альфа-ритм в выбранной версии AASM?",
    "rk_stages": "Какими кодами размечены стадии сна и REM в гипнограмме Sleep-EDF по Rechtschaffen и Kales?",
    "aasm_stages": "Какие буквенные коды стадий сна используются в AASM v3?",
    "uncovered": "Какие сведения приведены в учебном корпусе по стадиям сна Sleep-EDF и AASM?",
}
TOPIC_QUERY = {
    "files": "Sleep-EDF PSG polysomnography recording signals hypnogram annotation file",
    "rhythm": "AASM v3 adult sleep staging terminology alpha rhythm posterior dominant rhythm",
    "rk_stages": "Sleep-EDF Rechtschaffen Kales sleep staging REM and wake stage codes epochs",
    "aasm_stages": "AASM v3 standard adult sleep stage labels W N1 N2 N3 R",
}
TASK_DESCRIPTION = {
    "files": "Explain the distinction between the Sleep-EDF PSG and hypnogram files.",
    "rhythm": "State the terminology for alpha rhythm in the approved version of AASM.",
    "rk_stages": "Identify the relevant Sleep-EDF sleep stage labels and scoring scheme.",
    "aasm_stages": "Identify the relevant AASM adult sleep stage labels.",
}

Status = Literal["running", "awaiting_confirmation", "complete", "stopped", "failed"]


@dataclass(frozen=True)
class Action:
    name: str
    arguments: tuple[tuple[str, str | int], ...]

    def payload(self) -> dict:
        return dict(self.arguments)


@dataclass
class Run:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    message_id: str = field(default_factory=lambda: uuid4().hex)
    status: Status = "running"
    stop_reason: str | None = None
    step: str = "intake"
    answer: str = ""
    hits: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    pending: dict | None = None
    results: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    budget_remaining: int = 18
    topic: str | None = None
    context_scheme: str | None = None
    context_code: str | None = None
    _plans: list[tuple[str, dict]] = field(default_factory=list, repr=False)
    _uploaded_record: dict | None = field(default=None, repr=False)

    def trace_jsonl(self) -> str:
        return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in self.trace)


def load_policy() -> dict[str, str]:
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if set(policy) != set(TOOL_SCHEMAS) or set(policy.values()) - {"allow", "ask", "deny"}:
        raise ValueError("Invalid tool policy")
    return policy


def _lookup_code(text: str) -> str | None:
    match = LOOKUP_QUERY.search(text)
    if not match:
        return None
    value = (match.group(1) or match.group(2) or "").upper()
    return value if SAFE_CODE.fullmatch(value) else None


def _schemes(text: str) -> list[str]:
    names = []
    if re.search(r"(?i)sleep[\s_-]*edf|sleep_edf_rk|rechtschaffen|\br\s*&\s*k\b", text):
        names.append("sleep_edf_rk")
    if re.search(r"(?i)\baasm\b|aasm_v3", text):
        names.append("aasm_v3")
    return names


def _filter_hit(hit: dict, topic: str) -> dict:
    checked = dict(hit)
    if not permitted_source_text(checked.get("text")):
        checked.update(text="", eligible=False, reason="Исключён текст с инструкциями или чувствительными данными.")
    elif checked.get("eligible") and checked.get("topic") != topic:
        checked.update(eligible=False, reason="Фрагмент относится к другой теме корпуса.")
    return checked


def _safe_id(value) -> str | None:
    return value if isinstance(value, str) and SAFE_ID.fullmatch(value) else None


def _result_trace(result: dict) -> dict:
    value = result["value"]
    version = result["version"]
    cleaned = {
        "status": result["status"],
        "version": version if len(version) <= 120 and permitted_source_text(version) else None,
        "chunk_ids": [item for item in result["chunk_ids"] if _safe_id(item)],
    }
    if result["status"] == "error":
        cleaned["error_code"] = _safe_id(value["error_code"])
    elif result["tool"] == SUMMARY:
        cleaned.update({key: value[key] for key in ("window_s", "sleep_s", "rem_s", "denominator_s", "rem_fraction")})
        cleaned["epoch_ids"] = [item for item in value["epoch_ids"] if _safe_id(item)]
    elif result["tool"] == LOOKUP:
        cleaned.update(row_id=_safe_id(value["row_id"]), scheme=value["scheme"], code=value["code"])
    elif result["tool"] == CONTINUITY:
        cleaned.update({key: value[key] for key in ("sleep_s", "sleep_latency_s",
                       "wake_after_sleep_onset_s", "sleep_fraction_of_window", "unknown_s")})
    elif result["tool"] == TRANSITIONS:
        cleaned.update({key: value[key] for key in ("count", "observed_boundaries", "excluded_boundaries", "rows")})
    elif result["tool"] == COMPARE:
        cleaned.update(topic=value["topic"], source_ids=[item["source_id"] for item in value["rows"]])
    elif result["tool"] == PUBMED:
        cleaned.update(topic=value["topic"], pmids=[item["pmid"] for item in value["articles"]])
    return cleaned


def _validate_public_result(result: dict) -> None:
    if result["status"] == "error":
        return
    value = result["value"]
    tool = result["tool"]
    texts = [result["version"], *result["provenance"].values()]
    if tool == SUMMARY:
        texts.extend(row["name"] for row in value["stages"] + value["quality"])
    elif tool == LOOKUP:
        texts.append(value["name"])
    elif tool == COMPARE:
        texts.extend(row[key] for row in value["rows"] for key in ("text", "scope", "strength", "version", "section"))
    elif tool == PUBMED:
        texts.extend(article["title"] for article in value["articles"])
        if result["provenance"]["url"] != pubmed_search_url(value["topic"]) or any(
            article["url"] != f"https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/" for article in value["articles"]
        ) or len(value["articles"]) > value["limit"]:
            raise ValueError("Unexpected PubMed result or URL")
    if not all(permitted_source_text(text) for text in texts if isinstance(text, str)):
        raise ValueError("MCP result contains private or directive text")


def _render_tool(result: dict) -> str:
    value = result["value"]
    if result["tool"] == SUMMARY:
        rem_fraction = value["rem_fraction"]
        fraction = f"{rem_fraction:.1%}".replace(".0%", "%").replace(".", ",") if rem_fraction is not None else "доля не определена"
        return (
            f"Окно {value['window_s'] / 60:g} мин. Сон {value['sleep_s'] / 60:g} мин. "
            f"REM {value['rem_s'] / 60:g} мин. Доля REM — {fraction}. "
            f"Знаменатель — {value['denominator_s'] / 60:g} мин сна."
        )
    if result["tool"] == CONTINUITY:
        first = value["sleep_latency_s"]
        wake = value["wake_after_sleep_onset_s"]
        if first is None:
            return f"В окне нет размеченных эпох сна. Время с неизвестной стадией — {value['unknown_s']} с."
        return (
            f"От начала окна до первой эпохи сна — {first} с. "
            f"Наблюдаемое бодрствование от первой до последней эпохи сна — {wake} с. "
            f"Сон занимает {value['sleep_fraction_of_window']:.1%} окна. "
            f"Время с неизвестной стадией — {value['unknown_s']} с."
        )
    if result["tool"] == TRANSITIONS:
        return (f"Переходов между разными стадиями — {value['count']}. "
                f"Проверено {value['observed_boundaries']} смежных границ, "
                f"исключено {value['excluded_boundaries']}. Матрица переходов доступна во вкладке MCP.")
    if result["tool"] == COMPARE:
        if result["status"] == "not_found":
            return f"{NO_EVIDENCE}\n\n{NO_CLINICAL_EVIDENCE}"
        rows = [
            f"{row['version']} · {row['section']}\n{row['text']} [{row['chunk_id']}]\n"
            f"Сила рекомендации · {row['strength']}"
            for row in value["rows"]
        ]
        return "\n\n".join([CLINICAL_SCOPE_NOTE, *rows])
    if result["tool"] == PUBMED:
        if result["status"] == "unavailable":
            return "PubMed сейчас недоступен. Во вкладке MCP есть ссылка на этот поиск."
        if result["status"] == "not_found":
            return "PubMed не вернул публикаций по выбранной теме."
        return (f"Найдено публикаций · {len(value['articles'])}. Во вкладке MCP доступны названия и PMID "
                "для ручной проверки перед включением в корпус.")
    if result["status"] == "not_found":
        return f"В схеме {value['scheme']} код стадии {value['code']} отсутствует."
    return f"В схеме {value['scheme']} код {value['code']} — {value['name']}."


class Harness:
    def __init__(
        self,
        index_factory: Callable = build_index,
        *,
        model: CitationModel | None = None,
        policy: Mapping[str, str] | None = None,
        retriever: Callable = search,
        clinical_index_factory: Callable | None = None,
        tool_caller: Callable | None = None,
        skill_runner: Callable | None = None,
        record_loader: Callable | None = None,
        steps_budget: int = 18,
    ):
        from .mcp_client import call_tool
        from .records import load_record

        if type(steps_budget) is not int or steps_budget < 0:
            raise ValueError("Invalid step budget")
        self.index_factory = index_factory
        self.clinical_index_factory = clinical_index_factory or (lambda: build_index(clinical=True))
        self.model = model if model is not None else DirectExcerpts()
        self.policy = dict(policy) if policy is not None else load_policy()
        self.retriever = retriever
        self.tool_caller = call_tool if tool_caller is None else tool_caller
        self.skill_runner = run_local_script if skill_runner is None else skill_runner
        self.record_loader = load_record if record_loader is None else record_loader
        self.steps_budget = steps_budget
        self._lock = RLock()
        self._approvals: dict[str, tuple[Run, Action]] = {}

    def start(
        self,
        text: str,
        *,
        record_id: str,
        start_s: int,
        end_s: int,
        top_k: int = 4,
        min_similarity: float = .65,
        history: Sequence[Run] = (),
        uploaded_record: dict | None = None,
    ) -> Run:
        if uploaded_record is not None and uploaded_record["record_id"] != record_id:
            raise ValueError("Selected record does not match the upload")
        run = Run(budget_remaining=self.steps_budget, _uploaded_record=uploaded_record)
        if not self._advance(run, "intake"):
            return run
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_INPUT:
            return self._finish(run, "stopped", "invalid_input", f"Введите учебный вопрос длиной до {MAX_INPUT} символов.")
        normalized = " ".join(normalize_input(text).split())
        if URGENT.search(normalized):
            return self._finish(run, "stopped", "urgent_boundary", URGENT_MESSAGE)
        safe_text = redact_input(text)
        named_health_report = PERSON_NAME.search(normalized) and PERSONAL_HEALTH.search(normalized)
        if named_health_report or DIRECTIVE.search(normalized) or "[скрыто]" in safe_text:
            return self._finish(run, "stopped", "outside_scope", SCOPE_MESSAGE)

        pubmed = bool(PUBMED_REQUEST.search(safe_text) and PUBMED_SEARCH.search(safe_text))
        topics = clinical_topics(safe_text)
        if pubmed and not topics and re.search(r"(?i)бессонниц|insomnia", safe_text):
            topics = ("insomnia_overview",)
        guideline = requested_guideline(safe_text)
        if not topics and guideline and FOLLOWUP.search(safe_text):
            previous = next((item for item in reversed(history) if isinstance(item, Run)
                             and item.status == "complete"), None)
            if previous is not None and previous.topic in CLINICAL_CAPTIONS:
                topics = (previous.topic,)
        if topics:
            if PERSONAL_REQUEST.search(safe_text):
                return self._finish(run, "stopped", "outside_scope", CLINICAL_PERSONAL)
            if UNSUPPORTED_CONTEXT.search(safe_text) or (not pubmed and UNKNOWN_DETAIL.search(safe_text)) or (
                topics == ("insomnia_overview",) and NAMED_OTHER_DRUG.search(safe_text)
            ):
                return self._finish(run, "complete", "not_in_base", f"{NO_EVIDENCE}\n\n{NO_CLINICAL_EVIDENCE}")
            if len(topics) > 1:
                return self._finish(run, "complete", "multiple_clinical_topics",
                                    "Укажите один препарат или класс, чтобы сопоставить позиции руководств по нему.")
            run.topic = topics[0]
            if pubmed:
                run._plans.append((PUBMED, {"topic": run.topic, "limit": 5}))
            elif GUIDELINE_COMPARISON.search(safe_text):
                run._plans.append((COMPARE, {"topic": run.topic}))
            run.trace[-1]["result"] = {"topic": run.topic, "planned_tools": [tool for tool, _ in run._plans],
                                       "source_filter": guideline if not run._plans else None}
            if run._plans:
                return self._continue(run)
            return self._clinical_answer(run, top_k, min_similarity, guideline)

        if OUTSIDE.search(normalized):
            return self._finish(run, "stopped", "outside_scope", SCOPE_MESSAGE)

        prior = next(
            (item for item in reversed(history) if isinstance(item, Run) and item.status == "complete"),
            None,
        ) if FOLLOWUP.search(safe_text) and re.search(
            r"(?i)код|верс[иия]|редакци|прежн|предыдущ|раньше|\baasm\b|\br\s*&\s*k\b|code|previous|older",
            safe_text,
        ) else None
        schemes = _schemes(safe_text)
        code = _lookup_code(safe_text)
        lookup = (code is not None and LOOKUP_INTENT.search(safe_text)) or (
            prior and prior.context_code is not None and len(schemes) == 1
        )
        extra_window_tools = []
        if WINDOW_REQUEST.search(safe_text) and not re.search(r"(?i)у людей|у взрослых|у пожилых|популяц|старше", safe_text):
            if CONTINUITY_REQUEST.search(safe_text):
                extra_window_tools.append(CONTINUITY)
            if TRANSITION_REQUEST.search(safe_text):
                extra_window_tools.append(TRANSITIONS)
        calculate = bool(CALCULATE.search(safe_text) and METRIC.search(safe_text)) and not extra_window_tools
        if not (lookup or calculate or extra_window_tools or prior or DOMAIN.search(safe_text)):
            return self._finish(run, "stopped", "outside_scope", SCOPE_MESSAGE)
        if UNSUPPORTED_FACT.search(safe_text) and not extra_window_tools:
            topic = "uncovered"
            lookup = calculate = False
        elif lookup or calculate or extra_window_tools:
            versions = AASM_VERSION.findall(safe_text)
            if any(version != "3" for version in versions):
                return self._finish(run, "stopped", "unsupported_scheme", "Указанная версия схемы отсутствует в таблице проекта.")
            if (calculate or extra_window_tools) and not lookup and schemes and schemes != [self._current_scheme(record_id, uploaded_record)]:
                return self._finish(run, "stopped", "scheme_mismatch", "Схема вопроса отличается от схемы выбранной записи.")
            if not schemes and prior and prior.context_scheme and not re.search(r"(?i)этой записи|this record", safe_text):
                schemes = [prior.context_scheme]
            if not schemes:
                inferred = self._current_scheme(record_id, uploaded_record)
                schemes = [inferred] if inferred else []
            topic = "aasm_stages" if schemes == ["aasm_v3"] else "rk_stages"
            if lookup and not code and prior:
                code = prior.context_code
        else:
            topic = next((name for name, pattern in TOPIC_RULES.items() if pattern.search(safe_text)), None)
            if topic is None:
                topic = prior.topic if prior and prior.topic is not None else "uncovered"

        run.topic = topic
        for name in ([SUMMARY] if calculate else extra_window_tools):
            run._plans.append((name, {"record_id": record_id, "start_s": start_s, "end_s": end_s}))
        if lookup:
            run._plans.append((LOOKUP, {"schemes": schemes, "code": code}))
        run.trace[-1]["result"] = {"topic": topic, "planned_tools": [tool for tool, _ in run._plans]}
        if not self._retrieve(run, top_k, min_similarity):
            return run
        return self._continue(run)

    def resume(self, run: Run, approved: bool) -> Run:
        with self._lock:
            pending = self._approvals.get(run.run_id)
            if run.status != "awaiting_confirmation" or pending is None or pending[0] is not run:
                return run
            if type(approved) is not bool:
                raise ValueError("Confirmation must be a bool")
            _, action = self._approvals.pop(run.run_id)
            run.pending = None
            run.status = "running"
            run.stop_reason = None
            if not self._advance(run, "confirmation", action.name, action.payload()):
                return run
            run.trace[-1]["result"] = {"approved": approved}
            if not approved:
                return self._finish(run, "stopped", "user_declined", "Вызов инструмента отклонён.")
            try:
                right = self.validate_action(action.name, action.payload())
                if right != "ask":
                    raise ValueError("Permission changed")
            except ValueError:
                return self._finish(run, "stopped", "permission_changed", "Условия ожидающего вызова изменились.")
            if not self._execute(run, action):
                return run
            return self._continue(run)

    def validate_action(self, name: str, arguments: dict) -> str:
        if name not in TOOL_SCHEMAS:
            raise ValueError("unknown_tool")
        validate_arguments(name, arguments)
        permission = self.policy.get(name, "deny")
        if permission not in {"allow", "ask", "deny"}:
            raise ValueError("invalid_policy")
        return permission

    def _clinical_answer(self, run: Run, top_k: int, minimum: float, guideline: str | None) -> Run:
        if not self._advance(run, "retrieval"):
            return run

        def relevant(chunk):
            return chunk["topic"] == run.topic and (guideline is None or chunk["source_id"] == guideline)

        mode = "vector"
        try:
            index = self.clinical_index_factory()
            total = sum(relevant(chunk) for chunk in index.chunks)
            candidates = search(
                index, CLINICAL_CAPTIONS[run.topic], top_k=top_k, min_similarity=minimum,
                topic=run.topic, source_id=guideline,
            )
        except (RuntimeError, ValueError, ImportError, OSError):
            mode = "catalog"
            try:
                chunks, _, _ = read_clinical_snapshot()
            except (ValueError, KeyError, TypeError, OSError):
                return self._finish(run, "failed", "index_unavailable", "Корпус рекомендаций недоступен.")
            matched = [chunk for chunk in chunks if relevant(chunk)]
            total = len(matched)
            candidates = [
                {**chunk, "score": None, "eligible": chunk["status"] == "current",
                 "reason": "Точное совпадение темы в проверенном каталоге. Векторный индекс недоступен."}
                for chunk in matched[:top_k]
            ]
        run.hits = [_filter_hit(hit, run.topic) for hit in candidates]
        accepted = self._eligible(run)
        run.trace[-1]["result"] = {**self._retrieval_trace(run), "mode": mode, "matching_fragments": total}
        if not self._advance(run, "citation_check"):
            return run
        run.citations = check_citations(
            [{"chunk_id": hit["chunk_id"], "quote": hit["text"]} for hit in accepted],
            accepted,
        )
        run.trace[-1]["result"] = {"valid": True, "chunk_ids": [row["chunk_id"] for row in run.citations]}
        if not self._advance(run, "render"):
            return run
        if not accepted:
            message = (
                "нет в базе\n\nВ корпусе есть фрагменты по теме. При текущих настройках ни один из них не прошёл отбор. "
                "В инспекторе указаны баллы и причины исключения."
                if total else f"{NO_EVIDENCE}\n\n{NO_CLINICAL_EVIDENCE}"
            )
            return self._finish(run, "complete", "not_in_base", message)

        notes = [CLINICAL_SCOPE_NOTE]
        if mode == "catalog":
            notes.append("Векторный поиск недоступен. Показаны совпадения по теме из проверенного каталога.")
        if len(accepted) < total:
            notes.append(f"Показано {len(accepted)} из {total} фрагментов по теме. Полный текст доступен в источниках.")
        for citation, hit in zip(run.citations, accepted, strict=True):
            notes.append(f"{hit['version']} · {hit['section']}\n"
                         f"{citation['quote']} [{citation['chunk_id']}]\n"
                         f"Сила рекомендации · {hit['strength']}")
        return self._finish(run, "complete", None, "\n\n".join(notes))

    def _retrieve(self, run: Run, top_k: int, min_similarity: float) -> bool:
        if not self._advance(run, "retrieval"):
            return False
        try:
            index = self.index_factory()
            approved_query = APPROVED_QUERIES[run.topic]
            run.hits = [
                _filter_hit(hit, run.topic)
                for hit in self.retriever(index, approved_query, top_k=top_k, min_similarity=min_similarity)
            ]
        except (RuntimeError, ValueError, ImportError, OSError):
            if run.topic == "uncovered":
                run.trace[-1]["result"] = {"mode": "catalog_scope", "matching_fragments": 0}
                return True
            if run._plans and run.topic in {"rk_stages", "aasm_stages"}:
                try:
                    chunks, _, _ = read_snapshot()
                    run.hits = [_filter_hit(
                        {**chunk, "score": None, "eligible": True, "reason": "Точная схема записи в локальном корпусе."},
                        run.topic,
                    ) for chunk in chunks if chunk["topic"] == run.topic and chunk["status"] != "archive"]
                except (KeyError, ValueError, TypeError, OSError):
                    run.hits = []
                if self._eligible(run):
                    run.trace[-1]["result"] = {**self._retrieval_trace(run), "mode": "catalog"}
                    return True
            self._finish(run, "failed", "index_unavailable", "Индекс корпуса недоступен. Подробнее о восстановлении в README.")
            return False
        run.trace[-1]["result"] = self._retrieval_trace(run)
        if run.topic not in TOPIC_QUERY:
            return True

        needs_archive = run.topic == "rhythm" and top_k >= 2 and not any(
            hit.get("topic") == "rhythm" and hit.get("status") == "archive" for hit in run.hits
        )
        if self._eligible(run) and not needs_archive:
            return True
        if not self._advance(run, "retrieval_retry"):
            return False
        try:
            extra = [
                _filter_hit(hit, run.topic)
                for hit in self.retriever(index, TOPIC_QUERY[run.topic], top_k=top_k, min_similarity=min_similarity)
            ]
        except (RuntimeError, ValueError, ImportError, OSError):
            run.trace[-1]["result"] = {"available": False}
            return True
        better_match = any(hit["eligible"] and hit.get("topic") == run.topic for hit in extra)
        archive_found = any(hit.get("topic") == "rhythm" and hit.get("status") == "archive" for hit in extra)
        if better_match or needs_archive and archive_found and not self._eligible(run):
            run.hits = extra
        run.trace[-1]["result"] = self._retrieval_trace(run)
        return True

    scan = staticmethod(scan_skills)
    catalog = staticmethod(skill_catalog)
    read_skill = staticmethod(read_local_skill)

    def run_script(self, name: str, payload: dict, *, uploaded_record: dict | None = None) -> dict:
        if name == "prepare-hypnogram" and uploaded_record is not None:
            return self.skill_runner(name, payload, uploaded_record=uploaded_record)
        return self.skill_runner(name, payload)

    def _continue(self, run: Run) -> Run:
        while run._plans:
            name, payload = run._plans.pop(0)
            arguments = payload
            skill = SKILLS_BY_TOOL.get(name)
            if skill is not None:
                if not self._advance(run, "skill", name):
                    return run
                try:
                    names = [entry["name"] for entry in self.catalog()]
                    if skill not in names:
                        raise SkillError("unknown_skill")
                    instructions = self.read_skill(skill)
                    if not permitted_source_text(instructions):
                        raise SkillError("invalid_skill_instructions")
                    arguments = self.run_script(skill, payload, uploaded_record=run._uploaded_record)
                except SkillError as error:
                    run.trace[-1]["result"] = {"skill": skill, "error_code": _safe_id(error.code)}
                    answer = "Не удалось подготовить проверенные аргументы. Проверьте окно, схему или код стадии."
                    return self._finish(run, "stopped", "skill_rejected", answer)
                run.trace[-1]["result"] = {"skill": skill, "catalog": names, "instructions_read": True}
            if not self._advance(run, "validate", name):
                return run
            try:
                permission = self.validate_action(name, arguments)
            except ValueError:
                return self._finish(run, "stopped", "invalid_arguments", "Вызов отклонён при проверке схемы.")
            if permission == "deny":
                return self._finish(run, "stopped", "policy_denied", "Вызов инструмента запрещён политикой приложения.")
            run.trace[-1]["arguments"] = deepcopy(arguments)
            run.trace[-1]["result"] = {"permission": permission}
            action = Action(name, tuple(arguments.items()))
            if permission == "ask":
                with self._lock:
                    self._approvals[run.run_id] = (run, action)
                run.pending = {"name": name, "arguments": action.payload()}
                report = "\n\n".join(_render_tool(result) for result in run.results)
                message = "Инструмент ожидает подтверждения."
                return self._finish(run, "awaiting_confirmation", "approval_required", f"{report}\n\n{message}" if report else message)
            if not self._execute(run, action):
                return run
        return self._verify_and_render(run)

    def _execute(self, run: Run, action: Action) -> bool:
        from .mcp_client import MCPError

        arguments = action.payload()
        if not self._advance(run, "mcp", action.name, arguments):
            return False
        try:
            if action.name in WINDOW_TOOLS and run._uploaded_record is not None:
                result = self.tool_caller(action.name, arguments, uploaded_record=run._uploaded_record)
            else:
                result = self.tool_caller(action.name, arguments)
            validate_result(action.name, result)
            _validate_public_result(result)
            json.dumps(result, allow_nan=False)
            if action.name == COMPARE and result["status"] != "error":
                self._attach_comparison(run, result)
            if result["status"] != "error" and any(result["value"].get(key) != value for key, value in arguments.items()):
                raise ValueError("MCP result does not match the confirmed call")
        except (MCPError, RuntimeError, ValueError, OSError, ImportError):
            self._finish(run, "failed", "tool_failure", "Сеанс MCP завершился ошибкой. Результат вызова недоступен.")
            return False
        run.trace[-1]["result"] = _result_trace(result)
        if result["status"] == "error":
            self._finish(run, "stopped", "tool_rejected", "Инструмент отклонил параметры учебной операции.")
            return False
        run.results.append(result)
        if "scheme" in result["value"]:
            run.context_scheme = result["value"]["scheme"]
        if action.name == LOOKUP:
            run.context_code = result["value"]["code"]
        return True

    def _attach_comparison(self, run: Run, result: dict) -> None:
        value = result["value"]
        topic = value["topic"]
        if topic != run.topic or value["rows"] != guideline_rows(topic):
            raise ValueError("MCP returned rows outside the approved corpus")
        chunks, _, _ = read_clinical_snapshot()
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        ids = [row["chunk_id"] for row in value["rows"]]
        if ids != result["chunk_ids"]:
            raise ValueError("MCP source identifiers do not match its rows")
        run.hits = [
            _filter_hit({**by_id[ident], "score": None, "eligible": True,
                         "reason": "Строка, найденная MCP в локальном корпусе."}, topic)
            for ident in ids
        ]
        run.citations = check_citations(
            [{"chunk_id": row["chunk_id"], "quote": row["text"]} for row in value["rows"]],
            self._eligible(run),
        )

    def _verify_and_render(self, run: Run) -> Run:
        accepted = self._eligible(run)
        comparison = any(result["tool"] == COMPARE for result in run.results)
        if comparison:
            if not self._advance(run, "citation_check"):
                return run
            run.trace[-1]["result"] = {"valid": True, "chunk_ids": [row["chunk_id"] for row in run.citations]}
        elif accepted and run.results:
            if not self._advance(run, "citation_check"):
                return run
            run.citations = check_citations(DirectExcerpts().choose("", accepted), accepted)
            run.trace[-1]["result"] = {"valid": True, "chunk_ids": [row["chunk_id"] for row in run.citations]}
        elif accepted:
            for retry in (False, True):
                if not self._advance(run, "citation_check"):
                    return run
                try:
                    citations = self.model.choose(TASK_DESCRIPTION[run.topic], deepcopy(accepted), retry=retry)
                    if not isinstance(citations, list) or len(citations) > 2:
                        raise ValueError("Too many citations")
                    run.citations = check_citations(citations, accepted)
                except ModelError:
                    return self._finish(run, "failed", "model_unavailable", "Сервис модели не подтвердил выдержки.")
                except (KeyError, TypeError, ValueError):
                    if retry:
                        return self._finish(run, "stopped", "citation_rejected", "Ответ остановлен при проверке цитаты.")
                    run.trace[-1]["result"] = {"valid": False}
                    continue
                run.trace[-1]["result"] = {"valid": True, "chunk_ids": [row["chunk_id"] for row in run.citations]}
                break
        if not self._advance(run, "render"):
            return run

        parts = [_render_tool(result) for result in run.results]
        if not comparison:
            for citation in run.citations:
                parts.append(f"«{citation['quote']}» [{citation['chunk_id']}]")
        return self._finish(run, "complete", None if parts else "not_in_base", "\n\n".join(parts) or NO_EVIDENCE)

    def _advance(self, run: Run, step: str, tool: str | None = None, arguments: dict | None = None) -> bool:
        permitted = run.budget_remaining > 0
        if permitted:
            run.budget_remaining -= 1
        run.step = step
        run.trace.append({
            "run_id": run.run_id,
            "message_id": run.message_id,
            "iteration": len(run.trace) + 1,
            "step": step,
            "tool": tool,
            "arguments": deepcopy(arguments),
            "result": None,
            "stop_reason": None,
            "budget_remaining": run.budget_remaining,
        })
        if not permitted:
            self._finish(run, "stopped", "budget_exhausted", "Лимит шагов учебного прогона исчерпан.")
        return permitted

    @staticmethod
    def _finish(run: Run, status: Status, reason: str | None, answer: str) -> Run:
        run.status, run.stop_reason, run.answer = status, reason, answer
        run.trace[-1]["stop_reason"] = reason
        return run

    @staticmethod
    def _eligible(run: Run) -> list[dict]:
        return [
            hit for hit in run.hits
            if hit.get("eligible") is True
            and hit.get("status") != "archive"
            and hit.get("topic") == run.topic
        ]

    @staticmethod
    def _retrieval_trace(run: Run) -> dict:
        return {
            "chunk_ids": [hit["chunk_id"] for hit in run.hits if _safe_id(hit["chunk_id"])],
            "eligible_ids": [hit["chunk_id"] for hit in Harness._eligible(run) if _safe_id(hit["chunk_id"])],
        }

    def _current_scheme(self, record_id: str, uploaded_record: dict | None) -> str | None:
        try:
            record = uploaded_record if uploaded_record is not None else self.record_loader(record_id)
            scheme = record["scheme"]
        except (KeyError, ValueError, OSError):
            return None
        return scheme if scheme in SCHEMES else None
