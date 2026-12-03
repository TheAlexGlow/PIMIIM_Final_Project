"""Streamlit entry point for the hypnogram audit demonstration."""

from dataclasses import dataclass
from urllib.parse import urlsplit

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from sleep_audit.corpus import read_clinical_snapshot, read_snapshot
from sleep_audit.harness import Harness
from sleep_audit.model import ModelError, model_from_settings
from sleep_audit.privacy import MAX_INPUT
from sleep_audit.rag import build_index
from sleep_audit.records import RECORD_IDS, load_record
from sleep_audit.tool_contract import COMPARE, CONTINUITY, LOOKUP, PUBMED, SUMMARY, TRANSITIONS
from sleep_audit.ui import (
    Message, SCENARIOS, STATUS_LABELS, bounds, clock, public_question_caption, stage_graph,
)


MODEL_SETTINGS = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
CITED_HOSTS = {
    "physionet.org", "aasm.org", "isr.aasm.org", "www.healthquality.va.gov",
    "onlinelibrary.wiley.com", "pubmed.ncbi.nlm.nih.gov",
}
STEP_LABELS = {
    "intake": "Определение темы",
    "retrieval": "Поиск доказательств",
    "retrieval_retry": "Повтор поиска",
    "skill": "Подготовка аргументов",
    "validate": "Проверка разрешения",
    "confirmation": "Подтверждение пользователем",
    "mcp": "Вызов инструмента",
    "citation_check": "Проверка ссылок на фрагменты",
    "render": "Сборка ответа",
}
MODEL_LABELS = {
    "demo": "Демо · прямые выдержки из корпуса",
    "provider": "Модель · проверяемые цитаты",
}


@dataclass(frozen=True)
class Selection:
    record: dict
    window: tuple[int, int]
    top_k: int
    minimum: float


@st.cache_resource(show_spinner=False)
def approved_index():
    return build_index()


@st.cache_resource(show_spinner=False)
def approved_clinical_index():
    return build_index(clinical=True)


def session_harness():
    if "audit_harness" not in st.session_state:
        try:
            values = {key: st.secrets[key] for key in MODEL_SETTINGS if key in st.secrets}
        except StreamlitSecretNotFoundError:
            values = {}
        model = model_from_settings(values)
        st.session_state["audit_harness"] = Harness(
            approved_index, model=model, clinical_index_factory=approved_clinical_index,
        )
        st.session_state["audit_model_mode"] = model.mode
    return st.session_state["audit_harness"]


def source_link(label: str, url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname in CITED_HOSTS:
        st.link_button(label, url)


def controls(waiting: bool) -> Selection:
    with st.container(border=True):
        record_controls, search_controls = st.columns((2.3, 1))
        with record_controls:
            records = {record_id: load_record(record_id) for record_id in RECORD_IDS}
            record_id = st.selectbox(
                "Учебная запись", RECORD_IDS, format_func=lambda key: records[key]["title"],
                key="audit_record_id", disabled=waiting,
            )
            record = records[record_id]
            edges = bounds(record)
            window = st.select_slider(
                "Окно аудита", options=edges, value=(edges[0], edges[-1]),
                key=f"audit_window_{record_id}", format_func=clock, disabled=waiting,
                help="Отрезок записи для расчёта. Начальная граница включена, конечная исключена.",
            )
        with search_controls:
            top_k = st.slider(
                "Фрагменты поиска (top_k)", min_value=1, max_value=5, value=4,
                key="audit_top_k", disabled=waiting,
                help="Сколько наиболее близких фрагментов показать перед отбором по сходству и версии источника.",
            )
            minimum = st.slider(
                "Минимальное сходство", min_value=0.0, max_value=1.0, value=.65, step=.01,
                key="audit_minimum", disabled=waiting, help="Минимальный балл косинусного сходства для допуска фрагмента. Балл не равен вероятности правильности.",
            )
    return Selection(record, window, top_k, minimum)


def result_summary(run):
    if run is None:
        return None
    for result in run.results:
        if result["tool"] == SUMMARY and result["status"] == "ok":
            return result["value"]
    return None


def plot_record(record: dict, window: tuple[int, int], shown_ids: tuple[str, ...], key: str) -> None:
    st.vega_lite_chart(spec=stage_graph(record, window, shown_ids), width="stretch", key=key)


def show_record(selection: Selection, run) -> None:
    record, window = selection.record, selection.window
    summary = result_summary(run)
    shown_ids = ()
    if (summary and summary["record_id"] == record["record_id"]
            and (summary["start_s"], summary["end_s"]) == window):
        shown_ids = tuple(summary["epoch_ids"])
    with st.container(border=True):
        heading, selected = st.columns((2.5, 1))
        heading.subheader("Гипнограмма")
        selected.caption(f"Окно [{clock(window[0])}, {clock(window[1])}) · {record['scheme']}")
        plot_record(record, window, shown_ids, "active-hypnogram")
        st.caption("Время идёт слева направо. Ступень показывает стадию, которую разметчик назначил этому интервалу.")
        st.caption("При наведении видны код стадии из файла разметки, ID эпохи и её границы.")
        with st.expander("Что означают коды?"):
            if record["scheme"] == "sleep_edf_rk":
                st.write("W — бодрствование, R — REM-сон, 1–4 — стадии NREM по схеме Rechtschaffen и Kales. M означает движение, ? — отсутствие оценки.")
            else:
                st.write("W — бодрствование, R — REM-сон, N1–N3 — стадии NREM по схеме AASM.")
        if shown_ids:
            st.caption("Зелёные точки · эпохи выбранного расчёта MCP.")
        with st.expander("Происхождение записи"):
            provenance = record["provenance"]
            st.text(provenance["reference"])
            if provenance.get("license"):
                st.text(f"Лицензия · {provenance['license']}")
            if provenance.get("source_file"):
                st.text(provenance["source_file"])
            if "source_window_start_s" in provenance:
                st.text(f"Исходное окно [{provenance['source_window_start_s']}, "
                        f"{provenance['source_window_end_s']}) с")
            if provenance.get("source_sha256"):
                st.code(provenance["source_sha256"], language=None)
            if provenance.get("url"):
                source_link("Источник записи", provenance["url"])


def show_history(entries: list[Message]) -> None:
    if not entries:
        st.caption("Выберите пример или задайте вопрос о записи или корпусе.")
    for entry in entries:
        with st.chat_message("user"):
            st.text(entry.caption)
        with st.chat_message("assistant"):
            st.text(entry.run.answer)
            st.caption(STATUS_LABELS.get(entry.run.status, entry.run.status))


def approval(harness, run) -> None:
    with st.container(border=True):
        st.markdown("**Подтвердите MCP-вызов**")
        st.code(run.pending["name"], language=None)
        st.json(run.pending["arguments"])
        yes, no = st.columns(2)
        approved = yes.button("Подтвердить", key=f"approve_{run.run_id}", type="primary", width="stretch")
        declined = no.button("Отклонить", key=f"decline_{run.run_id}", width="stretch")
        if approved or declined:
            with st.spinner("Обработка решения…"):
                harness.resume(run, approved=approved)
            st.rerun()


def show_sources(run) -> None:
    if not run.hits:
        st.caption("Для этого сообщения кандидатов нет.")
    for hit in run.hits:
        state = "Допущен" if hit["eligible"] else "Исключён"
        score = hit["score"]
        match = f"сходство {score:.3f}" if score is not None else "совпадение темы"
        label = f"{state} · {hit['chunk_id']} · {match}"
        with st.expander(label, expanded=hit["eligible"]):
            st.caption(f"{hit['source_id']} · {hit['version']} · {hit['section']} · {hit['status']}")
            st.text(hit["reason"])
            if hit.get("scope"):
                st.caption(f"{hit['scope']} · {hit['strength']}")
            st.text(hit["text"])
            source_link(f"Открыть источник · {hit['chunk_id']}", hit["url"])
    if run.citations:
        st.markdown("**Выдержки из локального корпуса**")
        for item in run.citations:
            st.text(f"[{item['chunk_id']}] {item['quote']}")


def percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100 * value:.2f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def show_tools(run, selection: Selection) -> None:
    if not run.results:
        st.caption("Завершённых MCP-вызовов нет.")
    for result in run.results:
        with st.container(border=True):
            tool, value = result["tool"], result["value"]
            st.code(tool, language=None)
            st.caption(f"Статус · {result['status']}    Версия · {result['version']}")
            if result["chunk_ids"]:
                st.caption("Основания · " + " ".join(f"[{item}]" for item in result["chunk_ids"]))
            if tool == SUMMARY and result["status"] == "ok":
                st.markdown("**Показатели окна**")
                st.text(
                    f"Длительность окна · {clock(value['window_s'])}\n"
                    f"Время сна · {clock(value['sleep_s'])}\n"
                    f"REM · {clock(value['rem_s'])} · {percent(value['rem_fraction'])}\n"
                    f"Знаменатель долей · {clock(value['denominator_s'])} времени сна"
                )
                stages = [{"Код": row["code"], "Стадия": row["name"], "Секунды": row["duration_s"],
                           "Доля сна": percent(row["fraction_of_sleep"])} for row in value["stages"]]
                if stages:
                    st.dataframe(stages, hide_index=True, width="stretch")
                if value["gaps_s"]:
                    st.text(f"Длительность пропусков · {value['gaps_s']} с")
                if value["quality"]:
                    st.markdown("**Качество разметки**")
                    st.dataframe([{"Код": row["code"], "Категория": row["name"],
                                   "Секунды": row["duration_s"]} for row in value["quality"]],
                                 hide_index=True, width="stretch")
                with st.expander(f"Эпохи расчёта · {len(value['epoch_ids'])}"):
                    st.text(" ".join(value["epoch_ids"]))
                    summary_window = (value["start_s"], value["end_s"])
                    if value["record_id"] != selection.record["record_id"] or summary_window != selection.window:
                        plot_record(load_record(value["record_id"]), summary_window,
                                    tuple(value["epoch_ids"]), f"report-hypnogram-{run.run_id}")
            elif tool == LOOKUP and "scheme" in value:
                st.text(
                    f"Схема · {value['scheme']}\nКод · {value['code']}\n"
                    f"Название · {value['name'] or 'код отсутствует в таблице'}"
                )
                if value["row_id"]:
                    st.text(f"Строка · {value['row_id']}")
            elif tool == CONTINUITY and result["status"] == "ok":
                first, wake = value["sleep_latency_s"], value["wake_after_sleep_onset_s"]
                st.caption("Начало отсчёта — левая граница окна. Бодрствование внутри сна считают до конца последней эпохи сна.")
                st.dataframe([{
                    "До первой эпохи сна, с": first,
                    "Бодрствование внутри сна, с": wake,
                    "Время сна, с": value["sleep_s"],
                    "Доля сна в окне": percent(value["sleep_fraction_of_window"]),
                    "Неизвестная стадия или пробел, с": value["unknown_s"],
                }], hide_index=True)
            elif tool == TRANSITIONS and result["status"] == "ok":
                st.caption(f"Смены стадии · {value['count']} · подходящие границы · {value['observed_boundaries']} · "
                           f"исключённые границы · {value['excluded_boundaries']}")
                codes = sorted({row[key] for row in value["rows"] for key in ("from_code", "to_code")})
                if codes:
                    counts = {(row["from_code"], row["to_code"]): row["count"] for row in value["rows"]}
                    st.dataframe([
                        {"Из стадии": before, **{after: counts.get((before, after), 0) for after in codes}}
                        for before in codes
                    ], hide_index=True)
                else:
                    st.caption("В выбранном окне нет переходов между разными размеченными стадиями.")
            elif tool == COMPARE and value.get("rows"):
                st.dataframe([{"Фрагмент": row["chunk_id"], "Руководство": row["version"],
                               "Область": row["scope"], "Раздел": row["section"],
                               "Рекомендация": row["text"], "Сила": row["strength"]}
                              for row in value["rows"]], hide_index=True)
            elif tool == PUBMED:
                st.caption("Библиографические записи для ручной проверки перед включением в корпус.")
                if result["provenance"]["url"]:
                    source_link("Открыть этот поиск в PubMed", result["provenance"]["url"])
                for article in value.get("articles", []):
                    st.text(f"{article['year'] or 'Год не указан'} · {article['title']}")
                    source_link(f"PubMed · PMID {article['pmid']}", article["url"])
            with st.expander("Структурированный результат"):
                st.json(result)


def show_trace(run) -> None:
    st.caption("Журнал шагов для выбранного сообщения. Здесь видны источники, вызовы, результаты и причины остановки.")
    st.caption(f"Сообщение {run.message_id} · Прогон {run.run_id}")
    for turn in run.trace:
        turn_step = turn.get("step", "")
        label = STEP_LABELS.get(turn_step, turn_step)
        tool = f" · {turn['tool']}" if turn.get("tool") else ""
        with st.expander(f"{turn['iteration']}. {label}{tool}"):
            st.json(turn)
    st.download_button(
        "Скачать очищенную трассу JSONL", data=run.trace_jsonl(),
        file_name=f"{run.run_id}.jsonl", mime="application/x-ndjson", on_click="ignore",
    )


def inspector(entries: list[Message], selection: Selection):
    st.subheader("Инспектор")
    if not entries:
        st.caption("После отправки сообщения здесь появятся источники, MCP и трасса.")
        return None
    by_id = {entry.run.run_id: entry for entry in entries}
    labels = {entry.run.run_id: f"{number}. {entry.caption[:78]}" for number, entry in enumerate(entries, 1)}
    key = st.selectbox(
        "Сообщение для проверки", options=list(reversed(by_id)), key="audit_inspected_run",
        format_func=labels.__getitem__,
    )
    entry = by_id[key]
    run = entry.run
    status = STATUS_LABELS.get(run.status, run.status)
    st.caption(f"{status} · {STEP_LABELS.get(run.step, run.step)}")
    if run.stop_reason:
        st.text(f"Причина · {run.stop_reason}")
    evidence, tools, trace = st.tabs(("Источники", "MCP", "Трасса"))
    with evidence:
        if any(hit["score"] is None for hit in run.hits):
            st.caption(f"Подбор по теме · top_k {entry.top_k} · балл сходства недоступен")
        else:
            st.caption(f"Косинусное сходство · top_k {entry.top_k} · порог {entry.minimum:.2f}")
        show_sources(run)
    with tools:
        show_tools(run, selection)
    with trace:
        show_trace(run)
    return run


def show_collection() -> None:
    with st.expander("Какие источники есть в базе?"):
        for title, reader in (
            ("Гипнограммы и схемы разметки", read_snapshot),
            ("Лечение хронической бессонницы у взрослых", read_clinical_snapshot),
        ):
            st.markdown(f"**{title}**")
            try:
                chunks, _, _ = reader()
            except (ValueError, KeyError, TypeError, OSError):
                st.caption("Список источников временно недоступен.")
                continue
            seen = set()
            for chunk in chunks:
                edition = (chunk["source_id"], chunk["version"])
                if edition not in seen:
                    source_link(chunk["version"], chunk["url"])
                    seen.add(edition)


def show_scenarios(waiting: bool) -> None:
    with st.expander("Подставить учебный вопрос", expanded=not waiting):
        for offset in range(0, len(SCENARIOS), 2):
            columns = st.columns(2)
            for column, (label, text) in zip(columns, SCENARIOS[offset:offset + 2]):
                if column.button(label, key=f"scenario_{label}", width="stretch", disabled=waiting):
                    st.session_state["audit_chat_input"] = text


def queue_question() -> None:
    st.session_state["audit_queued_message"] = st.session_state.get("audit_chat_input")


def main() -> None:
    st.set_page_config(page_title="Аудит гипнограммы", page_icon="📈", layout="wide")
    st.markdown(
        """
        <style>
        .block-container { max-width: 1330px; padding-top: 2rem; }
        [data-testid="stChatMessage"] pre { white-space: pre-wrap; overflow-wrap: anywhere; }
        [data-testid="stText"] pre { white-space: pre-wrap; overflow-wrap: anywhere; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Аудит гипнограммы")
    st.caption("Учебный аудит стадий сна и справочник клинических рекомендаций по хронической бессоннице у взрослых.")
    show_collection()
    try:
        harness = session_harness()
    except ModelError:
        st.error("Проверьте параметры провайдера модели или удалите их, чтобы запустить демо.")
        return
    st.caption(MODEL_LABELS[st.session_state["audit_model_mode"]])

    entries = st.session_state.setdefault("audit_messages", [])
    waiting = bool(entries and entries[-1].run.status == "awaiting_confirmation")
    selection = controls(waiting)
    chart = st.container()
    conversation, inspection = st.columns((1.22, 1))
    with conversation:
        st.subheader("Чат")
        show_history(entries)
        if waiting:
            approval(harness, entries[-1].run)
        show_scenarios(waiting)
        st.chat_input(
            "Вопрос о записи, стадиях сна или рекомендациях при бессоннице", key="audit_chat_input",
            max_chars=MAX_INPUT, disabled=waiting, accept_file=False, on_submit=queue_question,
        )
        question = st.session_state.pop("audit_queued_message", None)
        if question and not waiting:
            with st.spinner("Проверка запроса и поиск по корпусу…"):
                run = harness.start(
                    question, record_id=selection.record["record_id"],
                    start_s=selection.window[0], end_s=selection.window[1],
                    top_k=selection.top_k, min_similarity=selection.minimum,
                    history=[item.run for item in entries if item.run.status == "complete"],
                )
            caption = public_question_caption(question, run.topic)
            entries.append(Message(caption, run, selection.top_k, selection.minimum))
            st.session_state["audit_inspected_run"] = run.run_id
            st.rerun()
    with inspection:
        inspected = inspector(entries, selection)
    with chart:
        show_record(selection, inspected)


if __name__ == "__main__":
    main()
