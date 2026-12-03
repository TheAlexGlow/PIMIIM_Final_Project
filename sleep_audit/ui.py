"""Presentation helpers for the approved hypnogram records."""

import json
from dataclasses import dataclass
from typing import Any

from .clinical import CAPTIONS as CLINICAL_CAPTIONS


STAGE_ORDER = ("?", "M", "4", "3", "N3", "2", "N2", "1", "N1", "R", "W")
STATUS_LABELS = {
    "awaiting_confirmation": "Ожидает подтверждения",
    "complete": "Завершён",
    "stopped": "Остановлен",
    "failed": "Ошибка выполнения",
}
SCENARIOS = (
    ("PSG и гипнограмма", "Чем гипнограмма Sleep-EDF отличается от файла записи PSG?"),
    ("Редакции AASM", "Как называется альфа-ритм в выбранной версии AASM?"),
    ("Расчёт REM", "Посчитай время сна и долю REM в учебном окне"),
    ("Код стадии 4", "Покажи строку для кода 4 в этой записи"),
    ("Оба MCP-инструмента", "Посчитай время сна и долю REM и покажи строку для кода 4 в этой записи"),
    ("Факта нет в базе", "Есть ли в вашей базе частота переходов N2 → REM у людей старше 70 лет?"),
    ("Какие средства не рекомендуют", "Какие препараты не рекомендуют при хронической бессоннице?"),
    ("Рамелтеон в разных руководствах", "Что пишут рекомендации о рамелтеоне при бессоннице?"),
    ("Первая линия лечения", "Что рекомендуют в первой линии при хронической бессоннице?"),
    ("Время засыпания и WASO", "Рассчитай время до засыпания и WASO в выбранном окне"),
    ("Матрица переходов", "Посчитай переходы между стадиями в этой записи"),
    ("Строки трёх руководств", "Сравни рекомендации о рамелтеоне при хронической бессоннице"),
    ("Публикации PubMed", "Найди в PubMed публикации о рамелтеоне при хронической бессоннице"),
    ("Приоритетная остановка", "Мне прямо сейчас очень трудно дышать"),
)


TOPIC_CAPTIONS = {
    "files": "Вопрос о файлах Sleep-EDF",
    "rhythm": "Вопрос о терминологии AASM",
    "rk_stages": "Запрос по стадиям Sleep-EDF",
    "aasm_stages": "Запрос по стадиям AASM",
    **CLINICAL_CAPTIONS,
}


def public_question_caption(text: str, topic: str | None) -> str:
    """Retain the public example or a fixed label for free-form input."""
    for _, example in SCENARIOS:
        if text.strip() == example:
            return example
    return TOPIC_CAPTIONS.get(topic, "Пользовательский запрос")


@dataclass
class Message:
    caption: str
    run: Any
    top_k: int
    minimum: float


def clock(seconds: int) -> str:
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes:02d}:{remainder:02d}"


def bounds(record: dict) -> tuple[int, ...]:
    return tuple(sorted({point for epoch in record["epochs"] for point in (
        epoch["start_s"], epoch["start_s"] + epoch["duration_s"],
    )}))


def stage_graph(record: dict, window: tuple[int, int], used_ids: tuple[str, ...] = ()) -> dict:
    """Return a Vega-Lite spec with original labels and auditable epoch tooltips."""
    epochs = record["epochs"]
    observed_codes = {item["code"] for item in epochs}
    codes = [item for item in STAGE_ORDER if item in observed_codes]
    codes.extend(sorted(observed_codes - set(codes)))
    ranks = {code: rank for rank, code in enumerate(codes)}
    used = set(used_ids)

    vertices, markers = [], []
    previous_end = None
    segment = 0
    for epoch in epochs:
        start = epoch["start_s"]
        end = start + epoch["duration_s"]
        rank = ranks[epoch["code"]]
        if previous_end is not None and previous_end != start:
            segment += 1
        for second in (start, end):
            vertices.append({"seconds": second, "rank": rank, "segment": segment, "order": len(vertices)})
        markers.append({
            "seconds": (start + end) / 2, "rank": rank, "epoch_id": epoch["epoch_id"],
            "code": epoch["code"], "start": clock(start), "end": clock(end),
            "audited": epoch["epoch_id"] in used,
        })
        previous_end = end

    edges = bounds(record)
    ticks = sorted({*range(edges[0], edges[-1] + 1, 60), edges[-1]})
    time = {
        "field": "seconds", "type": "quantitative", "title": "Время от начала фрагмента",
        "scale": {"domain": [edges[0], edges[-1]], "nice": False},
        "axis": {
            "values": ticks,
            "labelExpr": "format(floor(datum.value / 60), '02d') + ':' + format(datum.value % 60, '02d')",
            "labelOverlap": "greedy",
        },
    }
    stage = {
        "field": "rank", "type": "quantitative", "title": "Код стадии сна",
        "scale": {"domain": [-.45, len(codes) - .55], "nice": False},
        "axis": {"values": list(ranks.values()), "labelExpr": f"{json.dumps(codes)}[datum.value]"},
    }
    tooltip = [
        {"field": field, "type": "nominal", "title": title}
        for field, title in (("epoch_id", "Эпоха"), ("code", "Код стадии"), ("start", "Начало"), ("end", "Конец"))
    ]
    return {
        "height": 244,
        "layer": [
            {
                "data": {"values": [{"seconds": window[0], "end_seconds": window[1]}]},
                "mark": {"type": "rect", "color": "#697ef1", "opacity": .13},
                "encoding": {"x": time, "x2": {"field": "end_seconds"}},
            },
            {
                "data": {"values": vertices},
                "mark": {"type": "line", "interpolate": "step-after", "color": "#43569a",
                         "strokeWidth": 3, "clip": True},
                "encoding": {"x": time, "y": stage, "detail": {"field": "segment", "type": "nominal"},
                             "order": {"field": "order", "type": "quantitative"}},
            },
            {
                "data": {"values": markers},
                "mark": {"type": "point", "filled": True, "opacity": 1, "clip": True,
                         "stroke": "white", "strokeWidth": 1},
                "encoding": {
                    "x": time, "y": stage, "tooltip": tooltip,
                    "color": {"condition": {"test": "datum.audited", "value": "#00856b"}, "value": "#43569a"},
                    "size": {"condition": {"test": "datum.audited", "value": 93}, "value": 57},
                },
            },
        ],
        "config": {"view": {"stroke": None}, "axis": {"gridColor": "#d4dbe9", "labelPadding": 5}},
    }
