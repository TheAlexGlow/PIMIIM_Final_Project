"""Canonical MCP input and result schemas shared by the client and the server."""

from .clinical import CAPTIONS

SUMMARY = "calculate_hypnogram_summary"
LOOKUP = "lookup_stage_code"
CONTINUITY = "calculate_sleep_continuity"
TRANSITIONS = "count_stage_transitions"
COMPARE = "compare_insomnia_guidelines"
PUBMED = "search_pubmed_evidence"
CORE_TOOLS = (SUMMARY, LOOKUP)
WINDOW_TOOLS = (SUMMARY, CONTINUITY, TRANSITIONS)
SUMMARY_VERSION = "sleep-duration-v1"
MAX_SECONDS = 86_400


def object_schema(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else list(required),
        "additionalProperties": False,
    }


STRING = {"type": "string", "minLength": 1}
SECOND = {"type": "integer", "minimum": 0, "maximum": MAX_SECONDS}
FRACTION = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
NULLABLE_STRING = {"type": ["string", "null"], "minLength": 1}
IDENTIFIER = {"type": "string", "pattern": r"^[a-z][a-z0-9_-]{0,62}(?![\s\S])"}
CODE = {"type": "string", "pattern": r"^[A-Za-z0-9?]{1,8}(?![\s\S])"}
STRINGS = {"type": "array", "items": STRING, "uniqueItems": True}

WINDOW = {"record_id": IDENTIFIER, "start_s": SECOND, "end_s": SECOND}
TOPIC = {"enum": list(CAPTIONS)}
LIMIT = {"type": "integer", "minimum": 1, "maximum": 5}

TOOL_SCHEMAS = {
    **{tool: object_schema(WINDOW) for tool in WINDOW_TOOLS},
    LOOKUP: object_schema({"scheme": IDENTIFIER, "code": CODE}),
    COMPARE: object_schema({"topic": TOPIC}),
    PUBMED: object_schema({"topic": TOPIC, "limit": LIMIT}),
}

PROVENANCE_REQUIRED = {
    "kind": {"enum": ["synthetic", "public_annotation", "source_table", "local", "external_catalog"]},
    "source_id": STRING,
    "url": NULLABLE_STRING,
    "reference": STRING,
}
PROVENANCE = object_schema({
    **PROVENANCE_REQUIRED,
    "license": STRING,
    "source_file": STRING,
    "source_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
    "source_window_start_s": SECOND,
    "source_window_end_s": SECOND,
    "method": STRING,
}, PROVENANCE_REQUIRED)

QUALITY_ROW = {
    "code": CODE,
    "name": STRING,
    "category": {"enum": ["movement", "unscored", "unknown_code"]},
    "duration_s": SECOND,
    "epoch_ids": STRINGS,
}
STAGE_ROW = {
    **QUALITY_ROW,
    "category": {"enum": ["wake", "sleep"]},
    "fraction_of_sleep": FRACTION,
}
SUMMARY_VALUE = object_schema({
    "record_id": IDENTIFIER,
    "scheme": IDENTIFIER,
    "start_s": SECOND,
    "end_s": SECOND,
    "window_s": SECOND,
    "sleep_s": SECOND,
    "rem_s": SECOND,
    "rem_fraction": FRACTION,
    "denominator_s": SECOND,
    "epoch_ids": STRINGS,
    "stages": {"type": "array", "items": object_schema(STAGE_ROW)},
    "quality": {"type": "array", "items": object_schema(QUALITY_ROW)},
    "gaps_s": SECOND,
})
ERROR_VALUE = object_schema({"error_code": IDENTIFIER, "message": STRING})


def lookup_value(status):
    field = STRING if status == "ok" else {"type": "null"}
    return object_schema({
        "scheme": IDENTIFIER,
        "code": CODE,
        "name": field,
        "status": {"const": status},
        "version": STRING,
        "row_id": field,
        "citation": STRING,
    })


def result_schema(tool, outcomes):
    # MCP requires the root of outputSchema to be an object. Each branch adds
    # the constraints that tie the status to its corresponding value shape.
    result = object_schema({
        "tool": {"const": tool},
        "status": {"enum": [*outcomes, "error"]},
        "value": {"type": "object"},
        "version": STRING,
        "provenance": PROVENANCE,
        "chunk_ids": STRINGS,
    })
    result["oneOf"] = [
        {"properties": {"status": {"const": status}, "value": schema}}
        for status, schema in {**outcomes, "error": ERROR_VALUE}.items()
    ]
    return result


NULLABLE_SECONDS = {"type": ["integer", "null"], "minimum": 0, "maximum": MAX_SECONDS}
CONTINUITY_VALUE = object_schema({
    **WINDOW, "scheme": IDENTIFIER, "sleep_s": SECOND, "sleep_latency_s": NULLABLE_SECONDS,
    "wake_after_sleep_onset_s": NULLABLE_SECONDS, "sleep_fraction_of_window": FRACTION,
    "unknown_s": SECOND,
})
COUNT = {"type": "integer", "minimum": 0}
TRANSITION_ROW = object_schema({"from_code": CODE, "to_code": CODE, "count": {"type": "integer", "minimum": 1}})
TRANSITIONS_VALUE = object_schema({
    **WINDOW, "scheme": IDENTIFIER, "count": COUNT, "observed_boundaries": COUNT,
    "excluded_boundaries": COUNT, "rows": {"type": "array", "items": TRANSITION_ROW},
})
GUIDELINE_ROW = object_schema({
    key: STRING for key in ("chunk_id", "source_id", "version", "section", "scope", "strength", "text", "url")
})
COMPARE_VALUE = object_schema({"topic": TOPIC, "rows": {"type": "array", "items": GUIDELINE_ROW}})
ARTICLE = object_schema({
    "pmid": {"type": "string", "pattern": r"^[1-9][0-9]{0,8}(?![\s\S])"},
    "title": {"type": "string", "minLength": 1, "maxLength": 500},
    "year": {"type": ["string", "null"], "pattern": r"^[0-9]{4}(?![\s\S])"},
    "url": {"type": "string", "pattern": r"^https://pubmed\.ncbi\.nlm\.nih\.gov/[1-9][0-9]{0,8}/(?![\s\S])"},
})
PUBMED_VALUE = object_schema({
    "topic": TOPIC, "limit": LIMIT, "articles": {"type": "array", "maxItems": 5, "items": ARTICLE},
})


RESULT_SCHEMAS = {
    SUMMARY: result_schema(SUMMARY, {"ok": SUMMARY_VALUE}),
    CONTINUITY: result_schema(CONTINUITY, {"ok": CONTINUITY_VALUE}),
    TRANSITIONS: result_schema(TRANSITIONS, {"ok": TRANSITIONS_VALUE}),
    COMPARE: result_schema(COMPARE, {status: COMPARE_VALUE for status in ("ok", "not_found")}),
    PUBMED: result_schema(PUBMED, {status: PUBMED_VALUE for status in ("ok", "not_found", "unavailable")}),
    LOOKUP: result_schema(LOOKUP, {status: lookup_value(status) for status in ("ok", "not_found")}),
}


def validate_arguments(name, args):
    if name not in TOOL_SCHEMAS:
        raise ValueError("Неизвестный MCP-инструмент.")
    if name in WINDOW_TOOLS and isinstance(args, dict):
        bounds = (args[key] for key in ("start_s", "end_s") if key in args)
        if any(type(bound) is not int for bound in bounds):
            raise ValueError("Границы окна должны быть целыми секундами.")
    _validate(TOOL_SCHEMAS[name], args, "Аргументы MCP не соответствуют схеме.")


def validate_result(name, result):
    if name not in RESULT_SCHEMAS:
        raise ValueError("Неизвестный MCP-инструмент.")
    _validate(RESULT_SCHEMAS[name], result, "Результат MCP не соответствует схеме.")


def _validate(schema, value, message):
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError

    try:
        Draft202012Validator(schema).validate(value)
    except ValidationError:
        raise ValueError(message) from None
