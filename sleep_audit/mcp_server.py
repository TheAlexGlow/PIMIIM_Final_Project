"""Official Python SDK server entry point for the approved stdio tools."""

import argparse
import asyncio

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .guideline_tools import compare_insomnia_guidelines, search_pubmed_evidence
from .records import (
    calculate_hypnogram_summary, calculate_sleep_continuity, count_stage_transitions, lookup_stage_code,
)
from .tool_contract import (
    COMPARE, CONTINUITY, CORE_TOOLS, LOOKUP, PUBMED, RESULT_SCHEMAS, SUMMARY, TOOL_SCHEMAS, TRANSITIONS,
    validate_arguments,
)


DESCRIPTIONS = {
    SUMMARY: "Сводка размеченных эпох утверждённой учебной записи в окне [start_s, end_s).",
    LOOKUP: "Поиск точного кода стадии в указанной учебной схеме разметки.",
    CONTINUITY: "Время до первой эпохи сна, бодрствование внутри сна и доля сна в выбранном окне.",
    TRANSITIONS: "Число переходов между смежными известными стадиями в выбранном окне.",
    COMPARE: "Точные строки клинических руководств из проверенного локального корпуса.",
    PUBMED: "Поиск библиографических записей PubMed по утверждённой теме для ручной проверки.",
}
HANDLERS = {
    SUMMARY: calculate_hypnogram_summary, LOOKUP: lookup_stage_code,
    CONTINUITY: calculate_sleep_continuity, TRANSITIONS: count_stage_transitions,
    COMPARE: compare_insomnia_guidelines, PUBMED: search_pubmed_evidence,
}


def create_server(*, core: bool = False) -> Server:
    server = Server("pimiim-sleep-audit", version="1.1.0")
    tools = CORE_TOOLS if core else tuple(TOOL_SCHEMAS)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=name,
                description=DESCRIPTIONS[name],
                inputSchema=TOOL_SCHEMAS[name],
                outputSchema=RESULT_SCHEMAS[name],
                annotations=types.ToolAnnotations(
                    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=name == PUBMED,
                ),
            )
            for name in tools
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict):
        try:
            if name not in tools:
                raise ValueError("Инструмент отсутствует в текущем профиле MCP.")
            validate_arguments(name, arguments)
        except ValueError as exc:
            return types.CallToolResult(
                isError=True, content=[types.TextContent(type="text", text=str(exc))],
            )
        if name == PUBMED:
            return await asyncio.to_thread(HANDLERS[name], **arguments)
        return HANDLERS[name](**arguments)

    return server


async def serve(*, core: bool = False):
    server = create_server(core=core)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", action="store_true", help="Опубликовать только два инструмента итоговой работы.")
    asyncio.run(serve(core=parser.parse_args().core))
