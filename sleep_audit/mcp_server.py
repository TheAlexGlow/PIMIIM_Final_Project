"""Official Python SDK server entry point for the approved stdio tools."""

import asyncio

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .records import calculate_hypnogram_summary, lookup_stage_code
from .tool_contract import LOOKUP, RESULT_SCHEMAS, SUMMARY, TOOL_SCHEMAS, validate_arguments


DESCRIPTIONS = {
    SUMMARY: "Сводка размеченных эпох утверждённой учебной записи в окне [start_s, end_s).",
    LOOKUP: "Поиск точного кода стадии в указанной учебной схеме разметки.",
}
HANDLERS = {SUMMARY: calculate_hypnogram_summary, LOOKUP: lookup_stage_code}


def create_server() -> Server:
    server = Server("pimiim-sleep-audit", version="1.0.0")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        annotations = types.ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False,
        )
        return [
            types.Tool(
                name=name,
                description=DESCRIPTIONS[name],
                inputSchema=input_schema,
                outputSchema=RESULT_SCHEMAS[name],
                annotations=annotations,
            )
            for name, input_schema in TOOL_SCHEMAS.items()
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict):
        try:
            validate_arguments(name, arguments)
        except ValueError as exc:
            return types.CallToolResult(
                isError=True, content=[types.TextContent(type="text", text=str(exc))],
            )
        return HANDLERS[name](**arguments)

    return server


async def serve():
    server = create_server()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(serve())
