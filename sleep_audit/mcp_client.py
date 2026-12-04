"""MCP stdio client for the approved project tools."""

import asyncio
import os
import sys
from datetime import timedelta
from pathlib import Path

from .tool_contract import CORE_TOOLS, RESULT_SCHEMAS, TOOL_SCHEMAS, validate_arguments, validate_result
from .uploads import record_snapshot_environment


PROJECT_DIR = Path(__file__).resolve().parents[1]
TIMEOUT_S = 12


class MCPError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def call_tool(name: str, arguments: dict, *, uploaded_record: dict | None = None) -> dict:
    validate_arguments(name, arguments)
    return asyncio.run(call_tool_async(name, arguments, uploaded_record=uploaded_record))


async def call_tool_async(name: str, arguments: dict, *, uploaded_record: dict | None = None) -> dict:
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    validate_arguments(name, arguments)
    core = name in CORE_TOOLS
    try:
        with record_snapshot_environment(uploaded_record) as environment:
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "sleep_audit.mcp_server", *(["--core"] if core else [])],
                cwd=PROJECT_DIR,
                env={"PYTHONUTF8": "1", "PYTHONPATH": os.environ.get("PYTHONPATH", ""), **environment},
            )
            # The SDK closes stdin and waits for or terminates the child on exit.
            with anyio.fail_after(TIMEOUT_S), open(os.devnull, "w", encoding="utf-8") as stderr:
                async with stdio_client(server, errlog=stderr) as (read, write):
                    async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=TIMEOUT_S)) as session:
                        await session.initialize()
                        catalog = await session.list_tools()
                        _check_catalog(catalog, CORE_TOOLS if core else TOOL_SCHEMAS)
                        result = await session.call_tool(name, arguments=arguments)
        if result.isError or result.structuredContent is None:
            raise MCPError("server_error", "Сервер MCP отклонил вызов.")
        try:
            validate_result(name, result.structuredContent)
        except ValueError:
            raise MCPError("invalid_mcp_result", "Структура результата MCP отличается от реестра.") from None
        return result.structuredContent
    except TimeoutError:
        raise MCPError("mcp_timeout", "Истекло время ожидания локального MCP-сервера.") from None
    except MCPError:
        raise
    except Exception:
        raise MCPError("transport_error", "Не удалось выполнить локальный MCP-сеанс через stdio.") from None


def _check_catalog(catalog, names=TOOL_SCHEMAS):
    declarations = {entry.name: (entry.inputSchema, entry.outputSchema) for entry in catalog.tools}
    expected = {name: (TOOL_SCHEMAS[name], RESULT_SCHEMAS[name]) for name in names}
    if catalog.nextCursor or len(catalog.tools) != len(expected) or declarations != expected:
        raise MCPError("catalog_mismatch", "Схемы локального MCP-сервера отличаются от реестра.")
