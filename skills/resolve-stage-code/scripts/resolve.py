"""Resolve the scheme only. The MCP tool owns the code table."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sleep_audit.records import SCHEMES


def resolve(arguments: dict) -> dict:
    schemes = set(arguments["schemes"])
    if not schemes:
        return {"error": "scheme_required"}
    if len(schemes) != 1:
        return {"error": "ambiguous_scheme"}
    scheme = schemes.pop()
    if scheme not in SCHEMES:
        return {"error": "unknown_scheme"}
    return {"scheme": scheme, "code": arguments["code"].strip().upper()}


if __name__ == "__main__":
    print(json.dumps(resolve(json.load(sys.stdin))))
