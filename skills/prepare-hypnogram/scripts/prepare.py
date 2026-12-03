"""Verify aligned, uninterrupted coverage and exchange JSON on stdin/stdout."""

import json
import sys
from pathlib import Path

# The runner uses isolated Python. Import the app from this script's fixed repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sleep_audit.records import RecordError, load_record


def prepare(arguments: dict) -> dict:
    start = arguments["start_s"]
    end = arguments["end_s"]
    if start >= end:
        return {"error": "empty_window"}
    try:
        # The shared loader validates the scheme, units, epoch IDs, ranges and overlaps.
        record = load_record(arguments["record_id"])
    except RecordError as exc:
        return {"error": exc.code}

    intervals = [(epoch["start_s"], epoch["start_s"] + epoch["duration_s"])
                 for epoch in record["epochs"]]
    if start < intervals[0][0] or end > intervals[-1][1]:
        return {"error": "window_outside_record"}
    boundaries = {boundary for pair in intervals for boundary in pair}
    if start not in boundaries or end not in boundaries:
        return {"error": "misaligned_window"}

    next_start = start
    for epoch_start, epoch_end in intervals:
        if start <= epoch_start < end:
            if epoch_start != next_start:
                return {"error": "gap"}
            next_start = epoch_end
    if next_start != end:
        return {"error": "gap"}
    return arguments


if __name__ == "__main__":
    print(json.dumps(prepare(json.load(sys.stdin))))
