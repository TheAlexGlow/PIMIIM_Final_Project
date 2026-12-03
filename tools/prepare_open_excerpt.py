"""Reproduce the project's approved public annotation window from Sleep-EDF."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


DATASET = "https://physionet.org/content/sleep-edfx/1.0.0/"
FILE = "sleep-cassette/SC4001EC-Hypnogram.edf"
URL = f"https://physionet.org/files/sleep-edfx/1.0.0/{FILE}"
SOURCE_SIZE = 4620
SOURCE_SHA256 = "a4cf67694ade1b52a0ddd06d5817fd45d2d3e8bac5302f640f3e9cfbbf12a996"
START_S = 30570
END_S = 31170
EPOCH_S = 30
TARGET = Path(__file__).resolve().parents[1] / "data" / "records" / "sleep-edf-open.json"


def extract(raw: bytes) -> dict:
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Исходный EDF отличается от файла в PhysioNet SHA256SUMS.txt.")
    header_size = int(raw[184:192])
    epochs = []
    # The pinned file contains annotation TALs in one EDF+ data record.
    for tal in raw[header_size:].split(b"\x00"):
        timing, *descriptions = tal.split(b"\x14")
        if not descriptions or not descriptions[0].startswith(b"Sleep stage "):
            continue
        start, duration = map(int, timing.split(b"\x15"))
        code = descriptions[0].decode("ascii").removeprefix("Sleep stage ")
        first = max(START_S, start)
        last = min(END_S, start + duration)
        if first >= last:
            continue
        if first % EPOCH_S or last % EPOCH_S:
            raise ValueError("Границы фрагмента должны лежать на исходной сетке эпох.")
        for current in range(first, last, EPOCH_S):
            relative = current - START_S
            epochs.append({
                "epoch_id": f"open-{relative // EPOCH_S + 1:03}",
                "start_s": relative,
                "duration_s": EPOCH_S,
                "code": code,
            })
    if [epoch["start_s"] for epoch in epochs] != list(range(0, END_S - START_S, EPOCH_S)):
        raise ValueError("Фрагмент не образует непрерывную последовательность исходных эпох.")
    return {
        "record_id": "sleep-edf-open",
        "scheme": "sleep_edf_rk",
        "title": "Sleep-EDF · открытый фрагмент · 10 минут",
        "unit": "s",
        "provenance": {
            "kind": "public_annotation",
            "source_id": "physionet",
            "url": DATASET,
            "reference": "Kemp et al. Sleep-EDF Database Expanded 1.0.0. PhysioNet, DOI 10.13026/C2X676.",
            "license": "ODC-By 1.0 (https://opendatacommons.org/licenses/by/1-0/)",
            "source_file": FILE,
            "source_sha256": SOURCE_SHA256,
            "source_window_start_s": START_S,
            "source_window_end_s": END_S,
            "method": "Аннотации разбиты на эпохи 30 секунд. Начало отсчёта перенесено к краю фрагмента.",
        },
        "epochs": epochs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Локальная копия утверждённого файла EDF.")
    parser.add_argument("--check", action="store_true", help="Сверить результат с сохранённой записью.")
    args = parser.parse_args()
    if args.input:
        raw = args.input.read_bytes()
    else:
        with urlopen(URL, timeout=15) as response:
            raw = response.read(SOURCE_SIZE + 1)
    record = extract(raw)
    if args.check:
        if record != json.loads(TARGET.read_text(encoding="utf-8")):
            raise SystemExit("Локальная запись отличается от извлечённых аннотаций.")
    else:
        with TARGET.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(record, output, ensure_ascii=False, indent=2)
            output.write("\n")
    print(f"{record['record_id']}: {len(record['epochs'])} epochs, source SHA-256 {SOURCE_SHA256}")


if __name__ == "__main__":
    main()
