"""Summarize nsys and ncu captures of the engine.

    python benchmark/analyze_gpu.py nsys capture.sqlite
    python benchmark/analyze_gpu.py ncu kernels.csv

For nsys, everything is limited to the NVTX range "replay".
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

GAP_BUCKETS = ((0.01, "under 10 us"), (0.1, "10 to 100 us"), (1.0, "0.1 to 1 ms"),
               (10.0, "1 to 10 ms"), (float("inf"), "over 10 ms"))


def table_exists(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def flatten(ranges):
    """Turn nested ranges of one thread into disjoint (start, end, innermost name) segments."""
    segments, stack, cursor = [], [], 0

    def close_until(time):
        nonlocal cursor
        while stack and stack[-1][0] <= time:
            end, name = stack.pop()
            if end > cursor:
                segments.append((cursor, end, name))
                cursor = end

    for start, end, name in sorted(ranges, key=lambda r: (r[0], -r[1])):
        close_until(start)
        if stack and start > cursor:
            segments.append((cursor, start, stack[-1][1]))
        cursor = start
        stack.append((end, name))
    close_until(float("inf"))
    return segments


def analyze_nsys(path):
    db = sqlite3.connect(path)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    ranges = [(start, end, text if text is not None else strings.get(text_id, "?"), tid)
              for start, end, text, text_id, tid in db.execute(
                  "SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL")]
    replay = next((r for r in ranges if r[2] == "replay"), None)
    if replay is None:
        raise SystemExit("no NVTX range named replay; was the run traced with --trace=cuda,nvtx?")
    begin, finish, _, thread = replay
    inside = [(s, e, n) for s, e, n, tid in ranges if tid == thread and s >= begin and e <= finish]
    segments = flatten(inside)
    starts = [s for s, _, _ in segments]

    def phase_at(time):
        index = bisect_right(starts, time) - 1
        return segments[index][2] if index >= 0 and time < segments[index][1] else "outside"

    kernels, busy = defaultdict(list), []
    names = defaultdict(lambda: [0, 0])
    for start, end, correlation, short in db.execute(
            "SELECT start, end, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE start >= ? AND start <= ?", (begin, finish)):
        kernels[correlation].append(end - start)
        busy.append((start, min(end, finish)))
        entry = names[strings.get(short, str(short))]
        entry[0] += 1
        entry[1] += end - start
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table_exists(db, table):
            busy += [(s, min(e, finish)) for s, e in db.execute(
                f"SELECT start, end FROM {table} WHERE start >= ? AND start <= ?", (begin, finish))]
    busy = merge(busy)
    window = (finish - begin) / 1e6
    busy_ms = sum(e - s for s, e in busy) / 1e6

    phases = defaultdict(lambda: {"calls": 0, "self": 0, "launches": 0, "kernels": 0, "gpu": 0, "idle": 0})
    for _, _, name in inside:
        phases[name]["calls"] += 1
    for start, end, name in segments:
        phases[name]["self"] += end - start

    api = defaultdict(lambda: [0, 0])
    for start, end, correlation, name_id in db.execute(
            "SELECT start, end, correlationId, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE start >= ? AND start <= ?", (begin, finish)):
        call = strings.get(name_id, str(name_id)).split("_v")[0]
        api[call][0] += 1
        api[call][1] += end - start
        row = phases[phase_at(start)]
        if "Launch" in call:
            row["launches"] += 1
        row["kernels"] += len(kernels.get(correlation, ()))
        row["gpu"] += sum(kernels.get(correlation, ()))

    gaps = []
    previous = begin
    for start, end in busy + [[finish, finish]]:
        if start > previous:
            gaps.append((previous, start))
        previous = max(previous, end)
    buckets = {label: [0, 0] for _, label in GAP_BUCKETS}
    for start, end in gaps:
        length = (end - start) / 1e6
        label = next(label for limit, label in GAP_BUCKETS if length < limit)
        buckets[label][0] += 1
        buckets[label][1] += length
        index = max(bisect_right(starts, start) - 1, 0)
        while index < len(segments) and segments[index][0] < end:
            overlap = min(end, segments[index][1]) - max(start, segments[index][0])
            if overlap > 0:
                phases[segments[index][2]]["idle"] += overlap
            index += 1

    print(f"replay window {window:.0f} ms | GPU busy {busy_ms:.0f} ms ({busy_ms / window:.1%}) | "
          f"GPU idle {window - busy_ms:.0f} ms")

    print("\nWhat the host was doing, and what the GPU did for it")
    print(f"{'phase':38}{'calls':>7}{'host self':>11}{'GPU idle':>10}{'launches':>10}{'kernels':>9}{'GPU ms':>9}")
    for name, row in sorted(phases.items(), key=lambda item: -item[1]["idle"]):
        print(f"{name:38}{row['calls']:7d}{row['self'] / 1e6:11.1f}{row['idle'] / 1e6:10.1f}"
              f"{row['launches']:10d}{row['kernels']:9d}{row['gpu'] / 1e6:9.1f}")

    print("\nGPU idle gaps by length")
    for label, (count, total) in buckets.items():
        print(f"{label:16}{count:8d} gaps{total:10.1f} ms")

    print("\nTop kernels by GPU time")
    print(f"{'kernel':60}{'count':>8}{'total ms':>10}{'avg us':>9}")
    for name, (count, total) in sorted(names.items(), key=lambda item: -item[1][1])[:15]:
        print(f"{name[:59]:60}{count:8d}{total / 1e6:10.1f}{total / count / 1e3:9.1f}")

    print("\nCUDA API calls by host time")
    for name, (count, total) in sorted(api.items(), key=lambda item: -item[1][1])[:10]:
        print(f"{name:40}{count:8d}{total / 1e6:10.1f} ms")


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return 0.0


def analyze_ncu(path):
    lines = [line for line in Path(path).read_text().splitlines() if line.startswith('"')]
    rows = list(csv.reader(lines))
    if len(rows) < 3:
        raise SystemExit(f"{path}: no kernel rows; ncu may have failed or matched no kernels")
    header, units, data = rows[0], rows[1], rows[2:]

    def column(fragment):
        return next((i for i, name in enumerate(header) if fragment in name), None)

    kernel = column("Kernel Name")
    duration = column("gpu__time_duration")
    sm = column("sm__throughput")
    dram = next((i for i, name in enumerate(header) if "dram" in name and "throughput" in name), None)
    if kernel is None or duration is None:
        raise SystemExit(f"{path}: expected columns are missing, found {header[:12]}")
    scale = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}.get(
        units[duration], 1.0)

    groups = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for row in data:
        entry = groups[row[kernel].split("(")[0][-60:]]
        time = number(row[duration]) * scale
        entry[0] += 1
        entry[1] += time
        entry[2] += time * (number(row[sm]) if sm is not None else 0.0)
        entry[3] += time * (number(row[dram]) if dram is not None else 0.0)
    total = sum(entry[1] for entry in groups.values())
    print(f"{len(data)} kernel launches, {total / 1e3:.2f} ms of kernel time")
    print(f"{'kernel':60}{'count':>7}{'share':>7}{'SM %':>7}{'DRAM %':>8}")
    for name, (count, time, sm_sum, dram_sum) in sorted(groups.items(), key=lambda item: -item[1][1])[:15]:
        weight = time or 1.0
        print(f"{name:60}{count:7d}{time / total:7.1%}{sm_sum / weight:7.1f}{dram_sum / weight:8.1f}")
    print("SM % and DRAM % are shares of peak throughput, weighted by kernel time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("nsys", "ncu"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if not args.path.is_file():
        raise SystemExit(f"{args.path}: file not found")
    (analyze_nsys if args.kind == "nsys" else analyze_ncu)(args.path)


if __name__ == "__main__":
    main()