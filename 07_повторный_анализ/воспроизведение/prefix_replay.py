"""Partial re-execution check: replay the first N steps of saved runs with the current code.

Compares the sequence of logged events (step, type) with the historical event logs of the main systems.
Agreement over the replayed prefix supports, but does not prove, that the current code reproduces the series.
Usage: python prefix_replay.py [steps] [all]  (all: every saved version, not only the four compared systems)
"""
from __future__ import annotations

import gzip
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from paths import CHECKS, CODE, DATA, EVENT_FILES, use_simulation_code
use_simulation_code()
import benchmark_frogs as bf  # noqa: E402

SERIES_ANN_SNN = EVENT_FILES["ann_snn_baseline"]
SERIES_BIO = EVENT_FILES["bio_compare_family"]
SERIES_SATED = EVENT_FILES["ann_homeostasis_chronology"]
MAIN_LOGS = {"ANN": SERIES_ANN_SNN, "SNN": SERIES_ANN_SNN, "BIO_DUAL_FAST_COMPARE": SERIES_BIO, "ANN_SOFT_SATED_V3_1": SERIES_SATED}
ALL_LOGS = dict(MAIN_LOGS)
ALL_LOGS.update({"ANN_FROZEN": SERIES_ANN_SNN, "SNN_FROZEN": SERIES_ANN_SNN,
                 "BIO_COMPARE": SERIES_BIO, "BIO_DUAL_COMPARE": SERIES_BIO, "BIO_FAST_COMPARE": SERIES_BIO,
                 "ANN_SOFT_SATED_V2": SERIES_SATED, "ANN_FROZEN_SOFT_SATED_V2": SERIES_SATED, "ANN_SOFT_SATED_V3": SERIES_SATED,
                 "ANN_FROZEN_SOFT_SATED_V3": SERIES_SATED, "ANN_FROZEN_SOFT_SATED_V3_1": SERIES_SATED})
LOGS = MAIN_LOGS
CASES = [(seed, rep) for seed in (0, 5, 9) for rep in (0, 4)]


def historical(logs, steps):
    """Events of the selected cases from each series log, read once per series."""
    wanted = {(str(s), str(r)) for s, r in CASES}
    result = defaultdict(list)
    for series in sorted(set(logs.values())):
        archs = {a for a, s in logs.items() if s == series}
        with gzip.open(series, "rt", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["arch"] in archs and (row["spawn_seed"], row["repeat"]) in wanted and int(row["step"]) <= steps:
                    result[(row["arch"], row["mode"], int(row["spawn_seed"]), int(row["repeat"]))].append((int(row["step"]), row["event_type"]))
    return result


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    every = len(sys.argv) > 2 and sys.argv[2] == "all"
    logs = ALL_LOGS if every else MAIN_LOGS
    old = historical(logs, steps)
    report = []
    for arch in logs:
        for mode in ("adult", "developmental"):
            for seed, rep in CASES:
                task = bf.BenchmarkTask(arch, mode, seed, rep, steps, 500, 10)
                new = [(int(e["step"]), e["event_type"]) for e in bf.run_single_task(task)["events"]]
                ref = old[(arch, mode, seed, rep)]
                first_diff = next((i for i, (a, b) in enumerate(zip(ref, new)) if a != b), None)
                if first_diff is None and len(ref) != len(new):
                    first_diff = min(len(ref), len(new))
                report.append({"arch": arch, "mode": mode, "spawn_seed": seed, "repeat": rep, "steps": steps,
                               "historical_events": len(ref), "replayed_events": len(new),
                               "identical": first_diff is None,
                               "first_divergence_step": None if first_diff is None else
                               (ref[first_diff][0] if first_diff < len(ref) else new[first_diff][0])})
                print(json.dumps(report[-1]), flush=True)
    target = CHECKS / ("повтор_начальных_участков_все_версии.json" if every else "повтор_начальных_участков.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
