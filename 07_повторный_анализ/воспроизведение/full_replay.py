"""Full re-execution of selected saved runs (100000 steps) with the current code.

Compares the final counters with the historical run metrics. Selected runs only; not the whole series.
Usage: python full_replay.py [others]
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

from paths import CHECKS, CODE, DATA, EVENT_FILES, use_simulation_code
use_simulation_code()
import benchmark_frogs as bf  # noqa: E402

ARCHS = ["ANN", "ANN_SOFT_SATED_V3_1", "SNN", "BIO_DUAL_FAST_COMPARE"]
CASES = [("adult", 0, 0), ("developmental", 7, 3)]
# The remaining ten saved versions, one full run each (used with the "others" argument).
OTHER_ARCHS = ["ANN_FROZEN", "SNN_FROZEN", "BIO_COMPARE", "BIO_DUAL_COMPARE", "BIO_FAST_COMPARE", "ANN_SOFT_SATED_V2",
               "ANN_FROZEN_SOFT_SATED_V2", "ANN_SOFT_SATED_V3", "ANN_FROZEN_SOFT_SATED_V3", "ANN_FROZEN_SOFT_SATED_V3_1"]
OTHER_CASES = [("adult", 3, 2)]
FIELDS = ["catches", "strike_attempts", "time_to_first_catch_s", "energy_final", "catch_rate_per_minute"]


def saved():
    with (DATA / "метрики_по_прогонам.csv").open(encoding="utf-8-sig") as h:
        return {(r["arch"], r["mode"], int(r["spawn_seed"]), int(r["repeat"])): r for r in csv.DictReader(h)}


def main():
    ref = saved()
    others = len(sys.argv) > 1 and sys.argv[1] == "others"
    archs, cases = (OTHER_ARCHS, OTHER_CASES) if others else (ARCHS, CASES)
    name = "полное_повторное_исполнение_прочие_версии.json" if others else "полное_повторное_исполнение.json"
    report = []
    for arch in archs:
        for mode, seed, rep in cases:
            metrics = bf.run_single_task(bf.BenchmarkTask(arch, mode, seed, rep, 100_000, 500, 10))["metrics"]
            old = ref[(arch, mode, seed, rep)]
            row = {"arch": arch, "mode": mode, "spawn_seed": seed, "repeat": rep}
            same = True
            for f in FIELDS:
                new_v, old_v = metrics[f], float(old[f]) if old[f] not in ("", "None") else None
                row[f + "_saved"], row[f + "_replayed"] = old_v, new_v
                same &= (old_v is None and new_v is None) or (old_v is not None and new_v is not None and abs(float(new_v) - old_v) < 1e-6)
            row["identical"] = bool(same)
            report.append(row)
            print(json.dumps(row), flush=True)
            (CHECKS / name).write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
