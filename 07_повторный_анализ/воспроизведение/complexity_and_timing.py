"""Standardised timing and static complexity of the four compared controllers (2026-10-28).

Runs short headless simulations through the same construction path as benchmark_frogs.py.
Behavioural results of the article are NOT produced here; only cost and size measurements.
Usage: python complexity_and_timing.py [steps] [repeats]
"""
from __future__ import annotations

import ast
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paths import CHECKS, CODE, DATA, EVENT_FILES, use_simulation_code
use_simulation_code()

import benchmark_frogs as bf  # noqa: E402

ARCHS = ["ANN", "ANN_SOFT_SATED_V3_1", "SNN", "BIO_DUAL_FAST_COMPARE"]
SOURCES = {
    "ANN": ["frog_lib_ann/agent.py"],
    "ANN_SOFT_SATED_V3_1": ["frog_lib_ann_soft_sated_v3_1/agent.py"],
    "SNN": ["frog_lib_snn/agent.py"],
    "BIO_DUAL_FAST_COMPARE": ["Frog_predator_neuro_dual_fast_compare/brain.py",
                              "Frog_predator_neuro_dual_fast_compare/simulation.py::BioFrogPredatorAgent",
                              "Frog_predator_neuro_dual_fast/config.py",
                              "Frog_predator_neuro_dual_fast/architecture",
                              "Frog_predator_neuro_dual_fast/core",
                              "Frog_predator_neuro_dual_fast/plasticity",
                              "Frog_predator_neuro_dual_fast/metabolism"],
}


def hardware():
    def ps(cmd):
        try:
            return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                                  text=True, timeout=60).stdout.strip()
        except Exception as exc:  # pragma: no cover - informational only
            return f"unavailable: {exc}"
    import pymunk
    return {
        "cpu": ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"),
        "cores_logical": os.cpu_count(),
        "cores_physical": ps("(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"),
        "ram_gb": ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"),
        "os": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "pymunk": pymunk.version,
        "torch_available": bf.torch is not None if hasattr(bf, "torch") else False,
        "process": "single process, one run at a time, headless, no logging of metrics",
    }


def numeric_literals(arch):
    """Numeric literals other than 0 and 1 in controller sources: a proxy for hand-set coefficients."""
    files = []
    for item in SOURCES[arch]:
        item, _, cls = item.partition("::")
        path = CODE / item
        files += [(p, None) for p in sorted(path.rglob("*.py"))] if path.is_dir() else [(path, cls or None)]
    total = 0
    for path, cls in files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        if cls:  # only the agent class of a file that also defines the environment
            tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                    and not isinstance(node.value, bool) and node.value not in (0, 1):
                total += 1
    return {"files": len(files), "numeric_literals_not_0_1": total}


def controller_root(agent, arch):
    return agent.brain if hasattr(agent, "brain") else agent


def count_state(obj, seen=None, depth=0):
    """Count numeric scalars held by an object graph (arrays by element)."""
    seen = set() if seen is None else seen
    # Numbers are counted per reference: equal Python numbers may share one object.
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return 1
    if id(obj) in seen or depth > 12:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.size) if obj.dtype.kind in "fiu" else 0
    if isinstance(obj, dict):
        return sum(count_state(v, seen, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set)) or type(obj).__name__ == "deque":
        return sum(count_state(v, seen, depth + 1) for v in obj)
    module = type(obj).__module__ or ""
    if module.startswith(("pymunk", "pygame", "random", "builtins", "numpy")):
        return 0
    if hasattr(obj, "__dict__"):
        return sum(count_state(v, seen, depth + 1) for v in vars(obj).values())
    if hasattr(obj, "__slots__"):
        return sum(count_state(getattr(obj, s, None), seen, depth + 1) for s in obj.__slots__)
    return 0


def build(arch, seed=0):
    model_seed = bf.stable_seed("model", bf.architecture_family(arch))
    random.seed(seed)
    bf.configure_numpy_and_torch(model_seed)
    sim = bf.instantiate_simulation(arch, bf.MODES["adult"], model_seed)
    bf.patch_spawn_stream(sim, random.getstate())
    runtime_seed = bf.stable_seed("runtime", arch, "adult", seed, 0)
    random.seed(runtime_seed)
    bf.configure_numpy_and_torch(runtime_seed)
    return sim, bf.primary_agent(sim, arch)


def timed_run(arch, steps, seed):
    sim, agent = build(arch, seed)
    original = agent.update
    spent = [0.0]

    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            spent[0] += time.perf_counter() - t0

    agent.update = wrapped
    t0 = time.perf_counter()
    for _ in range(steps):
        bf.step_simulation(sim, arch)
    total = time.perf_counter() - t0
    return {"steps": steps, "seed": seed, "total_ms_per_step": total * 1000 / steps,
            "agent_ms_per_step": spent[0] * 1000 / steps,
            "environment_ms_per_step": (total - spent[0]) * 1000 / steps,
            "energy_end": float(getattr(agent, "energy", float("nan")))}


def calls_per_step(arch, steps=300):
    """Python function calls (incl. C functions) made inside agent.update per environment step."""
    sim, agent = build(arch, 0)
    original = agent.update
    counter = {"n": 0, "inside": False}

    def prof(frame, event, arg):
        if counter["inside"] and event in ("call", "c_call"):
            counter["n"] += 1

    def wrapped(*args, **kwargs):
        counter["inside"] = True
        sys.setprofile(prof)
        try:
            return original(*args, **kwargs)
        finally:
            sys.setprofile(None)
            counter["inside"] = False

    agent.update = wrapped
    for _ in range(50):  # warm-up outside the count
        bf.step_simulation(sim, arch)
    counter["n"] = 0
    for _ in range(steps):
        bf.step_simulation(sim, arch)
    return counter["n"] / steps


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    result = {"hardware": hardware(), "steps": steps, "repeats": repeats, "systems": {}}
    for arch in ARCHS:
        sim, agent = build(arch, 0)
        row = {"state_numbers_controller": count_state(controller_root(agent, arch)),
               "state_numbers_agent_total": count_state(agent),
               **numeric_literals(arch)}
        bf.step_simulation(sim, arch)  # warm-up imports and caches
        row["runs"] = [timed_run(arch, steps, seed) for seed in range(repeats)]
        for key in ["total_ms_per_step", "agent_ms_per_step", "environment_ms_per_step"]:
            values = [r[key] for r in row["runs"]]
            row[key + "_mean"] = float(np.mean(values))
            row[key + "_min"] = float(np.min(values))
            row[key + "_max"] = float(np.max(values))
        row["calls_per_step_in_agent_update"] = calls_per_step(arch)
        result["systems"][arch] = row
        print(arch, json.dumps({k: v for k, v in row.items() if k != "runs"}, ensure_ascii=False), flush=True)
    target = CHECKS / "замер_времени_и_сложности.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["hardware"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
