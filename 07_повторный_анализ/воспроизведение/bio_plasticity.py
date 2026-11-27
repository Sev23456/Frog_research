"""Which quantities of the biomorphic system change with experience and how long they keep it (2026-11-01).

Runs BIO_DUAL_FAST_COMPARE for the full 100 000 steps in both modes, ten start scenarios, repeat 0,
and tracks every adaptive quantity of the controller:
  * 280 recurrent synapses of spatial memory (STDP, short-term plasticity, decay 0.989 per step);
  * 108 synapses of the orienting layer (structural plasticity; not used in the column output);
  * 433 neuron thresholds (baseline + fast activity trace; homeostatic rules of the plasticity manager);
  * 70 food associations of place cells (reward-modulated, decay 0.999 per step);
  * maturation variables and the juvenile flag (developmental mode).
Output: проверки/пластичность_БМС.json. Requires requirements_моделирование.txt; about 10 minutes with 7 workers.
Usage: python bio_plasticity.py [workers]; then python bio_plasticity.py thresholds
(adds a comparison of trajectories with the threshold plasticity rules disabled);
python bio_plasticity.py memory_rule (adds a trace of the spike-timing rule of the memory synapses
over the first 100 steps of the same 20 runs; a few seconds).
"""
from __future__ import annotations

import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from paths import CHECKS, use_simulation_code
use_simulation_code()

import benchmark_frogs as bf  # noqa: E402

ARCH = "BIO_DUAL_FAST_COMPARE"
STEPS = 100_000
SAMPLE = 500


def build(mode, seed):
    model_seed = bf.stable_seed("model", bf.architecture_family(ARCH))
    random.seed(seed)
    bf.configure_numpy_and_torch(model_seed)
    sim = bf.instantiate_simulation(ARCH, bf.MODES[mode], model_seed)
    bf.patch_spawn_stream(sim, random.getstate())
    runtime_seed = bf.stable_seed("runtime", ARCH, mode, seed, 0)
    random.seed(runtime_seed)
    bf.configure_numpy_and_torch(runtime_seed)
    return sim, bf.primary_agent(sim, ARCH)


def run(task):
    mode, seed = task
    sim, agent = build(mode, seed)
    brain = agent.brain
    memory = brain.spatial_memory.all_synapses()
    tectum = [s for column in brain.tectum.columns for s in column.synapses]
    cells = brain.spatial_memory.place_cells
    neurons = brain._neuron_cache
    tectum_start = np.array([s.weight for s in tectum])
    baseline_start = np.array([n.threshold_baseline for n in neurons])
    memory_start = float(np.mean([s.weight for s in memory]))
    all_zero_step, memory_max_after_zero = None, 0.0
    food_abs_max, food_positive_max, food_samples = 0.0, 0.0, []
    for step in range(1, STEPS + 1):
        bf.step_simulation(sim, ARCH)
        top = max(s.weight for s in memory)
        if all_zero_step is None:
            if top == 0.0:
                all_zero_step = step
        else:
            memory_max_after_zero = max(memory_max_after_zero, top)
        if step % SAMPLE == 0:
            food = np.array([c.food_association for c in cells])
            food_abs_max = max(food_abs_max, float(np.abs(food).max()))
            food_positive_max = max(food_positive_max, float(food.max()))
            food_samples.append(int((np.abs(food) > 1e-3).sum()))
    food_end = np.array([c.food_association for c in cells])
    tectum_end = np.array([s.weight for s in tectum])
    return {"mode": mode, "spawn_seed": seed, "repeat": 0, "steps": STEPS,
            "memory_synapses": len(memory), "memory_weight_start": memory_start,
            "memory_all_zero_from_step": all_zero_step, "memory_max_weight_after_zero": memory_max_after_zero,
            "tectum_synapses": len(tectum), "tectum_mean_abs_change": float(np.abs(tectum_end - tectum_start).mean()),
            "neurons": len(neurons),
            "threshold_baselines_changed": int((np.abs(np.array([n.threshold_baseline for n in neurons]) - baseline_start) > 0).sum()),
            "place_cells": len(cells), "food_abs_max_sampled": food_abs_max, "food_positive_max_sampled": food_positive_max,
            "food_cells_nonzero_mean_sampled": float(np.mean(food_samples)),
            "food_cells_positive_end": int((food_end > 1e-3).sum()), "food_cells_negative_end": int((food_end < -1e-3).sum()),
            "juvenile_end": bool(brain.is_juvenile), "maturity_switch_step": brain.self_selected_maturity_age,
            "catches": int(agent.food_collected)}


def threshold_rules(steps=5000, seed=3):
    """Disable the homeostatic and intrinsic threshold rules and compare trajectories with the unchanged system."""
    from Frog_predator_neuro_dual_fast.plasticity import functional_plasticity as fp

    def trajectory():
        out = []
        for mode in ["adult", "developmental"]:
            sim, agent = build(mode, seed)
            for _ in range(steps):
                bf.step_simulation(sim, ARCH)
                out.append((float(agent.body.position[0]), float(agent.body.position[1]), agent.food_collected))
        return out

    reference = trajectory()
    fp.FunctionalPlasticityManager.apply_homeostatic_scaling = lambda self, neurons, dt: None
    fp.FunctionalPlasticityManager.apply_intrinsic_plasticity = lambda self, neurons, dt: None
    disabled = trajectory()
    return {"steps_per_mode": steps, "spawn_seed": seed, "identical": reference == disabled,
            "catches_adult": reference[steps - 1][2], "catches_developmental": reference[-1][2]}


def memory_rule_first_steps(steps=100):
    """Trace the spike-timing rule of the 280 memory synapses over the first steps of the same 20 runs.

    Counts weight increases and decreases produced by the rule and the calls where the last spike times
    of the two neurons coincide (no place-cell spikes yet), and records the step at which all weights are zero.
    """
    from Frog_predator_neuro_dual_fast.core.synapse_models import BiologicalSynapse
    original = BiologicalSynapse.apply_stdp
    stat = {"calls": 0, "weight_increases": 0, "weight_decreases": 0, "equal_spike_times": 0}

    def traced(self, presynaptic_spike_time, postsynaptic_spike_time):
        before = self.weight
        original(self, presynaptic_spike_time, postsynaptic_spike_time)
        stat["calls"] += 1
        stat["weight_increases"] += self.weight > before
        stat["weight_decreases"] += self.weight < before
        stat["equal_spike_times"] += (presynaptic_spike_time is not None and postsynaptic_spike_time is not None
                                      and postsynaptic_spike_time == presynaptic_spike_time)

    BiologicalSynapse.apply_stdp = traced
    zero_steps = {"adult": [], "developmental": []}
    try:
        for mode in ["adult", "developmental"]:
            for seed in range(10):
                sim, agent = build(mode, seed)
                memory = agent.brain.spatial_memory.all_synapses()
                zero = None
                for step in range(1, steps + 1):
                    bf.step_simulation(sim, ARCH)
                    if zero is None and max(s.weight for s in memory) == 0.0:
                        zero = step
                zero_steps[mode].append(zero)
                sim.close()
    finally:
        BiologicalSynapse.apply_stdp = original
    return {"steps_per_run": steps, "runs": 20, **{k: int(v) for k, v in stat.items()},
            "all_zero_step_adult": [min(zero_steps["adult"]), max(zero_steps["adult"])],
            "all_zero_step_developmental": [min(zero_steps["developmental"]), max(zero_steps["developmental"])]}


def main():
    path = CHECKS / "пластичность_БМС.json"
    if len(sys.argv) > 1 and sys.argv[1] == "thresholds":
        result = json.loads(path.read_text(encoding="utf-8"))
        result["threshold_rules_disabled"] = threshold_rules()
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(result["threshold_rules_disabled"])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "memory_rule":
        result = json.loads(path.read_text(encoding="utf-8"))
        result["memory_rule_first_steps"] = memory_rule_first_steps()
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(result["memory_rule_first_steps"])
        return
    from Frog_predator_neuro_dual_fast import config
    tasks = [(mode, seed) for mode in ["adult", "developmental"] for seed in range(10)]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(run, tasks))
    decay_memory, decay_food = config.REPLAY_TRANSITION_DECAY, config.ASSOCIATION_DECAY
    result = {
        "arch": ARCH, "runs": runs,
        "constants": {"memory_decay_per_step": decay_memory, "food_association_decay_per_step": decay_food,
                      "food_association_half_life_s": math.log(0.5) / math.log(decay_food) * 0.01,
                      "threshold_trace_factor_per_update": 0.95,
                      "threshold_trace_time_constant_s": 0.01 / -math.log(0.95)},
        "summary": {
            "memory_all_zero_from_step_max": max(r["memory_all_zero_from_step"] for r in runs),
            "memory_all_zero_from_step_min": min(r["memory_all_zero_from_step"] for r in runs),
            "memory_max_weight_after_zero": max(r["memory_max_weight_after_zero"] for r in runs),
            "threshold_baselines_changed": max(r["threshold_baselines_changed"] for r in runs),
            "food_cells_positive_end_mean": float(np.mean([r["food_cells_positive_end"] for r in runs])),
        },
    }
    CHECKS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
