"""Event definitions and time weights of the energy regions (2026-11-08).

1. Run metrics vs event logs: catches and strike attempts of all 1400 runs; runs with more catches than
   strikes and the source of the extra catches (several catches within one tongue extension).
2. Share of time in the energy regions under two weightings of the 201 time-series samples:
   right-endpoint (the article: the step-1 sample is dropped, each of the 200 others stands for the preceding 5 s)
   and trapezoid (all 201 samples, 2.5 s for the first and the last one). Both sum to 1000 s per run.
3. Historical wall-clock seconds per capture of the four compared systems (for reference only).
Uses saved results only (analysis environment). Outputs: таблицы/доли_времени_по_весам_отсчётов.csv, проверки/события_и_веса_отсчётов.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from paths import CHECKS, DATA, EVENTS, TABLES

KEY = ["arch", "mode", "spawn_seed", "repeat"]
MAIN4 = ["ANN", "ANN_SOFT_SATED_V3_1", "SNN", "BIO_DUAL_FAST_COMPARE"]
LOW, HIGH = 0.40, 0.80
SAMPLE_S = 5.0


def save(name, frame):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / name, index=False, encoding="utf-8-sig")


def events_check():
    ev = pd.concat([pd.read_csv(p, usecols=KEY + ["step", "event_type"]) for p in sorted(EVENTS.glob("*.csv.gz"))])
    runs = pd.read_csv(DATA / "метрики_по_прогонам.csv").set_index(KEY)
    counts = ev.groupby(KEY + ["event_type"]).size().unstack(fill_value=0).reindex(runs.index, fill_value=0)
    # A catch counts as extra when no strike attempt was registered since the previous catch of the run.
    ev = ev[ev.event_type.isin(["strike_attempt", "catch"])].sort_values(KEY + ["step", "event_type"],
                                                                         ascending=[True] * 5 + [False])
    ev["episode"] = (ev.event_type == "strike_attempt").groupby([ev[k] for k in KEY]).cumsum()
    catches = ev[ev.event_type == "catch"]
    per_episode = catches.groupby(KEY + ["episode"]).size()
    extra = (per_episode - 1).clip(lower=0).groupby(level=list(range(4))).sum().reindex(runs.index, fill_value=0)
    without_strike = catches[catches.episode == 0].groupby(KEY).size().reindex(runs.index, fill_value=0)
    more = runs.catches > runs.strike_attempts
    by_arch = pd.DataFrame({"runs_catches_gt_strikes": more, "extra_catches": extra,
                            "catches_minus_strikes": (runs.catches - runs.strike_attempts).clip(lower=0)}).groupby(level=0).sum()
    return {"runs": len(runs),
            "catches_match": bool((runs.catches == counts["catch"]).all()),
            "strikes_match": bool((runs.strike_attempts == counts["strike_attempt"]).all()),
            "runs_catches_gt_strikes": int(more.sum()),
            "catches_before_first_strike": int(without_strike.sum()),
            "excess_explained_by_multi_catch_episodes": bool(((runs.catches - runs.strike_attempts).clip(lower=0) <= extra).all()),
            "max_excess_in_run": int((runs.catches - runs.strike_attempts).max()),
            "by_arch": by_arch.astype(int).to_dict(orient="index")}


def weights_check():
    ts = pd.read_csv(DATA / "временные_ряды.csv.gz", usecols=KEY + ["step", "time_s", "energy", "energy_ratio"])
    ts = ts[ts.arch.isin(MAIN4)].copy()
    assert (ts.groupby(KEY).size() == 201).all() and ts.time_s.max() == 1000.0
    ts["region"] = np.select([ts.energy <= 0, ts.energy_ratio < LOW, ts.energy_ratio >= HIGH], ["zero", "low", "high"], "mid")
    ts["w_right"] = np.where(ts.step == 1, 0.0, SAMPLE_S)
    ts["w_trap"] = np.where(ts.step.isin([1, 100000]), SAMPLE_S / 2, SAMPLE_S)
    per_run = ts.groupby(KEY)[["w_right", "w_trap"]].sum()
    assert np.allclose(per_run, 1000.0)
    shares = ts.groupby(["arch", "mode", "region"])[["w_right", "w_trap"]].sum()
    shares = shares / shares.groupby(level=[0, 1]).transform("sum")
    shares["diff_pp"] = 100 * (shares.w_trap - shares.w_right)
    frame = shares.reset_index().rename(columns={"w_right": "share_right_endpoint", "w_trap": "share_trapezoid"})
    save("доли_времени_по_весам_отсчётов.csv", frame)
    return {"seconds_per_run_right_endpoint": 1000.0, "seconds_per_run_trapezoid": 1000.0,
            "samples_per_run": 201, "samples_used_right_endpoint": 200,
            "max_abs_diff_percentage_points": float(frame.diff_pp.abs().max())}


def historical_compute():
    """Wall-clock time per capture in the saved full runs (parallel load, logging on): total time / total captures."""
    runs = pd.read_csv(DATA / "метрики_по_прогонам.csv")
    runs = runs[runs.arch.isin(MAIN4)]
    g = runs.assign(wall_s=runs.ms_per_step * runs.steps_executed / 1000).groupby(["arch", "mode"])
    out = (g.wall_s.sum() / g.catches.sum()).round(4)
    return {f"{a}|{m}": float(v) for (a, m), v in out.items()}


def main():
    result = {"events": events_check(), "energy_time_weights": weights_check(),
              "historical_seconds_per_capture": historical_compute()}
    (CHECKS / "события_и_веса_отсчётов.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
