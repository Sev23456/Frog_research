"""Reanalysis of the saved frog runs used in the article (statistics, windows, energy regions).

Portable form of the 2026-10-03 reanalysis and the 2026-10-28 additions; no simulation is run.
Inputs: 02_исходные_результаты of the repository and the event logs in данные/журналы_событий.
Outputs: таблицы/*.csv and проверки/итоги_проверок.json.
"""
from __future__ import annotations

import itertools
import json
import math
import sys

import numpy as np
import pandas as pd

from paths import CHECKS, DATA, EVENT_FILES, TABLES

KEY = ["arch", "mode", "spawn_seed", "repeat"]
MAIN = ["ANN_SOFT_SATED_V3_1", "SNN", "BIO_DUAL_FAST_COMPARE"]
MAIN4 = ["ANN"] + MAIN
RNG_SEED = 20261003
BOOTSTRAPS = 20000
LOW, HIGH = 0.40, 0.80
SAMPLE_S = 5.0
REACH = 103.0


def save(name, frame):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / name, index=False, encoding="utf-8-sig")


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    result = np.empty_like(p)
    result[order] = np.minimum(1.0, adjusted)
    return result


def sign_flip_p(differences):
    """Exact two-sided sign-flip test: share of the 2^n sign patterns with |mean| >= observed |mean|."""
    d = np.asarray(differences, dtype=float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Complete finite pairs required")
    signs = np.asarray(list(itertools.product([-1, 1], repeat=len(d))))
    null = np.abs(signs @ d / len(d))
    observed = abs(float(d.mean()))
    return float(np.mean(null >= observed - max(1e-12, observed * 1e-12)))


def mean_ci(values, seed=RNG_SEED):
    """95% percentile bootstrap interval of the mean over seed blocks."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), (BOOTSTRAPS, len(x)))].mean(axis=1)
    return tuple(float(v) for v in np.quantile(boot, [0.025, 0.975]))


def load_events():
    frames = []
    for study, path in EVENT_FILES.items():
        events = pd.read_csv(path)
        events["study_key"] = study
        frames.append(events)
    return pd.concat(frames, ignore_index=True)


def run_level(df, ts, events):
    assert len(df) == 1400 and (df.groupby(["arch", "mode"]).size() == 50).all()
    assert (df.steps_executed == 100000).all()
    assert np.allclose(df.catch_rate_per_minute, 60 * df.catches / df.sim_time_s)
    ec = events[events.event_type == "catch"].copy()
    counts = ec.groupby(KEY).size().reindex(df.set_index(KEY).index, fill_value=0)
    assert (counts.to_numpy() == df.set_index(KEY).catches.to_numpy()).all(), "Event log and run metrics disagree"
    ordered = ts.sort_values(KEY + ["step"])
    auc_rows = []
    for key, g in ordered.groupby(KEY):
        times = g.time_s.to_numpy()
        auc_rows.append(dict(zip(KEY, key)) | {"auc_recomputed": float(np.trapezoid(g.catch_rate_per_minute.to_numpy(), times) / times[-1]),
                                               "sample_rows": len(g)})
    df = df.merge(pd.DataFrame(auc_rows), on=KEY, validate="one_to_one")
    assert np.allclose(df.learning_auc, df.auc_recomputed, atol=1e-9) and (df.sample_rows == 201).all()
    df["first_catch_restricted_s"] = df.time_to_first_catch_s.fillna(df.sim_time_s)
    for start, end in [(0, 100), (900, 1000)]:
        win = ec[(ec.time_s > start) & (ec.time_s <= end)].groupby(KEY).size()
        df[f"rate_{start}_{end}_s"] = [60 * win.get(tuple(x), 0) / (end - start) for x in df[KEY].itertuples(index=False, name=None)]
    save("пересчёт_по_прогонам.csv", df)
    ec["window"] = np.minimum(9, np.maximum(0, np.ceil(ec.time_s / 100).astype(int) - 1))
    wc = ec.groupby(KEY + ["window"]).size()
    rows = []
    for row in df.itertuples():
        for window in range(10):
            k = (row.arch, row.mode, row.spawn_seed, row.repeat, window)
            rows.append(dict(zip(KEY, k[:4])) | {"window_start_s": window * 100, "window_end_s": (window + 1) * 100,
                                                  "catches": int(wc.get(k, 0)), "rate_per_minute": float(.6 * wc.get(k, 0))})
    save("темп_по_окнам_100_секунд.csv", pd.DataFrame(rows))
    return df


def summaries(df):
    metrics = ["catch_rate_per_minute", "first_catch_restricted_s", "auc_recomputed", "rate_0_100_s", "rate_900_1000_s",
               "energy_final", "ms_per_step"]
    seed_means = df.groupby(["arch", "mode", "spawn_seed"])[metrics].mean().reset_index()
    save("средние_по_сидам_новые.csv", seed_means)
    out = []
    for (arch, mode), g in df.groupby(["arch", "mode"]):
        sg = seed_means[(seed_means.arch == arch) & (seed_means["mode"] == mode)]
        assert len(sg) == 10
        for metric in metrics:
            v = g[metric].dropna()
            low, high = mean_ci(sg[metric])
            out.append({"arch": arch, "mode": mode, "metric": metric, "n_runs_nonmissing": len(v), "mean": v.mean(),
                        "std_runs_sample": v.std(ddof=1), "mean_seed_means": sg[metric].mean(),
                        "cluster_ci_low": low, "cluster_ci_high": high})
    save("сводка_всех_версий.csv", pd.DataFrame(out))
    return seed_means


def comparisons(seed_means):
    main_pairs = [(MAIN[2], MAIN[0]), (MAIN[2], MAIN[1]), (MAIN[0], MAIN[1])]
    historical = [("ANN", MAIN[2]), ("SNN_FROZEN", "SNN"), ("ANN_FROZEN", "ANN"), ("ANN_SOFT_SATED_V3_1", "ANN_SOFT_SATED_V3"),
                  ("BIO_DUAL_FAST_COMPARE", "BIO_DUAL_COMPARE"), ("BIO_DUAL_FAST_COMPARE", "BIO_FAST_COMPARE"),
                  ("BIO_DUAL_COMPARE", "BIO_COMPARE")]
    rows = []
    for family, pairs, metrics in [("main", main_pairs, ["catch_rate_per_minute", "first_catch_restricted_s", "auc_recomputed"]),
                                   ("historical", historical, ["catch_rate_per_minute"])]:
        for mode in ["adult", "developmental"]:
            for metric in metrics:
                pivot = seed_means[seed_means["mode"] == mode].pivot(index="spawn_seed", columns="arch", values=metric)
                for a, b in pairs:
                    diff = (pivot[a] - pivot[b]).dropna().to_numpy()
                    low, high = mean_ci(diff)
                    rows.append({"family": family, "mode": mode, "metric": metric, "a": a, "b": b, "n_seed_blocks": len(diff),
                                 "difference_a_minus_b": float(diff.mean()), "ci_low": low, "ci_high": high,
                                 "positive_blocks": int((diff > 0).sum()), "p_signflip": sign_flip_p(diff)})
    frame = pd.DataFrame(rows)
    for _, idx in frame.groupby(["family", "mode"]).groups.items():
        frame.loc[idx, "p_holm_family_mode"] = holm(frame.loc[idx, "p_signflip"])
    save("различия_с_учётом_сценариев.csv", frame)
    return frame


def reach_of(arch, mode, is_juvenile):
    """Capture distance in force at each sample: networks 103 (adult) / 93 (developmental); BIO 103, 85 while juvenile."""
    if arch.startswith("BIO"):
        return np.where(is_juvenile.astype(bool), 85.0, 103.0)
    return np.where(mode == "adult", 103.0, 93.0)


def energy_regions(ts, events):
    ts = ts[ts.arch.isin(MAIN4) & (ts.step > 1)].copy()
    region = lambda e, r: np.select([e <= 0, r < LOW, r >= HIGH], ["zero", "low", "high"], "mid")
    ts["region"] = region(ts.energy.to_numpy(), ts.energy_ratio.to_numpy())
    reach = np.concatenate([reach_of(a, g["mode"].to_numpy(), g.is_juvenile.fillna(False).to_numpy()) for a, g in ts.groupby("arch", sort=False)])
    ts = pd.concat([g for _, g in ts.groupby("arch", sort=False)])
    ts["target_in_reach"] = (ts.visibility > 0) & (ts.target_distance_px <= reach)
    ev = events[events.arch.isin(MAIN4) & (events.event_type == "strike_attempt")].copy()
    ev["region"] = region(ev.energy.to_numpy(), ev.energy.to_numpy() / 30.0)
    strikes = ev.groupby(["arch", "mode", "region"]).size()
    rows = []
    for (arch, mode, reg), g in ts.groupby(["arch", "mode", "region"]):
        if reg == "mid":
            continue
        n_total = int(((ts.arch == arch) & (ts["mode"] == mode)).sum())
        rows.append({"arch": arch, "mode": mode, "region": reg, "samples": len(g), "share_of_samples": len(g) / n_total,
                     "speed_mean": float(g.speed_px_s.mean()), "target_in_reach_share": float(g.target_in_reach.mean()),
                     "strike_drive_mean": float(g.strike_drive.mean()),
                     "hunger_bias_mean": float(g.hunger_bias.mean()) if g.hunger_bias.notna().any() else np.nan,
                     "prey_permission_mean": float(g.prey_permission.mean()) if g.prey_permission.notna().any() else np.nan,
                     "strikes": int(strikes.get((arch, mode, reg), 0)),
                     "strikes_per_minute_approx": strikes.get((arch, mode, reg), 0) / (len(g) * SAMPLE_S / 60.0)})
    save("энергия_нулевая_низкая_высокая.csv", pd.DataFrame(rows))


def depletion_windows(ts):
    """Window rates among runs whose energy stays above zero until the window ends."""
    main = ts[ts.arch.isin(MAIN4)]
    dead_at = main[main.energy <= 0].groupby(KEY).time_s.min()
    windows = pd.read_csv(TABLES / "темп_по_окнам_100_секунд.csv")
    windows = windows[windows.arch.isin(MAIN4)].copy()
    windows["dead_at"] = [dead_at.get(tuple(k), float("inf")) for k in windows[KEY].itertuples(index=False, name=None)]
    windows["alive"] = windows.dead_at > windows.window_end_s
    rows = []
    for (arch, mode, start), g in windows.groupby(["arch", "mode", "window_start_s"]):
        alive = g[g.alive]
        rows.append({"arch": arch, "mode": mode, "window_start_s": start, "rate_all": g.rate_per_minute.mean(),
                     "runs_alive": len(alive), "rate_alive": alive.rate_per_minute.mean() if len(alive) else np.nan})
    save("темп_по_окнам_неистощённые_прогоны.csv", pd.DataFrame(rows))


def main():
    df = pd.read_csv(DATA / "метрики_по_прогонам.csv")
    ts = pd.read_csv(DATA / "временные_ряды.csv.gz")
    events = load_events()
    df = run_level(df, ts, events)
    seed_means = summaries(df)
    comparisons(seed_means)
    energy_regions(ts, events)
    depletion_windows(ts)
    CHECKS.mkdir(parents=True, exist_ok=True)
    (CHECKS / "итоги_пересчёта.json").write_text(json.dumps({
        "runs": len(df), "bootstrap_seed": RNG_SEED, "bootstrap_samples": BOOTSTRAPS,
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Reanalysis finished; tables written to", TABLES)


if __name__ == "__main__":
    main()
