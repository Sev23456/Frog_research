"""Locations inside the Frog_research repository. Override the repository root with FROG_REPO."""
from __future__ import annotations

import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("FROG_REPO", PKG.parent)).resolve()
DATA = REPO / "02_исходные_результаты"
CODE = REPO / "05_исходный_код"
BENCH_DIR = CODE / "root_scripts_and_configs"
EVENTS = PKG / "данные" / "журналы_событий"
TABLES = PKG / "таблицы"
CHECKS = PKG / "проверки"
# Event logs of the three saved series, keyed by study_key from индекс_исследований.json.
EVENT_FILES = {
    "ann_snn_baseline": EVENTS / "frog_study_20260418_165410.csv.gz",
    "bio_compare_family": EVENTS / "frog_study_20260420_193346.csv.gz",
    "ann_homeostasis_chronology": EVENTS / "frog_study_20260421_174042.csv.gz",
}


def use_simulation_code():
    """Make the controller packages and benchmark_frogs.py importable."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    for path in (str(CODE), str(BENCH_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)
