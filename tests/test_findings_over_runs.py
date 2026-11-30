"""tools/findings_over_runs.py on a small synthetic share: it reproduces Y3
and Y11 from the profiles and reads peak times on the clock of the diary day,
which starts at 04:00."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import findings_over_runs as f  # noqa: E402
from gsa import benchmarks  # noqa: E402

COUNTRIES = ["BE", "EE", "EL", "ES", "FI", "FR", "HU", "IT", "LU", "NL", "NO", "PL", "RO", "RS", "UK", "ALL"]


def slot(hh, mm=0):
    """Slot of the diary day that starts at hh:mm."""
    return ((hh * 60 + mm - 4 * 60) % 1440) // 10


@pytest.fixture()
def share(tmp_path):
    rng = np.random.default_rng(3)
    runs = 24
    P = rng.uniform(10, 20, (runs, 16, 3, 144)).astype(np.float32)
    for r in range(runs):
        for c in range(15):
            late = COUNTRIES[c] in ("EE", "NL", "NO", "UK")
            P[r, c, 0, slot(19) if late else slot(18)] = 100            # working days
            P[r, c, 1, slot(19) if late else slot(12)] = 100 + r        # non-working days
            P[r, c, 2, slot(19) if late else slot(12, 30)] = 120        # all days
    np.savez(tmp_path / "gsa_profiles.npz", profiles=P, runs=np.arange(runs),
             countries=np.array(COUNTRIES), day_types=np.array(["working", "non_working", "all"]))
    rise = 100 * (P[:, :15, 1, :].astype(float).max(axis=2) / P[:, :15, 0, :].astype(float).max(axis=2) - 1)
    t = pd.DataFrame({"run": np.arange(runs), "X1": rng.uniform(400, 1200, runs),
                      "X4": rng.uniform(50, 200, runs), "X15": rng.integers(0, 3, runs),
                      "X19": np.linspace(0, 150, runs), "Y3": np.median(rise, axis=1),
                      "Y11": [benchmarks.evening_to_midday(P[r, 5, 2]) for r in range(runs)]})
    t.to_csv(tmp_path / "gsa_outputs.csv", index=False)
    return tmp_path


def value(d, section, country, measure):
    row = d[(d.section == section) & (d.country == country) & (d.measure == measure)]
    assert len(row) == 1, (section, country, measure)
    return float(row.value.iloc[0])


def test_clock_of_the_diary_day():
    assert f.clock_minutes(0) == 4 * 60
    assert f.clock_minutes(slot(12, 30)) == 12 * 60 + 30
    assert f.clock_minutes(143) == 3 * 60 + 50


def test_findings_on_a_synthetic_share(share):
    d = f.findings(share)
    assert value(d, "peak time", "BE", "share midday, all runs") == 1.0
    assert value(d, "peak time", "UK", "share late, all runs") == 1.0
    assert value(d, "peak time", "EE, NL, NO, UK",
                 "share of runs whose median peak time is later than that of the others") == 1.0
    assert value(d, "peak move", "FR", "share of runs, late on working days and midday on non-working days") == 1.0
    assert value(d, "peak move", "NL", "share of runs peaking after 17:00 on both day types") == 1.0
    assert value(d, "day-type rise", "all", "countries with a rise, median, all runs") == 15.0
    assert value(d, "day-type rise", "IT", "share of runs with a rise") == pytest.approx(23 / 24)
