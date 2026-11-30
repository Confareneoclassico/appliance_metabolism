"""How the findings of the canonical run hold over the 4,096 runs of the
uncertainty analysis, from the archived mean profiles of every run by country
and day type (outputs/gsa/share/gsa_profiles.npz) and the outputs of the runs
(gsa_outputs.csv). Nothing here needs the microdata.

  national peak times   share of runs in which the mean profile of each
                        country, all days, peaks between 10:00 and 14:00
                        (midday) or between 15:00 and 23:00 (late afternoon
                        or evening), over all runs and with lighting (X19)
                        below or above 50 W per household while lit
  day-type rise         change of the sample-coincident peak from working to
                        non-working days by country (its median over the
                        countries is Y3), and the number of countries in
                        which it rises
  peak move             share of runs in which the peak moves from the late
                        afternoon or evening of working days to midday on
                        non-working days, and in which it keeps its window on
                        both day types
  evening/midday ratio  Y11 for France and the same ratio for Belgium, with
                        their class-based first-order indices

Usage: python3 tools/findings_over_runs.py [--share outputs/gsa/share]
       [--out outputs/gsa/results/findings_over_runs.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gsa import benchmarks  # noqa: E402
from gsa.estimators import first_order  # noqa: E402

WORKING, NON_WORKING, ALL = 0, 1, 2
MIDDAY = (10 * 60, 14 * 60)          # minutes after midnight, end excluded
LATE = (15 * 60, 23 * 60)
LIGHT_SPLIT = 50.0                   # W per household while lit
MOVE = ["BE", "EE", "FI", "FR", "IT", "LU"]


def clock_minutes(slot):
    """Clock time of a slot of the diary day, which starts at 04:00."""
    return (4 * 60 + 10 * np.asarray(slot)) % (24 * 60)


def within(m, window):
    return (m >= window[0]) & (m < window[1])


def findings(share):
    z = np.load(Path(share) / "gsa_profiles.npz")
    P = z["profiles"].astype(float)
    countries = [str(c) for c in z["countries"]][:15]
    table = pd.read_csv(Path(share) / "gsa_outputs.csv")
    if not (table["run"].to_numpy() == z["runs"]).all():
        table = table.set_index("run").loc[z["runs"]].reset_index()
    light = table["X19"].to_numpy()
    low, high = light < LIGHT_SPLIT, light >= LIGHT_SPLIT
    peak = {d: clock_minutes(P[:, :15, d, :].argmax(axis=2)) for d in (WORKING, NON_WORKING, ALL)}
    rows = []

    def add(section, country, measure, value):
        rows.append({"section": section, "country": country, "measure": measure, "value": float(value)})

    # national peak times
    for i, c in enumerate(countries):
        m = peak[ALL][:, i]
        for label, sel in (("all runs", slice(None)), ("lighting below 50 W", low), ("lighting 50 W or more", high)):
            add("peak time", c, f"share midday, {label}", within(m[sel], MIDDAY).mean())
            add("peak time", c, f"share late, {label}", within(m[sel], LATE).mean())
    late4 = [countries.index(c) for c in ("EE", "NL", "NO", "UK")]
    rest = [i for i in range(15) if i not in late4]
    later = np.median(peak[ALL][:, late4], axis=1) > np.median(peak[ALL][:, rest], axis=1)
    add("peak time", "EE, NL, NO, UK", "share of runs whose median peak time is later than that of the others", later.mean())
    t = peak[ALL][:, late4]
    for q in (5, 50, 95):
        add("peak time", "EE, NL, NO, UK", f"peak time, percentile {q} (minutes after midnight)", np.percentile(t, q))

    # day-type rise of the sample-coincident peak
    rise = 100 * (P[:, :15, NON_WORKING, :].max(axis=2) / P[:, :15, WORKING, :].max(axis=2) - 1)
    assert np.abs(np.median(rise, axis=1) - table["Y3"].to_numpy()).max() < 1e-3, "Y3 not reproduced"
    for i, c in enumerate(countries):
        r = rise[:, i]
        add("day-type rise", c, "median (%)", np.median(r))
        add("day-type rise", c, "percentile 5 (%)", np.percentile(r, 5))
        add("day-type rise", c, "percentile 95 (%)", np.percentile(r, 95))
        add("day-type rise", c, "share of runs with a rise", (r > 0).mean())
    n = (rise > 0).sum(axis=1)
    for label, sel in (("all runs", slice(None)), ("lighting below 15 W", light < 15),
                       ("lighting 100 W or more", light >= 100)):
        add("day-type rise", "all", f"countries with a rise, median, {label}", np.median(n[sel]))
        add("day-type rise", "all", f"Y3 median (%), {label}", np.median(table["Y3"].to_numpy()[sel]))
        add("day-type rise", "all", f"share of runs with a rise in all 15, {label}", (n[sel] == 15).mean())
    for q in (5, 95):
        add("day-type rise", "all", f"countries with a rise, percentile {q}", np.percentile(n, q))

    # move of the peak between the day types
    for c in MOVE:
        i = countries.index(c)
        moved = within(peak[WORKING][:, i], LATE) & within(peak[NON_WORKING][:, i], MIDDAY)
        add("peak move", c, "share of runs, late on working days and midday on non-working days", moved.mean())
    for c in ("NL", "UK"):
        i = countries.index(c)
        both = (peak[WORKING][:, i] >= 17 * 60) & (peak[NON_WORKING][:, i] >= 17 * 60) \
            & (peak[WORKING][:, i] < 23 * 60) & (peak[NON_WORKING][:, i] < 23 * 60)
        add("peak move", c, "share of runs peaking after 17:00 on both day types", both.mean())
    i = countries.index("HU")
    add("peak move", "HU", "share of runs peaking at midday on both day types",
        (within(peak[WORKING][:, i], MIDDAY) & within(peak[NON_WORKING][:, i], MIDDAY)).mean())

    # evening-to-midday ratio of Belgium beside Y11
    ratio = {c: np.array([benchmarks.evening_to_midday(P[r, countries.index(c), ALL]) for r in range(len(P))])
             for c in ("BE", "FR")}
    assert np.abs(ratio["FR"] - table["Y11"].to_numpy()).max() < 1e-5, "Y11 not reproduced"
    for c, y in ratio.items():
        add("evening/midday", c, "median", np.median(y))
        add("evening/midday", c, "percentile 5", np.percentile(y, 5))
        add("evening/midday", c, "percentile 95", np.percentile(y, 95))
        add("evening/midday", c, "share of runs with the evening maximum above the midday one", (y > 1).mean())
        for f in ("X1", "X4", "X15", "X19"):
            add("evening/midday", c, f"first-order index of {f}", first_order(table[f].to_numpy(dtype=float), y))
    rb, rf = pd.Series(ratio["BE"]).rank(), pd.Series(ratio["FR"]).rank()
    add("evening/midday", "BE, FR", "rank correlation over the runs", np.corrcoef(rb, rf)[0, 1])
    for c, bm in (("BE", benchmarks.SYNERGRID_S21_BE), ("FR", benchmarks.ENEDIS_RES1_FR)):
        s = benchmarks.shape(bm)
        add("evening/midday", c, "measured", s[16:24].max() / s[10:15].max())
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--share", type=Path, default=ROOT / "outputs" / "gsa" / "share")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "gsa" / "results" / "findings_over_runs.csv")
    args = parser.parse_args(argv)
    d = findings(args.share)
    d.to_csv(args.out, index=False, float_format="%.4f")
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
