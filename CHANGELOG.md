# Changelog

## 1.1.0 (7 December 2026)

The version behind the article "Activity-Associated Appliance-Load Profiles of
European Households from Time-Use Surveys: Multi-Level Clustering, Drivers and
Robustness". It corrects the issues listed under 1.0.1, adds the uncertainty
and sensitivity analysis of the pipeline and checks on the microdata, and
publishes their aggregate results in `outputs/`.

### Added

- `gsa/`: uncertainty and sensitivity analysis of 21 modelling choices
  through Stages 03 and 05 to 08 (`docs/GSA.md`). `gsa.bundle` builds the
  inputs of the model from a run and stops unless they reproduce the power of
  Stage 03; `gsa.model` gives twelve outputs and the mean profiles by country
  and day type for any values of the factors; `gsa.check` verifies the model
  against the pipeline at the canonical values; `gsa.run` makes the runs of a
  scrambled Sobol' sample in parallel and resumes an interrupted sample;
  `gsa.reseed` reruns points with the seeds redrawn; `gsa.collect` gathers the
  aggregate outputs that may be shared; `gsa.analyse`, `gsa.figures` and
  `gsa.tables` give the uncertainty analysis, first-order, optimal-transport
  and total indices with bootstrap intervals and convergence statistics, the
  total index of the seeds and the variance budget of every output; and
  `gsa.validation` compares the modelled profiles with measured residential
  load profiles of Belgium and France.
- `tools/microdata_checks.py` runs the checks on the microdata in one command:
  the working and non-working days of the same households
  (`paired_day_types.py`), the robustness of the associations between clusters
  and household characteristics (`driver_robustness.py`) and the stability of
  the stratified solutions and other clustering methods
  (`clustering_robustness.py`).
- `tools/collect_exports.py` copies the exports of a run that may be shared,
  after testing every table against the publication rules;
  `tools/findings_over_runs.py` follows national peak times, the change of the
  sample-coincident peak between day types and the move of the peak over the
  runs of the sensitivity analysis; `tools/pca_summary.py` and
  `tools/compare_stage03.py`.
- `data/HETUS_mapped_data.csv`, the table from activity code to appliance
  power and metabolic rate, under CC BY 4.0.
- `outputs/`: the exports of the canonical run, the results of the checks on
  the microdata, and the outputs and results of the uncertainty and
  sensitivity analysis (`outputs/README.md`). The results of the run of
  14 October 2026 remain in versions 1.0.0 and 1.0.1.
- Tests on synthetic data for every stage, check and rule of the model
  (`python -m pytest tests`).

### Changed

- Publication rules (`pipeline/disclosure.py`): every cluster of fewer than 50
  household-days is reported together with the largest cluster of its
  solution in every export and figure, so that every published size is exact;
  every table of group means is tested before it is written; Stage 06 stops
  if a country and day type has 1 to 49 household-days; Stage 07 withholds
  tests on fewer than 50 observations; and the console follows the same rules
  (Stage 10 pools the largest numbers of diarists, Stage 05 prints no table
  of shares).
- Stage 03 computes the household power as a sparse product and runs in
  minutes instead of hours, with identical results; the former loop is kept
  in `pipeline/aggregate_household_loop_reference.py`.
- Stage 01 leaves out the household-days whose members kept their diaries on
  different days (`HETUS_SAME_DAY_RULE=0` keeps them), takes the country codes
  from the names of the raw files and stops when one is missing
  (`HETUS_COUNTRIES` selects a subset).
- Secondary code 999, with which the Dutch files mark an absent secondary
  activity, counts as no secondary activity, and Stage 09 does not count it as
  shared.
- Mapping table: activities 422 and 424 draw 0 W, and `Light_use` of 342 and
  343 is swapped back, so that outdoor activities need no light.
- The labels of the background variables follow the variable list of the
  scientific use files.
- Stage 06 records whether each K came from the knee or the fallback
  (`k_selection`), and Stage 11 draws the variables that Stage 07 ranks first
  (`HETUS_DRIVER_TOP_N`).
- A relative `HETUS_*` location is taken from the repository root.

### Fixed

- The issues listed under 1.0.1. Stage 09 counts as comparable the slots in
  which at least two diarists are at home with a valid activity code, and as
  shared those in which at least two of them record the same code, each
  diarist counted once per code. Peak times share the weight of a
  household-day among tied maxima and leave out days without demand. Not
  applicable is kept apart from non-response, which is counted among the
  household-days an item applies to. `cluster_summary.csv` gives the standard
  deviation of daily energy (`daily_energy_sd_wh`). Stage 02 looks up
  metabolic rates by activity code.
- The Stage 11 figures are no longer transposed, the counts of the Stage 06
  figures are household-days, Stage 03 adds up daily totals by household-day
  and sums the metabolic rate over the diarists at home, and Stage 10 counts
  diarists as distinct persons per household-day.

## 1.0.1 (19 November 2026)

doi:10.5281/zenodo.24368824

This version withdraws published figures from which the sizes of small
clusters could be derived. The code is unchanged, and so are the results quoted
in the manuscript.

`outputs/stratified_cluster_mean_profiles.csv` is withdrawn. Slot powers are
whole watts, so each published mean profile is a vector of integers divided by
the size of its cluster, and the smallest size that makes all 144 products
integers is the size itself. This recovered the sizes of the clusters of 20 to
49 household-days, which Eurostat's rules allow to be reported only as that
range, and the exact sizes behind the values rounded to the nearest 10.
Together with the size of the largest cluster alone in
`country_daytype_combined_summary.csv`, it also bounded the household-days of
the withheld clusters (fewer than 20) to at most ten values. Rounding the
profiles would not have been enough, because the stratum profiles and sizes in
`mean_profiles_country_daytype.csv` allow the cluster sizes to be estimated by
least squares.

`country_daytype_combined_summary.csv` no longer has the columns
`largest_cluster_size` and `largest_cluster_pct`, and
`consolidated_circular_stats.csv` keeps only the nine clusters of the global
solution, the only ones quoted in the manuscript, since the rounded sizes of
the stratified clusters, with the exact stratum sizes, bounded the withheld
clusters more narrowly than the class "fewer than 20". No remaining file holds
a group of fewer than 50 household-days or a breakdown of a stratum into
clusters. `docs/PIPELINE.md` of version 1.0.1, Section 3.14, gives the details.

Version 1.1.0 will publish the stratified results again, with every cluster of
fewer than 50 household-days reported together with the largest cluster of its
solution in every file, and with a test of every export before it is written.

The same audit found the following issues, which do not concern disclosure and
will be corrected in version 1.1.0, together with the revision of the
manuscript. Stage 09 counts all 144 slots in the denominator of the share of
slots with a shared activity, does not use the location of the diarists, and
counts twice a code that a diarist records as both main and secondary
activity. Peak times are taken at the first of several slots that reach the
daily maximum, and days without any demand enter the circular statistics at
04:00. Stages 01 and 04 merge the code for not applicable (−1) with refusal,
don't know and no answer (−7 to −9), and Stage 07 exempts `IND6_1` and `IND44`
from the non-response rule on the mistaken premise that the scientific use
files do not separate the two. With the grid of 2 to 10 clusters,
`KneeLocator` rarely finds a knee in the stratified solutions, which then take
the fallback value of 4 clusters. `energy_std` in `cluster_summary.csv` is the
pooled standard deviation of 10-minute power in W, not that of daily energy.
Stage 02 looks up metabolic rates by `TUS_activity_code`, which differs from
the activity codes in every row of the mapping table, so the dominant activity
is always the main one, which affects the metabolic columns only.

## 1.0.0 (16 October 2026)

First archived version, behind the manuscript as submitted (run of 14 October
2026), doi:10.5281/zenodo.23412742.
