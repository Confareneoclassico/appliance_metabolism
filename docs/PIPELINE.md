# HETUS electricity profiling pipeline: reference

This document describes how data flow through the eleven stages of the
pipeline (Sections 0 and 1), how the stages treat the data (Section 2), the
publication rules that every file leaving the machine that holds the
microdata follows (Section 3), the checks on the microdata (Section 4), the
design choices that constrain the interpretation of the results (Section 5),
the file behind each result of the accompanying article (Section 6), and what
the documentation of the data leaves open (Section 7). `CHANGELOG.md` lists
the changes between archived versions, and `docs/GSA.md` describes the
uncertainty and sensitivity analysis.

## 0. Inputs not included in this repository

The raw HETUS country files (`{COUNTRY_CODE}.csv`, one per country: BE, DE,
EE, EL, ES, FI, FR, HU, IT, LU, NL, NO, PL, RO, RS, UK) are not included. They
are restricted-access Eurostat Scientific Use Files and must be obtained
separately and placed in `data/raw/` (or in the folder given by
`HETUS_DATA_DIR`) before Stage 01 is run. The results in `outputs/` come from
the release of November 2020. Stage 01 stops if one of the files is missing;
`HETUS_COUNTRIES` (for instance `BE,EE,FR`) restricts a run to some of the
countries, which keep the codes of the full list (`pipeline/countries.py`).

The lookup table from activity code to appliance power and to metabolic rate,
`data/HETUS_mapped_data.csv`, is part of the repository (`HETUS_MAPPING_FILE`
points to another copy, and a copy next to the raw files is used when the one
in `data/` is missing). It has one row per HETUS activity code: `activity`
and `activity_name` are the 108 codes and headings of the activity coding list
of the 2008 guidelines (ACL 2008, Annex V), the codes used in `Mact` and
`Sactn`. `TUS_activity_code` and `TUS_activity_label` give a corresponding code
of a finer four-digit list (for instance 3611, shopping mainly for food, for
361), and `Mapping` the author's code for how the two correspond (in 106 of the
108 rows, 0 marks a one-to-one match, 1 one finer code chosen among several,
and 2 a finer code under another three-digit number, as 4240 for 421, a
reading still to be confirmed). The table also gives the activity of the
Compendium of Physical Activities behind the metabolic rate (`MET_info`), the
representative appliance power in W (`Appliance_Power_Watts`), the metabolic
rate in W for infants, children, teenagers, adults and seniors
(`MR_infant_Watts` to `MR_senior_Watts`), and flags for activities that need
light (`Light_use`) or hot water (`Water_use`), which no stage of the
pipeline reads; the sensitivity analysis reads `Light_use` for its lighting
factor X19 (`docs/GSA.md`). Its 108 codes have whole-watt powers, 28 of them
above zero. Activities 422 (help in employment and farming) and 424 (other
childcare as help to another household) draw 0 W, like paid work (111) and
childcare (381 to 389, 423).

## 1. Input/output contract

All locations are defined once in `pipeline/paths.py` and resolved from the
repository root, so the stages do not depend on the directory they are run
from. Raw inputs are read from `data/raw/`, every CSV in the table below is
written to and read from `processed/`, the per-stratum outputs of Stage 06 go
to `processed/Country_Analysis/`, `processed/DayType_Analysis/` and
`processed/Country_DayType_Analysis/`, and figures to `Figures/` (Stage 06
keeps its per-stratum figures next to the corresponding CSVs). Country files
are named by the two-letter country code, for example
`PL_clustering_results.csv` and `PL_working_days_clustering_results.csv`.

| # | Script | Reads | Writes |
|---|--------|-------|--------|
| 01 | `calculate_diarist_metrics.py` | `{COUNTRY}.csv` (16 raw HETUS files), `HETUS_mapped_data.csv` | `lu_data_at_home_with_diarist_metrics.csv`, plus a console table of variable coverage by country |
| 02 | `calculate_dominant_activity.py` | Stage 01 output, `HETUS_mapped_data.csv` | `lu_data_at_home_with_dominant_activity.csv` |
| 03 | `aggregate_household.py` | Stage 02 output, `HETUS_mapped_data.csv` | `household_interval_timeseries.csv` (wide), `person_daily_metabolic_totals.csv`, `household_daily_totals.csv` (diagnostic only, not read by any later stage); `household_interval_timeseries_long.csv` (long) only with `HETUS_WRITE_LONG=1`, and `activity_matrix.npz` only with `HETUS_SAVE_ACTIVITY_MATRIX=1` (Section 2.7) |
| 04 | `prepare_clustering_data.py` | `household_interval_timeseries.csv` | `prepared_clustering_data.csv` (energy series, 16 clustering features, and `DDV7` as an auxiliary column) |
| 05 | `clustering_analysis_global.py` | `prepared_clustering_data.csv` | `clustering_results.csv`, `cluster_summary.csv`, `categorical_feature_statistics.csv` (not used for the published results, see below), elbow and PCA figures, `Figures/cluster_energy_profiles_10min_combined.png` and its small-multiple version `Figures/cluster_energy_profiles_10min_panels.png` (Figure 1 of the article), console log |
| 06 | `clustering_country_day.py` | `prepared_clustering_data.csv` | `DayType_Analysis/`, `Country_Analysis/` (one set per country), `Country_DayType_Analysis/`, `Country_Analysis/country_comparison_summary.csv`, `Country_DayType_Analysis/country_daytype_combined_summary.csv`, `Country_DayType_Analysis/{working,non_working}_days_cross_country.csv`, figures |
| 07 | `statistical_validation.py` | `clustering_results.csv` and every per-stratum file from Stage 06 | `consolidated_anova_stats.csv`, `consolidated_chi2_stats.csv` (with Cramér's V) |
| 08 | `circular_stats_peak_time.py` | same file set as Stage 07 | `consolidated_circular_stats.csv` (circular mean peak time in clock time, circular standard deviation, and the number of household-days with no demand) |
| 09 | `same_diarists_coincidence.py` | `lu_data_at_home_with_dominant_activity.csv` | `same_activity_household_summary.csv` (working file, one row per household-day), `same_activity_by_diarists.csv`, `activity_combination_counts.csv`, `shared_activities_frequency.csv`, figure (Section 2.8) |
| 10 | `p_h_counting.py` | `person_daily_metabolic_totals.csv` | `diarists_per_household_summary.csv` (one row per household-day), figures |
| 11 | `visualize_cluster_drivers.py` | per-stratum files from Stage 06, `consolidated_chi2_stats.csv` | driver-distribution figures (no CSV) |

Stages 09 and 10 depend only on Stages 01 to 03 and can run in parallel with
Stages 04 to 08. They use activity codes and diarist counts only, and
`run_pipeline.sh` skips them when `SKIP_DIAGNOSTICS=1` is set. Stage 11
depends on Stage 06.

Stage 05 also tests the background variables of the global solution with
Pearson's chi-squared test and Cramér's V (`categorical_feature_statistics.csv`),
keeping the missing-value code in its tables. The published tests come from
Stage 07, which covers every solution and leaves missing values out. Two
superseded scripts are kept in `archive/` for reference and should not be
run: an earlier version of the global clustering, which Stage 05 replaces,
and Stage 07 without Cramér's V.

## 2. How the stages treat the data

### 2.1 Column names across national files

The national files are read one at a time and concatenated, which aligns
columns by exact name, so a variable delivered under another case in one file
(for instance `ddv1` instead of `DDV1`) would end up in a column of its own
and be lost. Stage 01 renames every column that differs from a canonical name
only in case or surrounding whitespace (`harmonise_column_names`) and prints
the renamed columns of each country. Before the slow per-diarist step it
prints the percentage of records with a valid code for each variable by
country (`report_variable_coverage`), so that a run can be stopped early if a
variable is missing.

### 2.2 The same diary day, and secondary code 999

A household-day (`HID`, `DIARY`) whose members at home kept their diaries on
different weekdays (`DDV1`), or on the same weekday in different months
(`DDV3`, before its recoding to quarters) or years (`DDV4`), is left out by
Stage 01, which prints the counts by country in classes below 50;
`HETUS_SAME_DAY_RULE=0` keeps every household-day. On the microdata the rule
leaves out 528 of 192,268 household-days. It cannot see a postponement by
whole weeks within one month, which the HETUS guidelines prescribe (a diary
is moved by 7, 14 or 21 days, to the same weekday), because the day of the
month (`DDV2`) is not in the scientific use files; the detectable cases with
the same weekday in another month bound the undetectable ones at well under
1% of the household-days with several diarists.

Secondary code 999 (other unspecified time use) counts as no secondary
activity in every country, and Stage 01 prints its share of the at-home slots
by country: the Dutch files use it to mark an absent secondary activity
(89.9% of the Dutch at-home slots, against 2.2% of the Italian and 0.05% or
less elsewhere). Stage 09 does not
count 999 as a valid code, as main or as secondary activity.

Stage 01 also recodes `DDV3` (month of the diary day) to the first month of
its quarter (1, 4, 7 and 10), and keeps only the diarist records with at
least one slot at home (`Wherep` = 1), so a diarist away from home all day is
not in the data.

### 2.3 Time and units

HETUS diary days run from 04:00 to 03:59 on the next calendar day: `Mact001`
is the activity from 04:00 to 04:09 and `Mact144` the activity from 03:50 to
03:59, so slot 0 of every `Household_Energy_W_*` series is 04:00. Stages 05,
06 and 08 convert slot positions to clock time as 04:00 plus 10 minutes per
slot, modulo 24 h and rounded to the minute, and figures keep the diary order
on the x axis (04:00 to 04:00) labelled in clock time.

The `Household_Energy_W_*` columns hold the mean power in W over each
10-minute slot. Daily energy is their sum times 10/60 h, in Wh.
`avg_peak_power_w` in `cluster_summary.csv` is the mean of each household-day's
highest 10-minute mean power, in W, and `daily_energy_sd_wh` the standard
deviation of daily energy.

### 2.4 Day type

Stage 06 classifies a household-day as a working day when `DDV7` (kind of
day) is 1 (ordinary work day) or 2 (ordinary school day) and as a non-working
day when it is 3 to 6 (day off, sick leave, vacation, other leave), and by
the weekday (`DDV1`: Monday to Friday working, Saturday and Sunday
non-working) when `DDV7` is missing or negative. `DDV7` is carried through
Stages 01 to 04 as an auxiliary column, not a clustering feature. It has no
valid values for DE, ES, IT and LU, where the weekday rule applies. The
documentation also lists EL among the countries that did not ask it, but the
Greek files contain it (Section 7). It is a person-level variable, and the
household value is that of the first-listed diarist (Section 5).

### 2.5 Background variables and non-response

Stage 04 recodes the code for not applicable (−1: job items for people
without a job, education and main activity for diarists under 15) to −98 and
every other negative code or empty cell to −99. Stage 07 leaves both out of
its tests and counts item non-response (−99) among the household-days an item
applies to. The labels of the variables follow the variable list of the
scientific use files: `DDV1` day of the week, `DDV3` month, `DDV6` employed or
student, `HHC3` persons aged under 7, `HHC4` persons aged 7 to 17, and `HHC5`
one, or two or more, persons aged 18 or over.

### 2.6 Clustering

Stages 05 and 06 cluster the 144 standardised power slots of each
household-day, after a principal component analysis that keeps 95% of the
variance at every level. The background variables do not enter the
clustering, so that their tests against the clusters are not circular;
`HETUS_CLUSTER_ON_SOCIO=1` adds them as one-hot features, for comparison only.
K is chosen by `KneeLocator` on the within-cluster sum of squares of K-means
with 10 starts, over 2 to 15 clusters for the global solution (8 when no knee
is found) and over 2 to 10 for the stratified ones (`min(4, K_max)` when no
knee is found), and the final partition is fitted with 20 starts. Every
export records how K was chosen (`k_selection`: knee or fallback), Stage 06
prints the curve of every stratum, and the elbow plot of Stage 05 labels a
fallback value as such. Stage 06 skips its duplicate first pass (the
`XX_ALL_DATA` files) unless `HETUS_RUN_ALL_DATA_PASS=1`, and `run_pipeline.sh`
accepts `START_STAGE=5` to run again from the clustering.

`HETUS_STABILITY=1` adds to Stage 05 the silhouette width on 10,000
household-days and the adjusted Rand index and cluster-wise Jaccard similarity
over `HETUS_STABILITY_REPS` (default 10) half-samples (`cluster_stability.csv`);
`tools/clustering_robustness.py` gives the same for every stratified solution
(Section 4).

### 2.7 Stage 03 as a sparse product

The power of a household-day in a slot is the sum of the appliance powers of
the distinct activity codes, main or secondary, of the diarists at home, so
the power of all household-days is a sparse product p = A w: A has one row per
household-day and slot and one column per activity code, with a 1 where the
code is in use at home, and w holds the powers of the mapping table. Stage 03
reads the diarist records once into arrays and computes every slot of every
household-day together, in a few minutes for HETUS 2010. The metabolic rate of
a slot is the sum of the rates of the diarists at home, and the person-level
attributes of a household-day are those of the first-listed diarist.

The former loop over household-days, slots and diarists is kept in
`pipeline/aggregate_household_loop_reference.py`, which writes to
`processed/stage03_loop_reference/`, and `tools/compare_stage03.py` compares
every value of the two (`test_stage03_fast.py`). The long file, which no stage
reads, is written only with `HETUS_WRITE_LONG=1`, and the daily totals are
computed in memory. `HETUS_SAVE_ACTIVITY_MATRIX=1` writes the matrix of codes
in use, the matrix of codes used as a main activity by at least one diarist at
home and the number of diarists at home using each code to
`activity_matrix.npz`, with the household-days of its row blocks in
`activity_matrix_households.csv`.

### 2.8 Activities shared at home (Stage 09)

A slot of a household-day is comparable when at least two distinct diarists
(`HID`, `PID`) are at home (`Wherep` = 1) with a valid activity code, and
shared when at least two of them record the same code as main or secondary
activity, each diarist counted once per code. `shared_activities_frequency.csv`
gives the household-days in which each code is shared and pools as "other"
the codes shared in fewer than 50 household-days. Stages 09 and 10 count
diarists as distinct persons within each household-day.

### 2.9 Peak times and the sample-coincident peak

The daily maximum of a household-day is often reached in several slots, since
activity-based power is piecewise constant. `pipeline/peaks.py` shares the
weight of a household-day equally among the slots at its maximum, and leaves
out household-days without any demand, which have no peak; Stage 08 reports
their number (`n_zero_demand`).

The sample-coincident peak of a group is the maximum of its mean profile.
The household-days of a group were observed on different dates, so it is a
property of the sample rather than the peak of a network serving those
households. It differs from the mean daily peak (`avg_peak_power_w`), which
averages each household-day's own maximum. Stage 06 prints both, for working
and non-working days, country by country.

### 2.10 Outputs of Stages 05 and 06

| File | Content |
|---|---|
| `cluster_summary.csv` | For each published group of the global solution: size, small clusters merged into it, mean daily energy and its standard deviation, mean daily peak and the circular mean of its time, the maximum of the mean profile and its clock time (`mean_profile_peak_w`, `mean_profile_peak_time`), and the modal category of each background variable |
| `cluster_mean_profiles.csv` | Mean profile of each global cluster (144 slots, W, slot 0 = 04:00) |
| `stratified_cluster_mean_profiles.csv` | The same for every cluster of every stratified solution, with K, `k_selection`, size, share, daily energy and both peaks, under the publication rules of Section 3 |
| `Country_DayType_Analysis/mean_profiles_country_daytype.csv` | Mean profile, daily energy, mean daily peak and sample-coincident peak for each country and day type, each country over both day types, each day type over all countries, and the whole sample |
| `country_comparison_summary.csv`, `country_daytype_combined_summary.csv`, `peak_power_daytype_comparison.csv` | Summaries by country and day type, with the sample-coincident peak |
| `Country_DayType_Analysis/country_daytype_profiles_small_multiples.png` | Working-day and non-working-day mean profiles, one panel per country, with the maximum of each profile marked |
| `cluster_stability.csv` (with `HETUS_STABILITY=1`) | Stability and separation of the global solution (Section 2.6) |

`pipeline/plot_country_cluster_profiles.py` draws the mean profiles of the
clusters of every country from `stratified_cluster_mean_profiles.csv` alone,
so it needs no microdata. `run_pipeline.sh` runs it after Stage 06, and it can
be run on its own with the path of an export file as argument. Clusters are
coloured by their size rank within the country, in a fixed order of eight
colours and grey from the ninth.

## 3. Publication rules

Eurostat's guidelines for publications based on its scientific use files
(Access to confidential data for scientific purposes, Guidelines for
publication, section 7.7: HETUS follows the EU-SILC rules of section 7.2)
require that results based on fewer than 20 observations, or on an item with
more than 50% non-response, are not published, that results based on 20 to
49 observations, or on an item with more than 20% non-response, are flagged,
that sample sizes in these two ranges are given only as "less than 20" and
"20 to 49", and that a sample size below 20 cannot be derived from other
published figures, such as row or column totals. `pipeline/disclosure.py`
applies the rules to every export file meant to leave the machine that holds
the microdata.

Clusters. Every cluster of fewer than 50 household-days is reported together
with the largest cluster of its solution in every export and figure
(`published_groups`): the row of the largest cluster gives the number of small
clusters merged into it (`n_small_clusters_merged`), and every published group
has at least 50 household-days, so every published size is exact. The cost is
that the mean profile of the largest group of a solution includes its small
clusters, so it is not the profile of the largest cluster alone.

Group means. Slot powers are whole watts, so the mean profile of a group of n
household-days is a vector of integers divided by n, which reveals n, and the
profiles and sizes of the strata let the sizes of their groups be estimated
by least squares. Every table of group means therefore passes `check_export`
before it is written: a row must not reveal a size below 50, and within a
stratum the published or recovered sizes must add up to the stratum total or
leave a remainder of at least 50.

Strata. Stage 06 publishes the household-days of every country, of every
country and day type and of each day type over all countries, so a stratum
below 50 could be derived from the others even if its own rows were withheld.
Stage 06 therefore stops with a message naming any country and day type with
1 to 49 household-days (`check_strata`; the smallest of HETUS 2010 has 946),
and the country can be left out with `HETUS_COUNTRIES`. Every summary writer
checks its size columns before it writes (`assert_sizes`).

Tests. Stage 07 withholds a test on fewer than 50 observations, since its
chi-squared statistic and V together give N, and a test on an item with more
than 50% non-response, and flags one with more than 20%
(`Item_Nonresponse_Pct`, `Publication_Class`). It gives the number of
observations only from 50 (`N_Class` otherwise) and does not export the
smallest expected count of a table, which with the published totals would give
the size of the smallest cluster or category; the console reports how many
tables have an expected count below five.

Console and figures. The console log of a run is a working file, like the
processed folder, and follows the same rules: Stage 10 pools the largest
numbers of diarists into one class of at least 50 household-days
(`pool_tail`) and gives no minimum or maximum, in the console and in its
figures, and Stage 05 reports the published groups in every printout and
figure of its categorical analysis, prints no table of shares by cluster and
category, and prints a share only where neither the count behind it nor the
rest of its group is below 20 (`share_text`). The diagnostic figures of
Stages 05 and 11 show the composition of published groups by category, which
for rare categories rests on few household-days, so they stay on the machine
with the log. `run_log*.txt` is ignored by git.

Sharing. `tools/collect_exports.py` gathers the files of a run that may leave
the machine: the aggregate exports, each tested again with the rules above,
the main figures, and the solution-level lines of a saved console log (PCA,
WCSS, the choice of K, the counts of the same-day rule in classes). It never
copies a working file (for instance `clustering_results.csv`, one row per
household-day), and its manifest lists what was copied, refused or missing.
`HETUS_MIN_N_EXPORT` (20), `HETUS_FLAG_N` (50) and `HETUS_ROUND_N` (10) hold
the thresholds, which should not be lowered for files that are shared or
published.

## 4. Checks on the microdata

Three scripts in `tools/` check results that the sensitivity analysis does
not cover. Each reads the processed folder of a run (the canonical run for
the article), runs in minutes on the machine that holds the microdata, and
writes aggregates only, under the rules of Section 3.

`paired_day_types.py` compares working and non-working days of the same
households. A household with at least one household-day of each type is
paired, its days of one type averaged, and for every country with at least 50
paired households it gives the change of the sample-coincident peak per
household, of the mean daily peak and of the daily energy, among all
household-days as in Stage 06 and among the paired households, with 95%
intervals from resampling households and Wilcoxon's signed-rank test on the
paired differences (`Country_DayType_Analysis/paired_daytype_comparison.csv`
and a figure; `--day-type ddv1` applies the weekday rule to every country).

`driver_robustness.py` repeats the tests of Stage 07 with Cramér's V corrected
for bias (Bergsma 2013), a 95% interval from resampling households rather than
household-days, V on one household-day per household, missing answers as a
category, and the number of adults within each number of diarists
(`driver_robustness.csv`). The rows of each solution are matched to the
household-days by their order and checked against their daily energy.

`clustering_robustness.py` gives the silhouette width and the half-sample
stability of Stage 05 for every stratified solution, and compares the global
K-means partition with a Gaussian mixture, K-means without PCA and Ward's
clustering on a subsample (`clustering_robustness.csv`).

They run after Stages 01 to 07, in one command that finds the processed folder
of the run, stops unless it holds the solutions of Stages 05 and 06, runs the
checks and collects their results (only these) for sharing:

```bash
python3 tools/microdata_checks.py --bundle ~/hetus_gsa/bundle   # the run the bundle was built from
python3 tools/microdata_checks.py --processed "/path/to/processed" --out exports_checks
```

Each script also runs on its own with `--processed FOLDER` or `--bundle BUNDLE`
(else the folder of `pipeline/paths.py`), and `tools/collect_exports.py
--checks` collects their results only. A folder without the solutions stops
the scripts with a message saying what is missing, and the collector refuses
an empty or unreadable table. `run_folder.py` holds the shared lookup and
checks of the processed folder.

`pca_summary.py` prints the principal components of the global clustering as
the article reports them: the components that 80, 90 and 95% of the variance
need, the share of the first five, and the window of the day of each
(`python3 tools/pca_summary.py --bundle ~/hetus_gsa/bundle`).

Tests: `test_paired_day_types.py`, `test_driver_robustness.py` and
`test_clustering_robustness.py`, on synthetic data with known answers, and
`test_microdata_checks.py`, which runs Stages 01 to 07 on synthetic raw files
in which most households keep a weekday and a weekend diary, then the one
command as a user runs it, and the stops on an incomplete folder.

## 5. Design choices that constrain interpretation

Person-level attributes come from the first-listed diarist. Stage 03 sets
`household_attrs = household_day_data[extra_cols].iloc[0]`, so `INC1`, `INC2`,
`INC4_1`, `IND6_1`, `IND22_1`, `IND44`, `DDV6` and `DDV7` on a household row
belong to one member (SUF person identifiers are random), the first listed
among the diarists at home at least once. This is stated in the article and
limits how person-level drivers can be read.

Hungary, the Netherlands and Norway collected one diary per household, so
their household profiles describe one person. The article keeps them in all
analyses and flags them wherever they affect a comparison.

## 6. The article's results and the files that support them

The files are in `outputs/`, whose README describes its folders: the
canonical run of 20 November 2026 (version 1.1.0 on the HETUS 2010
microdata), the checks on the microdata of 26 November 2026 (Section 4) and
the uncertainty and sensitivity analysis of 4,096 runs (`docs/GSA.md`).
Section, table and figure numbers are those of the article, and S numbers
those of its Supporting Information.

| Claim (section) | Source file in `outputs/` | Value |
|---|---|---|
| Household-days analysed and the same-day rule (2.1, 2.7, Table 1) | `pipeline/country_comparison_summary.csv`; `pipeline/run_log_extract.txt` (`[same-day rule]` lines) | 191,740 household-days; 528 of 192,268 left out |
| Household-days with two or more diarists by country (Table 1) | `checks/driver_robustness.csv` (rows `HHC5 \| diarists 1` of the country solutions, counts rounded to ten) | 34% (PL) to 71% (EL), 44% overall |
| Mean power and daily energy (2.7) | `pipeline/cluster_summary.csv` (size-weighted mean of `avg_daily_energy_wh`) | 99 W, 2.38 kWh |
| Diarist coincidence (2.8) | `pipeline/same_activity_by_diarists.csv`, `activity_combination_counts.csv`, `shared_activities_frequency.csv` | mean 70.4% over 84,351 household-days, 68.7 to 90.1% by number of diarists; 89.8, 7.8 and 2.4% of the shared pairs; sleep 4.05 million, television 0.85 million, eating 0.57 million |
| Principal components (3.2) | `pipeline/run_log_extract.txt`; `checks/pca_summary.txt` | 91 components at 95% (68 to 106 in the stratified solutions), 40 and 66 at 80 and 90%; first five 8.23, 7.22, 4.91, 4.61 and 3.95% |
| Elbow, knee and fallbacks (3.3, 4.1, S9.4, Figure S11) | `pipeline/run_log_extract.txt`; `pipeline/stratified_cluster_mean_profiles.csv` (`k`, `k_selection`) | WCSS 24.8 to 18.5 million; knee at K = 8; fallback K = 4 in 16 of the 47 stratified solutions |
| Small clusters reported with the largest of their solution (3.4, 4.3) | `pipeline/stratified_cluster_mean_profiles.csv` (`n_small_clusters_merged`) | 45 of the 233 stratified clusters |
| Tests withheld or flagged (3.4) | `pipeline/consolidated_chi2_stats.csv` (`Publication_Class`) | 3 withheld (household income, Serbia), 5 flagged |
| Global clusters: sizes, energy, peaks, modal categories (4.1, Table 4) | `pipeline/cluster_summary.csv` | 8 clusters of 53 to 114,663 household-days |
| Mean profiles and sample-coincident peaks of the clusters (4.1, Figure 1) | `pipeline/cluster_mean_profiles.csv`, `cluster_summary.csv` | |
| Circular statistics of the peak time (4.1, Table 5) | `pipeline/consolidated_circular_stats.csv` | weighted mean SD 4.69 h; 469 household-days without demand |
| Stability and separation of the global solution (4.1) | `pipeline/cluster_stability.csv` | ARI 0.82 (0.67 to 0.92), silhouette 0.16, mean Jaccard 0.41 to 0.92 |
| Share of the retained variance between clusters (4.1) | `pipeline/run_log_extract.txt` (WCSS at K = 8) | about 21%, 1 - WCSS / (0.95 x 144 x 191,740) |
| Stability of the stratified solutions, other methods (3.5, 4.1, S9.3) | `checks/clustering_robustness.csv` | ARI 0.60 to 0.95 (median 0.81); without PCA 0.90, Ward 0.40, Gaussian mixture 0.04 |
| ANOVA (4.1, 4.2) | `pipeline/consolidated_anova_stats.csv` | F = 45,629.2 (global), 45,863.6 (working), 38,214.8 (non-working) |
| Day types: sizes and K (4.2) | `pipeline/mean_profiles_country_daytype.csv` (`n`); `pipeline/stratified_cluster_mean_profiles.csv` | 100,046 and 91,694 household-days; K = 4 (fallback) and 5 |
| Sample-coincident and mean daily peaks by country and day type (4.2, Table 6, Figure 2) | `pipeline/mean_profiles_country_daytype.csv`, `peak_power_daytype_comparison.csv` | rise in 15 of 15 countries, median 18.5% |
| The same households on both day types (4.2, S9.1) | `checks/paired_daytype_comparison.csv`, `paired_daytype_comparison_ddv1.csv` | 57,850 households in 12 countries; 22.8% (20.7 to 25.1) pooled |
| Countries: K, energy, peaks and their times (4.3, Figure 3) | `pipeline/country_comparison_summary.csv`, `country_daytype_combined_summary.csv` | |
| Recurring profile shapes in the national solutions (5.1, Figure S13) | `pipeline/stratified_cluster_mean_profiles.csv` | |
| Associations with the background variables (4.4, Tables 8 and 9) | `pipeline/consolidated_chi2_stats.csv` (Chi-squared, plain V); `checks/driver_robustness.csv`, `driver_summary.csv` (corrected V, household intervals, one household-day per household, missing answers as a category, number of diarists, number of adults within each number of diarists) | number of adults 0.177 (0.172 to 0.181) on the global solution |
| Outputs over the runs and percentiles of the canonical run (4.5, Table 10) | `gsa/results/summary.csv`; `gsa/share/gsa_outputs.csv` | |
| Total, first-order and OT indices, seeds (4.5, Figure 4, S5, S6) | `gsa/results/totals.csv`, `indices.csv`, `seeds.csv` | |
| Variance budget (4.5, S8) | `gsa/results/budget.csv`, `first_order_sums.csv`, `totals_check.csv` | |
| Convergence (4.5, S7) | `gsa/results/convergence_indices.csv`, `convergence_totals.csv` | |
| Agreement with the measured profiles (4.5, Table 11, Figure 6) | `gsa/results/validation_metrics.csv`, `profile_bands.npz` | |
| National peak times over the runs (4.3, 5, 6) | `gsa/results/findings_over_runs.csv` (`peak time`), from `tools/findings_over_runs.py` | Estonia, the Netherlands, Norway and the United Kingdom between 15:00 and 23:00 in 99 to 100% of the runs (median 18:40), later than the others in 94%; Belgium, Greece, Hungary, Poland, Serbia and Spain at midday in 93 to 100% of the runs below 50 W of lighting; Finland, Italy and Luxembourg late in 68 to 79% of those |
| Rise of the sample-coincident peak by country over the runs (4.2, 5, 6) | `gsa/results/findings_over_runs.csv` (`day-type rise`) | median 10 of the 15 countries per run (3 to 14), all 15 in 4.5% of the runs; Hungary 98%, Greece 93% |
| Move of the peak between the day types over the runs (4.2, 6) | `gsa/results/findings_over_runs.csv` (`peak move`) | France 81%, Belgium, Italy and Luxembourg 52 to 65%, Estonia and Finland about a third |
| Evening-to-midday ratio of Belgium beside Y11 (3.8, S2) | `gsa/results/findings_over_runs.csv` (`evening/midday`) | median 0.94 (0.81 to 1.46); rank correlation with Y11 0.72 |
| Interactions among the factors (4.5, S8.2) | `gsa/results/budget.csv`, `totals.csv` | 1 to 7% of the variance of Y5 to Y8, 12 to 37% of the others |
| Bands of energy and sample-coincident peak by country (4.3, Table 7, S2) | `gsa/results/country_bands.csv` | 2.38 kWh (runs 1.82 to 4.99), 236 W (runs 145 to 355) |
| Country code mapping, exclusion of Germany | author confirmation | Verified |
| `INC4_1` categories | Eurostat (pers. comm., 2026) | Eight categories, not the five in the published list |
| `IND44` meaning | SUF Annex 2 | Permanent or fixed-term contract (employees only, not collected in NO) |

The aggregate files in `outputs/` contain no microdata. Every one of them
passed the publication rules of `pipeline/disclosure.py` (Section 3) before it
left the machine that holds the microdata.

## 7. Notes on the data documentation

`INC4_1` (main activity status) has eight categories in the data: 1 employed
full-time, 2 employed part-time, 3 on leave, 4 unemployed, 5 pupil, student,
further training or unpaid traineeship, 6 in retirement or early retirement or
has given up business, 7 fulfilling domestic tasks, 8 other person. Missing
codes are −6 and −9 only. The published list shows five categories; the
eight are confirmed by Eurostat (personal communication, 2026). `INC4_1` was
not collected in Luxembourg, and only four categories occur for the
Netherlands.

`IND44` is the permanent or fixed-term contract variable (employees only, not
collected in Norway). Citizenship is `IND42_1`, which is not used.

`DDV7` (kind of day) is asked of persons who are employed or students
(`DDV6` = 1, diary question 6a, "Are you employed or a student?").
Its codes are 1 ordinary work day, 2 ordinary school day, 3 day off, 4 sick
leave, 5 vacation and 6 other leave, with −1 not applicable and −6 to −9 for
not asked, refusal, don't know and not available. The SUF documentation
states that it was not asked in DE, EL, ES, IT and LU, but the Greek microdata
contain it (41% of diary records valid, with days off on 28% of weekend
records), so in practice it is missing for DE, ES, IT
and LU only. Estonia merges work and school days in code 1, as documented, and
never uses code 3: its days off carry codes 4 to 6 (38.9% of weekend records,
against 11.8% of weekday records). Since Stage 06 treats codes 3 to 6 alike,
the Estonian day types are not affected.

`Wherep` has 13 aggregated codes in the scientific use files, which the
documentation does not list (the 2008 guidelines code home as 11, not 1).
Their content on the microdata (`check_codes.py`, 15 countries pooled) fixes
their meaning: 1 home (75.0% of slots, 47% of them asleep, no travel), 2 a
weekend home or holiday apartment, 3 the workplace or school (84% paid work),
4 other people's homes, 5 restaurants, cafes and pubs (55% eating), 6 shops
and markets, 7 hotels and campsites (56% asleep), 8 to 12 travel (80 to 96%
travel codes) and 13 other or unspecified locations (5.3% of slots). The
German file codes every slot that is not travel as 13, which is why German
household-days cannot be used.

`HHQ6c` is the number of television sets, top-coded at one (0 none, 1 one or
more), while the other appliance items of `HHQ6` code 1 yes and 2 no. The
numbers of computers and mobile phones (`HHQ6o_1`, `HHQ6m_1`) are not in the
scientific use files, and `HHQ6p` is the number of cars or vans. `HHC5`
(persons aged 18 or over) takes the values 1 and 2 only (2 for two or more),
`HHC3` and `HHC4` (persons aged under 7 and 7 to 17) 0 to 2.

The files hold fewer records than Annex 1 of the anonymisation guide for
Finland (7,453 against 7,480), France (27,699 against 27,903), Poland (76,657
against 78,759) and the United Kingdom (16,078 against 16,118): exactly the
countries for which the variable list notes that some diarists have no person
weight (`WGHT2`), those without an individual interview in Finland, France and
the United Kingdom, and those under 15 in Poland. Every record of the files
has a person weight, so these diaries were left out of the release. Poland's
share of diarists aged 10 to 17 is accordingly 2.5%, close to Serbia's 3.1%
(diarists aged 15 or over), against 6 to 17% elsewhere except France (2.7%).
The diary dates (`DDV3`, `DDV4`) also differ from the fieldwork years of
Annex 1 for Belgium (January 2013 to January 2014, against 2012/2013),
Luxembourg (2014, against 2014/2015), Poland (2013, against 2012/2013) and
Romania (September 2011 to September 2012, against 2010/2011).

Section 4 of the anonymisation guide calls `HHQ9_1` the personal income and
`IND13_1` the household income. Its Annex 2, which the pipeline follows, gives
`HHQ9_1` as the household's net monthly income band and `IND13_1` as the
income from the main job.

The Stage 01 coverage table also shows variables with no valid values in
some countries: `DDV6` in ES and LU, `HHQ5` in BE, ES, FI and PL, `HHQ9_1` in
ES, HU, IT and NL, `INC4_1` in LU, `IND22_1` in NL and `IND44` in NO.

Hungary, the Netherlands and Norway collected one diary per household (SUF
Annex 1).
