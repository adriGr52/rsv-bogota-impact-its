# RSV immunization in Bogotá: population impact on acute respiratory infections in infants (analysis code)

Analysis code for the article on the population impact of the hybrid respiratory syncytial virus (RSV) prevention
strategy of Bogotá, Colombia (maternal RSVpreF vaccination and nirsevimab), on all-cause acute respiratory infection
(ARI) events in infants under 1 year. The study is an interrupted time series analysis of weekly aggregated counts.
The reference of the article will be added here when it is published.

## What this repository contains

- The code of the statistical analysis: 26 Python scripts in six blocks, and `run_all.py`, which runs them in order.
- No data. The scripts read three tables of weekly aggregated counts, with one row per epidemiological week, that
  are not distributed with the code (see "Input data").
- The code that builds those weekly tables from the surveillance and vital statistics records is not part of this
  repository.

Some tables and figures of the article come from analyses that are not part of this code (for example, those on
immunization coverage and on laboratory-confirmed RSV). In turn, the scripts compute some quantities that are not
reported in the article.

## Requirements

Python 3.13.5 and the packages listed in `requirements.txt`: NumPy 2.5.3, pandas 2.3.2, SciPy 1.17.0,
statsmodels 0.14.6, matplotlib 3.10.8, openpyxl 3.1.5 and Pillow 11.3.0. These are the versions used for the analysis.

## Input data

Three CSV files. None of them is included in this repository.

| Parameter | File |
|---|---|
| `--data` | Weekly analysis table: one row per epidemiological week, from week 1 of 2023 to week 45 of 2026 (202 weeks). |
| `--births` | Weekly series of live births. The scripts use its weeks of 2018 to 2022 to build birth-cohort denominators. |
| `--record-rule-variants` | Results of the main model computed from weekly counts built under two alternative rules for selecting records. This file is not produced by this code and cannot be recomputed from the analysis table; it feeds two rows of the sensitivity table. |

Columns of the analysis table that the scripts use:

| Column | Content |
|---|---|
| `anio`, `semana` | Epidemiological year and week. |
| `fec_inicio_SE` | Date on which the epidemiological week starts. |
| `nv_semanales` | Live births of the week. |
| `log_nv` | Natural logarithm of `nv_semanales`; offset of the main model. |
| `tiempo_centrado` | Time index of the week; linear trend. |
| `pre_post_RSVpreF`, `t_postRSVpreF` | Indicator of the weeks from the start of maternal RSVpreF vaccination (epidemiological week 47 of 2025) and number of weeks since that start. |
| `pre_post_Nirsevimab`, `t_postNirsevimab` | The same two terms for nirsevimab (from epidemiological week 9 of 2026). |
| `sin_52`, `cos_52`, `sin_26`, `cos_26` | Fourier terms with periods of 52 and 26 weeks. |
| `hosp_general_<g>`, `uci_<g>`, `consulta_ext_<g>` | Weekly counts of all-cause ARI events: general hospitalizations, intensive care admissions and outpatient visits. `<g>` is the age group: `lt1a` (under 1 year), `1a` (12 to 23 months) or `2a4a` (2 to 4 years). |
| `muertes_591_lt1a` | Weekly count of ARI deaths in infants under 1 year. |

The counts are healthcare events, not unique children. The table may have other columns; the scripts do not read them.

Columns used of the weekly series of live births: `anio`, `semana`, `fec_inicio_SE` and `nv` (live births of the week).

Columns of the file of record-rule variants: `variante` (V1 or V2), `desenlace` (outcome), `RRR`, `rrr_lo` and
`rrr_hi` (relative reduction and its 95% interval), and `pct|t_postRSVpreF` and `p|t_postRSVpreF` (weekly percentage
change of the RSVpreF trend term and its p-value).

## How to run

```
pip install -r requirements.txt
python run_all.py --data data/analysis_table.csv --births data/weekly_live_births.csv --record-rule-variants data/record_rule_variants.csv --out outputs
```

`--data`, `--births` and `--out` have the default values shown above; `--record-rule-variants` has no default.
`run_all.py` runs the 26 scripts in order, each one as a separate process, and stops at the first one that fails.

A complete run takes about 15 to 17 minutes on a computer with 12 processors. Three scripts of block 4 distribute the
bootstrap refits over min(10, number of processors - 2) worker processes; the results do not depend on the number of
processes. The random number generators use fixed seeds (20260604, and 20260605 for the prediction intervals), so a
new run writes the same results.

Each script can also be run on its own, with `--data` and `--out` (and the other parameter it takes, if any), after
the scripts whose outputs it reads. The header of every script describes what it does, its method and parameters,
the columns it uses and the files it reads and writes.

## Scripts

| Script | What it does |
|---|---|
| `0_cohort_denominators/01_cohort_denominators.py` | Weekly rolling birth-cohort denominators of four age groups. |
| `1_main_model/01_model_p_coefficients.py` | Main model (Model P): negative binomial segmented regression with a log offset of weekly live births; coefficients, covariance matrices and net trends. |
| `1_main_model/02_cumulative_impact.py` | Cumulative impact under Model P: observed versus counterfactual totals, events averted and relative reduction. |
| `1_main_model/03_fitted_vs_counterfactual.py` | Model-based contrast: fitted versus counterfactual series. |
| `1_main_model/04_model_a.py` | Model A (Model P without the two nirsevimab terms), next to Model P. |
| `1_main_model/05_joint_tests.py` | Joint Wald tests of the intervention terms and test of the cumulative effect. |
| `1_main_model/06_collinearity.py` | Collinearity of the intervention terms of Model P. |
| `1_main_model/07_crude_rates.py` | Crude events, rates and rate ratios by year, epidemiological weeks 1 to 45. |
| `2_controls_placebo_forecast/01_control_group_models.py` | The same model in children aged 2 to 4 years and in infants under 1 year, without offset. |
| `2_controls_placebo_forecast/02_additional_control_groups.py` | The same model in children aged 1 year and 1 to 4 years. |
| `2_controls_placebo_forecast/03_controlled_series.py` | Controlled interrupted time series: counts of infants under 1 year with a control age group as the offset. |
| `2_controls_placebo_forecast/04_placebo_in_time.py` | Placebo in time: fictitious cut-points one year before the real ones. |
| `2_controls_placebo_forecast/05_out_of_sample_forecast.py` | Out-of-sample forecast with the pre-intervention weeks. |
| `3_diagnostics_sensitivity/01_residual_diagnostics.py` | Residual diagnostics. |
| `3_diagnostics_sensitivity/02_dispersion.py` | Overdispersion and results under four values of the dispersion parameter. |
| `3_diagnostics_sensitivity/03_influential_weeks.py` | Influence measures, leave-one-week-out refits and exclusion of blocks of weeks. |
| `3_diagnostics_sensitivity/04_sensitivity_table.py` | Sensitivity table of the main model, one change at a time. |
| `3_diagnostics_sensitivity/05_shifted_cutpoints.py` | Model P refitted with shifted cut-points. |
| `3_diagnostics_sensitivity/06_uncertainty_intervals.py` | Five kinds of 95% interval for the counterfactual and the relative reduction, including the block bootstrap of the residuals. |
| `3_diagnostics_sensitivity/07_gap_by_period.py` | Gap between observed and counterfactual by calendar month and by stretch of the post-intervention period. |
| `3_diagnostics_sensitivity/08_cohort_denominator.py` | Alternative denominator: rolling birth cohort instead of the live births of the week. |
| `4_rates_and_bootstrap/01_rate_models_cohort_denominators.py` | Rate models with birth-cohort denominators for infants under 1 year and for the age groups not eligible for the interventions; crude rates and rate ratios. |
| `4_rates_and_bootstrap/02_block_bootstrap_five_series.py` | Paired residual block bootstrap of the rate models in five series and comparison between infants under 1 year and each non-eligible age group. |
| `4_rates_and_bootstrap/03_placebo_and_forecast_rates.py` | Placebo in time and out-of-sample forecast of the rate models. |
| `4_rates_and_bootstrap/04_non_eligible_group_as_covariate.py` | Model of infants under 1 year with a non-eligible age group as a covariate. |
| `5_tables_figures/01_tables_and_figures.py` | Excel workbooks and figures, built from the outputs of the other scripts. |

## Outputs

Each script writes to `<out>/<block>/<script name>/`. A complete run writes 303 files: 272 CSV tables, two Excel
workbooks (`tables_main_text.xlsx`, with 2 sheets, and `tables_supplement.xlsx`, with 30 sheets) and 13 figures in
29 files (PDF and PNG, and TIFF for two of them).

The names of the output files and of their columns, and most labels inside the tables, are in Spanish. The words and
codes that appear most often:

| In the outputs | Meaning |
|---|---|
| `desenlace`: `hospitalizacion`, `uci`, `consulta` | Outcome: general hospitalization, intensive care admission, outpatient visit. |
| `observado`, `ajustado`, `contrafactual`, `evitados` | Observed, fitted, counterfactual and averted events. |
| `RRR` | Relative reduction, in percent: 100 x (counterfactual - observed) / counterfactual. |
| `ic_inf`, `ic_sup` | Lower and upper limits of the 95% interval. |
| `brecha` | Gap between observed and counterfactual. |
| `tasa`, `razon` | Rate, ratio. |
| `anio`, `semana`, `SE` | Year, week, epidemiological week. |
| `nv`, `denominador`, `cohorte` | Live births, denominator, birth cohort. |
| `coeficientes`, `covarianza`, `tendencia` | Coefficients, covariance matrix, trend. |
| `extracciones`, `replicas` | Coefficient draws, bootstrap replicates. |
| `sensibilidad`, `pronostico`, `tramo` | Sensitivity, forecast, stretch of the post-intervention period (T1 to T4). |
| `formateada` | Formatted table. |
| `P`, `A` | Main model (infants under 1 year, offset: log of the live births of the week), and the same model without the two nirsevimab terms. |
| `L`, `C`, `C1`, `C14` | Models without offset: infants under 1 year (`L`) and children aged 2 to 4 years (`C`), 12 to 23 months (`C1`) and 1 to 4 years (`C14`). In block 4, `C`, `C1` and `C14` are rate models with birth-cohort denominators. |
| `K`, `K1`, `K14` | Infants under 1 year with the log count of a control age group as the offset (2 to 4 years, 1 year, 1 to 4 years). |
| `Kc` | Infants under 1 year with the log count of children aged 2 to 4 years as a covariate. |
| `LN`, `L52` | Rate models of infants under 1 year: offset log of the live births of the week (`LN`) or of the cohort born in the previous 52 weeks (`L52`). |
| `I1` to `I5` | Five kinds of interval (see `3_diagnostics_sensitivity/06_uncertainty_intervals.py`). |
| Periods `a`, `b`, `c` | Epidemiological week 47/2025 to 45/2026; weeks 1 to 45 of 2026; week 47/2025 to 31/2026. |

In the formatted tables (`*_formateada.csv` and the sheets built from them), the superscript marks refer to the
notes of the tables of the article.

## License

No license has been assigned yet. Until one is added, the code is published for consultation and for verification
of the analysis.

## Contact

For questions about the code, please open an issue in this repository.
