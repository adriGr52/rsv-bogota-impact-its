"""Runs the 26 scripts of this repository in order, each one as a separate process with the same Python interpreter.

Parameters
    --data                  weekly aggregated analysis table (CSV)
    --births                weekly aggregated series of live births (CSV)
    --record-rule-variants  external CSV required by 3_diagnostics_sensitivity/04_sensitivity_table.py
    --out                   root folder for the outputs
Each script receives only the parameters it takes. The name, the duration and the exit code of each script are shown;
the run stops at the first script that fails.
"""

import argparse, subprocess, sys, time
from pathlib import Path

SCRIPTS = [
    ("0_cohort_denominators/01_cohort_denominators.py", ["data", "births", "out"]),
    ("1_main_model/01_model_p_coefficients.py", ["data", "out"]),
    ("1_main_model/02_cumulative_impact.py", ["data", "out"]),
    ("1_main_model/03_fitted_vs_counterfactual.py", ["data", "out"]),
    ("1_main_model/04_model_a.py", ["data", "out"]),
    ("1_main_model/05_joint_tests.py", ["data", "out"]),
    ("1_main_model/06_collinearity.py", ["data", "out"]),
    ("1_main_model/07_crude_rates.py", ["data", "out"]),
    ("2_controls_placebo_forecast/01_control_group_models.py", ["data", "out"]),
    ("2_controls_placebo_forecast/02_additional_control_groups.py", ["data", "out"]),
    ("2_controls_placebo_forecast/03_controlled_series.py", ["data", "out"]),
    ("2_controls_placebo_forecast/04_placebo_in_time.py", ["data", "out"]),
    ("2_controls_placebo_forecast/05_out_of_sample_forecast.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/01_residual_diagnostics.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/02_dispersion.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/03_influential_weeks.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/04_sensitivity_table.py", ["data", "record-rule-variants", "out"]),
    ("3_diagnostics_sensitivity/05_shifted_cutpoints.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/06_uncertainty_intervals.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/07_gap_by_period.py", ["data", "out"]),
    ("3_diagnostics_sensitivity/08_cohort_denominator.py", ["data", "out"]),
    ("4_rates_and_bootstrap/01_rate_models_cohort_denominators.py", ["data", "out"]),
    ("4_rates_and_bootstrap/02_block_bootstrap_five_series.py", ["data", "out"]),
    ("4_rates_and_bootstrap/03_placebo_and_forecast_rates.py", ["data", "out"]),
    ("4_rates_and_bootstrap/04_non_eligible_group_as_covariate.py", ["data", "out"]),
    ("5_tables_figures/01_tables_and_figures.py", ["data", "out"]),
]


def read_args():
    """Command-line arguments: the two weekly tables, the external input of one script and the root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Runs the 26 scripts in order.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument(
        "--births", default="data/weekly_live_births.csv", help="weekly aggregated series of live births (CSV)"
    )
    ap.add_argument(
        "--record-rule-variants", required=True, help="external input of 04_sensitivity_table.py (no default)"
    )
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


def main():
    args = vars(read_args())
    here = Path(__file__).resolve().parent
    for script, params in SCRIPTS:
        cmd = [sys.executable, str(here / script)]
        for p in params:
            cmd += ["--" + p, args[p.replace("-", "_")]]
        print(f"[run_all] start {script}", flush=True)
        t0 = time.time()
        code = subprocess.run(cmd).returncode
        print(f"[run_all] end {script} | {time.time() - t0:.1f} s | exit code {code}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
