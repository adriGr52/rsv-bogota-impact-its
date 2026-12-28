"""Tables and figures: builds the Excel workbooks and draws the figures from the saved outputs of the analysis scripts.

What it does
    It fits no model and repeats no bootstrap. It reads tables written by the scripts of blocks 1 to 4 (and, for one
    figure, the weekly analysis table) and writes:
    - tables_main_text.xlsx, two formatted sheets that carry only the table (header row in bold and the rows below):
      rates_by_year, the descriptive table of rates by year, and cumulative_impact, the table of cumulative impact
      (observed events, counterfactual events, cumulative relative reduction and events averted, each with its
      block-bootstrap interval), assembled here from the table of uncertainty intervals and the observed totals of
      the bootstrap table;
    - tables_supplement.xlsx, 30 sheets: model_P_coefficients, the formatted table of intervention coefficients (only
      the table), and 29 sheets that carry, cell by cell, CSV tables written by the analysis scripts;
    - 13 figures in 29 files, in figures/: the main figure (PDF, TIFF with LZW compression and PNG, both at 600 dpi),
      the figure of the series of infants under 1 year (PNG at 300 dpi, PDF, and TIFF and PNG at 600 dpi) and eleven
      more (PNG at 300 dpi and PDF each).
    Every cell is written as text, in Arial 10, with the header row in bold. In the sheets and in the formatted
    tables "Outpatient visits" is written as "Outpatient/emergency visits". The figure labels are constants of this
    script (table PZ).
    Some tables and figures of the article are not produced here, because they come from analyses that are not part
    of this code.

Columns used
    Analysis table: fec_inicio_SE, pre_post_RSVpreF, pre_post_Nirsevimab, nv_semanales, hosp_general_lt1a, uci_lt1a
    and consulta_ext_lt1a (two-band figure only).

Reads
    --data  weekly analysis table (CSV)
    <out>/1_main_model/
        01_model_p_coefficients/coeficientes_intervencion_formateada.csv;
        03_fitted_vs_counterfactual/contraste_modelado_formateada.csv; 04_model_a/modelos_P_A_formateada.csv;
        05_joint_tests/pruebas_conjuntas_formateada.csv; 06_collinearity/colinealidad_formateada.csv;
        07_crude_rates/tasas_crudas_formateada.csv
    <out>/2_controls_placebo_forecast/
        03_controlled_series/comparacion_controlada.csv, razon_semanal_K.csv and impacto_controlado.csv;
        04_placebo_in_time/placebo_vs_real.csv, placebo_principal.csv, placebo_segundo.csv and placebo_crudo.csv;
        05_out_of_sample_forecast/errores_fuera_de_muestra.csv and cobertura_y_MAPE_pronostico_2025.csv
    <out>/3_diagnostics_sensitivity/
        01_residual_diagnostics/residuos_semanales.csv and acf_pacf.csv; 02_dispersion/dispersion_formateada.csv;
        03_influential_weeks/influencia_semanal.csv, excluir_una_semana.csv and excluir_bloques.csv;
        04_sensitivity_table/sensibilidad_formateada.csv; 05_shifted_cutpoints/comparacion_cortes.csv;
        06_uncertainty_intervals/intervalos_incertidumbre.csv, incertidumbre_formateada.csv and
        bandas_semanales.csv; 07_gap_by_period/brecha_por_periodo.csv;
        08_cohort_denominator/tasas_crudas_denominador_cohorte.csv
    <out>/4_rates_and_bootstrap/
        01_rate_models_cohort_denominators/series_semanales_tasas.csv, tasas_crudas_por_mes.csv,
        brecha_por_mes_grupos.csv and tasas_crudas_y_razones.csv;
        02_block_bootstrap_five_series/rrr_bootstrap.csv, grupos_en_tasas_formateada.csv,
        diferencia_entre_grupos.csv and brecha_por_tramo.csv;
        03_placebo_and_forecast_rates/placebo_vs_real_tasas.csv and pronostico_tasas.csv;
        04_non_eligible_group_as_covariate/covariable_vs_real.csv

Writes, in <out>/5_tables_figures/01_tables_and_figures/
    tables_main_text.xlsx (sheets rates_by_year and cumulative_impact)
    tables_supplement.xlsx (30 sheets)
    figures/: figure_main_three_groups (.pdf, .tif, .png); and, as .png and .pdf, figure_two_uncertainty_bands,
        figure_cohort_denominator, figure_controlled_ratio, figure_residuals_model_P, figure_residuals_model_Kc,
        figure_influence_model_P, figure_influence_model_Kc, figure_gap_by_month, figure_infants_under_1_year
        (also .tif and _600dpi.png), figure_children_2_to_4_years, figure_children_12_to_23_months,
        figure_children_1_to_4_years

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import io, csv, argparse
from pathlib import Path
import numpy as np, pandas as pd
import openpyxl
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder of the outputs."""
    ap = argparse.ArgumentParser(description="Tables and figures built from the saved outputs of the analysis scripts.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


a_ = read_args()
fT = Path(a_.data)
ROOT = Path(a_.out)
PAQ = ROOT / "5_tables_figures" / "01_tables_and_figures"
RT = dict(float_precision="round_trip")
MENOS = "\u2212"


def leer_csv(p):
    """Returns the rows: the encoding and the separator are detected, not assumed."""
    b = Path(p).read_bytes()
    bom = b[:3] == b"\xef\xbb\xbf"
    t = b.decode("utf-8-sig" if bom else "utf-8")
    cab = t.split("\n", 1)[0]
    cnt = {s: cab.count(s) for s in ",;\t|"}
    sep = max(cnt, key=cnt.get)
    f = list(csv.reader(io.StringIO(t, newline=""), delimiter=sep, quotechar='"', strict=True))
    assert f and all(
        len(r) == len(f[0]) for r in f
    ), f"{Path(p).name}: rows with a different number of columns with separator {sep!r}"
    assert len(f[0]) > 1 or cnt[sep] == 0
    return f


def df(rel):
    return pd.read_csv(ROOT / rel, **RT)


# pieces written by this script: code (the name of the sheet or of the figure), action, input table (under --out),
# output file, sheet and figure labels in English (items separated by " || ")
PZ = [
    dict(
        codigo="rates_by_year",
        accion="tabla_formato",
        entrada="1_main_model/07_crude_rates/tasas_crudas_formateada.csv",
        destino="tables_main_text.xlsx",
        hoja="rates_by_year",
        rotulos_en="",
    ),
    dict(
        codigo="cumulative_impact",
        accion="tabla_nueva",
        entrada="3_diagnostics_sensitivity/06_uncertainty_intervals/intervalos_incertidumbre.csv",
        destino="tables_main_text.xlsx",
        hoja="cumulative_impact",
        rotulos_en="",
    ),
    dict(
        codigo="figure_main_three_groups",
        accion="figura_nueva",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_main_three_groups",
        hoja="",
        rotulos_en="bloque_A=A. Infants aged <1 year (target population) || bloque_B=B. Children aged 12–23 months (negative control) || bloque_C=C. Children aged 2–4 years (negative control) || fila_1=General hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad_A=per 1,000 live births || unidad_B=per 1,000 children aged 12–23 months || unidad_C=per 1,000 children aged 2–4 years",
    ),
    dict(
        codigo="model_P_coefficients",
        accion="tabla_formato",
        entrada="1_main_model/01_model_p_coefficients/coeficientes_intervencion_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="model_P_coefficients",
        rotulos_en="",
    ),
    dict(
        codigo="models_P_and_A",
        accion="hoja",
        entrada="1_main_model/04_model_a/modelos_P_A_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="models_P_and_A",
        rotulos_en="",
    ),
    dict(
        codigo="fitted_vs_counterfactual",
        accion="hoja",
        entrada="1_main_model/03_fitted_vs_counterfactual/contraste_modelado_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="fitted_vs_counterfactual",
        rotulos_en="",
    ),
    dict(
        codigo="joint_tests",
        accion="hoja",
        entrada="1_main_model/05_joint_tests/pruebas_conjuntas_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="joint_tests",
        rotulos_en="",
    ),
    dict(
        codigo="collinearity",
        accion="hoja",
        entrada="1_main_model/06_collinearity/colinealidad_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="collinearity",
        rotulos_en="",
    ),
    dict(
        codigo="control_groups_rates",
        accion="hoja",
        entrada="4_rates_and_bootstrap/02_block_bootstrap_five_series/grupos_en_tasas_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="control_groups_rates",
        rotulos_en="",
    ),
    dict(
        codigo="controlled_ratio_models",
        accion="hoja",
        entrada="2_controls_placebo_forecast/03_controlled_series/comparacion_controlada.csv",
        destino="tables_supplement.xlsx",
        hoja="controlled_ratio_models",
        rotulos_en="",
    ),
    dict(
        codigo="between_group_difference",
        accion="hoja",
        entrada="4_rates_and_bootstrap/02_block_bootstrap_five_series/diferencia_entre_grupos.csv",
        destino="tables_supplement.xlsx",
        hoja="between_group_difference",
        rotulos_en="",
    ),
    dict(
        codigo="placebo_vs_real",
        accion="hoja",
        entrada="2_controls_placebo_forecast/04_placebo_in_time/placebo_vs_real.csv",
        destino="tables_supplement.xlsx",
        hoja="placebo_vs_real",
        rotulos_en="",
    ),
    dict(
        codigo="placebo_main",
        accion="hoja",
        entrada="2_controls_placebo_forecast/04_placebo_in_time/placebo_principal.csv",
        destino="tables_supplement.xlsx",
        hoja="placebo_main",
        rotulos_en="",
    ),
    dict(
        codigo="placebo_second",
        accion="hoja",
        entrada="2_controls_placebo_forecast/04_placebo_in_time/placebo_segundo.csv",
        destino="tables_supplement.xlsx",
        hoja="placebo_second",
        rotulos_en="",
    ),
    dict(
        codigo="placebo_crude",
        accion="hoja",
        entrada="2_controls_placebo_forecast/04_placebo_in_time/placebo_crudo.csv",
        destino="tables_supplement.xlsx",
        hoja="placebo_crude",
        rotulos_en="",
    ),
    dict(
        codigo="placebo_vs_real_rates",
        accion="hoja",
        entrada="4_rates_and_bootstrap/03_placebo_and_forecast_rates/placebo_vs_real_tasas.csv",
        destino="tables_supplement.xlsx",
        hoja="placebo_vs_real_rates",
        rotulos_en="",
    ),
    dict(
        codigo="forecast_errors",
        accion="hoja",
        entrada="2_controls_placebo_forecast/05_out_of_sample_forecast/errores_fuera_de_muestra.csv",
        destino="tables_supplement.xlsx",
        hoja="forecast_errors",
        rotulos_en="",
    ),
    dict(
        codigo="forecast_coverage_mape",
        accion="hoja",
        entrada="2_controls_placebo_forecast/05_out_of_sample_forecast/cobertura_y_MAPE_pronostico_2025.csv",
        destino="tables_supplement.xlsx",
        hoja="forecast_coverage_mape",
        rotulos_en="",
    ),
    dict(
        codigo="forecast_rates",
        accion="hoja",
        entrada="4_rates_and_bootstrap/03_placebo_and_forecast_rates/pronostico_tasas.csv",
        destino="tables_supplement.xlsx",
        hoja="forecast_rates",
        rotulos_en="",
    ),
    dict(
        codigo="dispersion",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/02_dispersion/dispersion_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="dispersion",
        rotulos_en="",
    ),
    dict(
        codigo="sensitivity",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/04_sensitivity_table/sensibilidad_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="sensitivity",
        rotulos_en="",
    ),
    dict(
        codigo="uncertainty_intervals",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/06_uncertainty_intervals/incertidumbre_formateada.csv",
        destino="tables_supplement.xlsx",
        hoja="uncertainty_intervals",
        rotulos_en="",
    ),
    dict(
        codigo="uncertainty_intervals_detail",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/06_uncertainty_intervals/intervalos_incertidumbre.csv",
        destino="tables_supplement.xlsx",
        hoja="uncertainty_intervals_detail",
        rotulos_en="",
    ),
    dict(
        codigo="shifted_cutpoints",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/05_shifted_cutpoints/comparacion_cortes.csv",
        destino="tables_supplement.xlsx",
        hoja="shifted_cutpoints",
        rotulos_en="",
    ),
    dict(
        codigo="gap_by_period",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/07_gap_by_period/brecha_por_periodo.csv",
        destino="tables_supplement.xlsx",
        hoja="gap_by_period",
        rotulos_en="",
    ),
    dict(
        codigo="crude_rates_by_month",
        accion="hoja",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/tasas_crudas_por_mes.csv",
        destino="tables_supplement.xlsx",
        hoja="crude_rates_by_month",
        rotulos_en="",
    ),
    dict(
        codigo="gap_by_month_groups",
        accion="hoja",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/brecha_por_mes_grupos.csv",
        destino="tables_supplement.xlsx",
        hoja="gap_by_month_groups",
        rotulos_en="",
    ),
    dict(
        codigo="gap_by_stretch",
        accion="hoja",
        entrada="4_rates_and_bootstrap/02_block_bootstrap_five_series/brecha_por_tramo.csv",
        destino="tables_supplement.xlsx",
        hoja="gap_by_stretch",
        rotulos_en="",
    ),
    dict(
        codigo="cohort_denominator",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/08_cohort_denominator/tasas_crudas_denominador_cohorte.csv",
        destino="tables_supplement.xlsx",
        hoja="cohort_denominator",
        rotulos_en="",
    ),
    dict(
        codigo="crude_rates_and_ratios",
        accion="hoja",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/tasas_crudas_y_razones.csv",
        destino="tables_supplement.xlsx",
        hoja="crude_rates_and_ratios",
        rotulos_en="",
    ),
    dict(
        codigo="control_as_covariate",
        accion="hoja",
        entrada="4_rates_and_bootstrap/04_non_eligible_group_as_covariate/covariable_vs_real.csv",
        destino="tables_supplement.xlsx",
        hoja="control_as_covariate",
        rotulos_en="",
    ),
    dict(
        codigo="leave_one_week_out",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/03_influential_weeks/excluir_una_semana.csv",
        destino="tables_supplement.xlsx",
        hoja="leave_one_week_out",
        rotulos_en="",
    ),
    dict(
        codigo="block_exclusions",
        accion="hoja",
        entrada="3_diagnostics_sensitivity/03_influential_weeks/excluir_bloques.csv",
        destino="tables_supplement.xlsx",
        hoja="block_exclusions",
        rotulos_en="",
    ),
    dict(
        codigo="figure_two_uncertainty_bands",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/06_uncertainty_intervals/bandas_semanales.csv",
        destino="figures/figure_two_uncertainty_bands",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_cohort_denominator",
        accion="figura_redibujar",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_cohort_denominator",
        hoja="",
        rotulos_en="fila_1=Hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad=per 1,000 infants aged <1 year || observado=Observed",
    ),
    dict(
        codigo="figure_controlled_ratio",
        accion="figura_redibujar",
        entrada="2_controls_placebo_forecast/03_controlled_series/razon_semanal_K.csv",
        destino="figures/figure_controlled_ratio",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_residuals_model_P",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/01_residual_diagnostics/residuos_semanales.csv",
        destino="figures/figure_residuals_model_P",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_residuals_model_Kc",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/01_residual_diagnostics/residuos_semanales.csv",
        destino="figures/figure_residuals_model_Kc",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_influence_model_P",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/03_influential_weeks/influencia_semanal.csv",
        destino="figures/figure_influence_model_P",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_influence_model_Kc",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/03_influential_weeks/influencia_semanal.csv",
        destino="figures/figure_influence_model_Kc",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_gap_by_month",
        accion="figura_redibujar",
        entrada="3_diagnostics_sensitivity/07_gap_by_period/brecha_por_periodo.csv",
        destino="figures/figure_gap_by_month",
        hoja="",
        rotulos_en="",
    ),
    dict(
        codigo="figure_infants_under_1_year",
        accion="figura_redibujar",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_infants_under_1_year",
        hoja="",
        rotulos_en="fila_1=Hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad=per 1,000 live births || observado=Observed",
    ),
    dict(
        codigo="figure_children_2_to_4_years",
        accion="figura_redibujar",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_children_2_to_4_years",
        hoja="",
        rotulos_en="fila_1=Hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad=per 1,000 children aged 2–4 years || observado=Observed (children aged 2–4 years)",
    ),
    dict(
        codigo="figure_children_12_to_23_months",
        accion="figura_redibujar",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_children_12_to_23_months",
        hoja="",
        rotulos_en="fila_1=Hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad=per 1,000 children aged 12–23 months || observado=Observed (children aged 12–23 months)",
    ),
    dict(
        codigo="figure_children_1_to_4_years",
        accion="figura_redibujar",
        entrada="4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv",
        destino="figures/figure_children_1_to_4_years",
        hoja="",
        rotulos_en="fila_1=Hospitalizations || fila_2=PICU admissions || fila_3=Outpatient/emergency visits || unidad=per 1,000 children aged 1–4 years || observado=Observed (children aged 1–4 years)",
    ),
]
for r in PZ:
    r["_o"] = ROOT / r["entrada"]
TAB = [r for r in PZ if r["accion"] in ("tabla_formato", "tabla_nueva", "hoja")]
LIBROS = list(dict.fromkeys(r["destino"] for r in TAB))
R = {r["codigo"]: r for r in PZ if r["accion"].startswith("figura") or r["accion"] in ("tabla_formato", "tabla_nueva")}


def rot(c):
    return dict(x.split("=", 1) for x in R[c]["rotulos_en"].split(" || "))


DES = ["hospitalizacion", "uci", "consulta"]
B38 = df("4_rates_and_bootstrap/02_block_bootstrap_five_series/rrr_bootstrap.csv")
B38 = B38[(B38.especificacion == "completo") & (B38.bloque_semanas == 8)].set_index(["serie", "desenlace"])
assert len(B38) == 15
RRR = {
    (g, d): (float(B38.RRR[(g, d)]), float(B38.boot_obsvariable_inf[(g, d)]), float(B38.boot_obsvariable_sup[(g, d)]))
    for g in ("LN", "L52", "C1", "C", "C14")
    for d in DES
}
I46 = df("3_diagnostics_sensitivity/06_uncertainty_intervals/intervalos_incertidumbre.csv")
I5 = I46[I46.intervalo == "I5"].set_index(["desenlace", "cantidad"])
assert len(I5) == 12
T3N = {}
for d in DES:
    cf = tuple(float(I5.loc[(d, "total contrafactual")][k]) for k in ("valor", "ic_inf", "ic_sup"))
    ev = tuple(float(I5.loc[(d, "eventos evitados")][k]) for k in ("valor", "ic_inf", "ic_sup"))
    rr = tuple(float(I5.loc[(d, "RRR frente a observado (%)")][k]) for k in ("valor", "ic_inf", "ic_sup"))
    ob = int(B38.observado[("LN", d)])
    assert (
        abs((cf[0] - ev[0]) - ob) < 1e-6
    ), "the observed total differs from the counterfactual total minus the events averted"
    T3N[d] = (ob, cf, rr, ev)

# ---------- tables (in memory)
OUT = {}  # relative path of each output file -> bytes
ARIAL, NEGR = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)


def celda(ws, i, j, v, negr=False):
    c = ws.cell(row=i, column=j)
    if v != "":
        c.value = v
        c.data_type = "s"  # always text: never a number, a date, a boolean or a formula
        c.font = NEGR if negr else ARIAL


def anchos(ws, filas):
    w = {}
    for i in filas:
        for c in ws[i]:
            if c.value is not None:
                w[c.column] = max(w.get(c.column, 0), max(len(x) for x in str(c.value).split("\n")))
    for j, v in w.items():
        ws.column_dimensions[get_column_letter(j)].width = min(60, v + 2)


def r1txt(v):
    return v.replace("Outpatient visits", "Outpatient/emergency visits").replace(
        "outpatient visits", "outpatient/emergency visits"
    )


def hoja_formato(wb, r, tabla):
    """Only the table: the header in the first row, in bold, and the rows below."""
    ws = wb.create_sheet(r["hoja"])
    for i, fila in enumerate(tabla, 1):
        for j, v in enumerate(fila, 1):
            celda(ws, i, j, v, negr=(i == 1))
    anchos(ws, range(1, 1 + len(tabla)))
    return ws


def sup_como(tabla):
    s = {ch for fila in tabla for v in fila for ch in v if ch in "ᵃᵇᶜᵈ"}
    return bool(s)


# descriptive table of rates by year
r = R["rates_by_year"]
f = leer_csv(r["_o"])
assert sup_como(f), "the descriptive table has no Unicode superscript marks"
t = [list(x) for x in f]
for i, fila in enumerate(t):
    for j, v in enumerate(fila):
        n = v
        if v == "Outpatient visits":
            n = "Outpatient/emergency visits"
        if i == 0 and v == "2026":
            n = "2026ᵇ"
        if n != v:
            t[i][j] = n
T1T = t
# table of cumulative impact
r3 = R["cumulative_impact"]
T3T = [
    [
        "Outcomeᶜ",
        "Observed eventsᵈ",
        "Counterfactual events (95% CI)ᵇ",
        "Cumulative relative reduction, % (95% CI)ᵃ,ᵇ",
        "Events averted (95% CI)ᵇ",
    ]
]
for d, nom in zip(DES, ("General hospitalization", "PICU admissions", "Outpatient/emergency visits")):
    ob, cf, rr, ev = T3N[d]
    T3T.append(
        [
            nom,
            f"{ob:,}",
            f"{cf[0]:,.0f} ({cf[1]:,.0f} to {cf[2]:,.0f})",
            f"{rr[0]:.1f} ({rr[1]:.1f} to {rr[2]:.1f})",
            f"{ev[0]:,.0f} ({ev[1]:,.0f} to {ev[2]:,.0f})",
        ]
    )
wb1 = openpyxl.Workbook()
wb1.remove(wb1.active)
hoja_formato(wb1, R["rates_by_year"], T1T)
hoja_formato(wb1, r3, T3T)
b = io.BytesIO()
wb1.save(b)
OUT[LIBROS[0]] = b.getvalue()
assert LIBROS[0] == R["rates_by_year"]["destino"] == r3["destino"]
# supplementary workbook
for libro in LIBROS[1:]:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for r in [x for x in TAB if x["destino"] == libro]:
        f = leer_csv(r["_o"])
        if r["accion"] == "tabla_formato":
            t = [list(x) for x in f]
            for i, fila in enumerate(t):
                for j, v in enumerate(fila):
                    if v == "Outpatient visits":
                        t[i][j] = "Outpatient/emergency visits"
            hoja_formato(wb, r, t)
        else:
            ws = wb.create_sheet(r["hoja"])
            g = []
            for i, fila in enumerate(f, 1):
                nf = []
                for j, v in enumerate(fila, 1):
                    n = r1txt(v)
                    nf.append(n)
                    celda(ws, i, j, n, negr=(i == 1))
                g.append(nf)
            anchos(ws, range(1, len(g) + 1))
            ws.freeze_panes = "A2"
    b = io.BytesIO()
    wb.save(b)
    OUT[libro] = b.getvalue()

# ---------- figures (in memory)
C_OBS, C_CF, C_BAND, C_POST, C_RSV, C_NIR, C_FIT = (
    "#000000",
    "#D55E00",
    "#F6C9A6",
    "#F2F2F2",
    "#0072B2",
    "#009E73",
    "#56B4E9",
)
DN = (0, (4, 1.5, 1, 1.5))
DC = (0, (4, 2))
RC8 = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
RC75 = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titlesize": 8,
}
META = {"CreationDate": None, "ModDate": None}
P600 = 600


def rc(d):
    plt.rcdefaults()
    plt.rcParams.update(d)


def rotulo_rrr(v, a, b, pre="RRR"):
    return f"{pre} {v:.1f}% (95% CI {a:.1f} to {b:.1f})".replace("-", MENOS)


def guardar(fig, dest, formatos):
    """formatos: list of (suffix, format, dpi). Draws the figure and keeps every file in memory."""
    fig.canvas.draw()
    for suf, fmt, ppp in formatos:
        b = io.BytesIO()
        if fmt == "pdf":
            fig.savefig(b, format="pdf", metadata=META)
        elif fmt == "tif":
            fig.savefig(b, format="tiff", dpi=ppp, pil_kwargs={"compression": "tiff_lzw"})
        else:
            fig.savefig(b, format="png", dpi=ppp, metadata={"Software": None})
        OUT[dest + suf] = b.getvalue()
    plt.close(fig)


def fmt_y(ax):
    tk = ax.get_yticks()
    paso = float(tk[1] - tk[0]) if len(tk) > 1 else 1.0
    dec = next(k for k in range(0, 6) if abs(round(paso, k) - paso) < 1e-9 * max(1, abs(paso)))
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, dec=dec: f"{v:,.{dec}f}"))


S37 = df("4_rates_and_bootstrap/01_rate_models_cohort_denominators/series_semanales_tasas.csv")
S37["fecha"] = pd.to_datetime(S37.fec_inicio_SE)


def serie(g, d):
    x = S37[(S37.grupo == g) & (S37.desenlace == d)].reset_index(drop=True)
    assert x.fecha.is_monotonic_increasing
    post = x.contrafactual_ic_inf_x1000.notna().to_numpy()
    assert (int(x.anio[post].iloc[0]), int(x.semana[post].iloc[0])) == (2025, 47) and (
        post == x.contrafactual_ic_sup_x1000.notna().to_numpy()
    ).all()
    return x, post


x0, p0 = serie("LN", "hospitalizacion")
FEC = x0.fecha
F_RSV = FEC[p0].iloc[0]
F_NIR = x0.fecha[(x0.anio == 2026) & (x0.semana == 9)].iloc[0]
DIA = pd.Timedelta(days=1)


def panel_serie(ax, g, d, etiqueta, ylab, modo):
    """modo: "f1" (grid of panels) or "pila" (three stacked panels, axis label on two lines)."""
    x, post = serie(g, d)
    obs, fit, cf, lo, hi = (
        x[k].to_numpy(float)
        for k in (
            "tasa_observada_x1000",
            "tasa_ajustada_x1000",
            "tasa_contrafactual_x1000",
            "contrafactual_ic_inf_x1000",
            "contrafactual_ic_sup_x1000",
        )
    )
    fp = x.fecha[post]
    assert np.isfinite(obs).all() and np.isfinite(fit).all() and np.isfinite(cf[post]).all()
    ax.axvspan(F_RSV, x.fecha.iloc[-1] + 6 * DIA, color=C_POST, lw=0, zorder=0)
    ax.fill_between(fp, lo[post], hi[post], color=C_BAND, lw=0, zorder=1)
    ax.plot(x.fecha, fit, ls="-", color=C_FIT, lw=1.7, zorder=2.5, solid_capstyle="round")
    ax.plot(fp, cf[post], ls=DC, color=C_CF, lw=1.3, zorder=3)
    ax.plot(x.fecha, obs, ls="-", color=C_OBS, lw=1.0, zorder=4)
    ax.axvline(F_RSV, color=C_RSV, ls=":", lw=1.0, zorder=2)
    ax.axvline(F_NIR, color=C_NIR, ls=DN, lw=1.0, zorder=2)
    ymax = max(obs.max(), hi[post].max(), fit.max())
    ax.set_ylim(0, ymax * (1.20 if modo != "f1" else 1.27))
    ax.set_xlim(x.fecha.iloc[0] - 10 * DIA, x.fecha.iloc[-1] + 10 * DIA)
    ax.set_ylabel(ylab)
    fmt_y(ax)
    ax.grid(axis="y", color="#DDDDDD", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    v, a, b = RRR[(g, d)]
    rotulo = rotulo_rrr(v, a, b)
    tr = ax.get_xaxis_transform()
    caja = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
    if modo != "f1":
        ax.text(-0.098, 1.03, etiqueta, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="left", va="bottom")
        ax.text(0.012, 0.955, rotulo, transform=ax.transAxes, ha="left", va="top", fontsize=8, bbox=caja, zorder=6)
        ax.text(
            F_RSV - 6 * DIA,
            1.015,
            "RSVpreF, EW 47/2025",
            transform=tr,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
        ax.text(
            F_NIR + 6 * DIA,
            1.015,
            "Nirsevimab, EW 9/2026",
            transform=tr,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
    else:
        ax.text(-0.17, 1.085, etiqueta, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="left", va="bottom")
        ax.text(0.015, 0.965, rotulo, transform=ax.transAxes, ha="left", va="top", fontsize=7, bbox=caja, zorder=6)
        ax.text(
            F_RSV - 6 * DIA,
            1.015,
            "RSVpreF, EW 47/2025",
            transform=tr,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#222222",
        )
        ax.text(
            F_NIR - 6 * DIA,
            1.085,
            "Nirsevimab, EW 9/2026",
            transform=tr,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#222222",
        )


XLAB = "Epidemiological week (start date), 2023–2026"


def eje_x(ax, rotulo=True):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    if rotulo:
        ax.set_xlabel(XLAB)


def leyenda(fig, observado="Observed", y=0.0, cs=1.6):
    h = [
        Line2D([0], [0], color=C_OBS, ls="-", lw=1.0),
        Line2D([0], [0], color=C_FIT, ls="-", lw=1.7),
        Line2D([0], [0], color=C_CF, ls=DC, lw=1.3),
        Patch(facecolor=C_BAND, edgecolor="none"),
        Patch(facecolor=C_POST, edgecolor="#CCCCCC", lw=0.4),
        Line2D([0], [0], color=C_RSV, ls=":", lw=1.0),
        Line2D([0], [0], color=C_NIR, ls=DN, lw=1.0),
    ]
    fig.legend(
        h,
        [
            observado,
            "Fitted (model with intervention terms)",
            "Counterfactual (no intervention)",
            "95% CI of the counterfactual",
            "Post-intervention period",
            "RSVpreF introduction (EW 47/2025)",
            "Nirsevimab introduction (EW 9/2026)",
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, y),
        columnspacing=cs,
        handlelength=2.6,
    )


RC8M = dict(RC8, **{"axes.unicode_minus": False})
TAM3 = (180 / 25.4, 205 / 25.4)
# ---------- main figure: grid of 3 x 3 panels
F1_TAM = (10.0, 8.5)
ro = rot("figure_main_three_groups")
rc(RC8M)
fig, axes = plt.subplots(3, 3, figsize=F1_TAM, sharex="col")
for j, (B_, g) in enumerate((("A", "LN"), ("B", "C1"), ("C", "C"))):
    for i, d in enumerate(DES):
        ax = axes[i, j]
        panel_serie(ax, g, d, f"{B_}{i + 1}", f"{ro[f'fila_{i + 1}']}\n{ro[f'unidad_{B_}']}", "f1")
        ax.yaxis.label.set_fontsize(7)
        ax.tick_params(labelsize=7.5)
        if i == 0:
            ax.set_title(
                ro[f"bloque_{B_}"].replace(" (", "\n("), fontsize=9, fontweight="bold", pad=31, linespacing=1.15
            )
        if i == 2:
            eje_x(ax, rotulo=False)
fig.text(0.535, 0.083, XLAB, ha="center", va="center", fontsize=8)
leyenda(fig, y=0.004)
fig.subplots_adjust(left=0.078, right=0.992, top=0.905, bottom=0.135, wspace=0.34, hspace=0.30)
for j in range(3):
    fig.align_ylabels(axes[:, j])
guardar(
    fig, R["figure_main_three_groups"]["destino"], [(".pdf", "pdf", None), (".tif", "tif", P600), (".png", "png", P600)]
)


# ---------- three stacked panels, one group per figure
def fig_pila(cod, g):
    rc(RC8M)
    fig, axes = plt.subplots(3, 1, figsize=TAM3, sharex=True)
    ro = rot(cod)
    for ax, letra, d, k in zip(axes, "ABC", DES, (1, 2, 3)):
        panel_serie(ax, g, d, letra, f"{ro[f'fila_{k}']}\n{ro['unidad']}", "pila")
    eje_x(axes[-1])
    leyenda(fig, observado=ro["observado"], cs=1.6 if ro["observado"] == "Observed" else 1.1)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.128, hspace=0.20)
    return fig


for cod, g in (
    ("figure_cohort_denominator", "L52"),
    ("figure_infants_under_1_year", "LN"),
    ("figure_children_2_to_4_years", "C"),
    ("figure_children_12_to_23_months", "C1"),
    ("figure_children_1_to_4_years", "C14"),
):
    guardar(
        fig_pila(cod, g),
        R[cod]["destino"],
        [(".png", "png", 300), (".pdf", "pdf", None)]
        + ([(".tif", "tif", P600), ("_600dpi.png", "png", P600)] if cod == "figure_infants_under_1_year" else []),
    )
# ---------- two uncertainty bands, infants under 1 year
T = pd.read_csv(fT, **RT)
fechaT = pd.to_datetime(T.fec_inicio_SE)
postT = (T.pre_post_RSVpreF == 1).to_numpy()
nv = T.nv_semanales.to_numpy(float)
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
BW = df("3_diagnostics_sensitivity/06_uncertainty_intervals/bandas_semanales.csv")
BW["fecha"] = pd.to_datetime(BW.fec_inicio_SE)
assert (fechaT[postT].iloc[0], fechaT[T.pre_post_Nirsevimab == 1].iloc[0]) == (F_RSV, F_NIR)
C_BAND2, C_PRED = "#F0A873", "#FBE3CF"


def fig_f1b():
    rc(RC8)
    fig, axes = plt.subplots(3, 1, figsize=TAM3, sharex=True)
    f_rsv, f_nir = F_RSV, F_NIR
    for ax, (letra, d, ylab) in zip(
        axes,
        [
            ("A", "hospitalizacion", "Hospitalizations per 1,000 live births"),
            ("B", "uci", "PICU admissions per 1,000 live births"),
            ("C", "consulta", "Outpatient/emergency visits\nper 1,000 live births"),
        ],
    ):
        g = BW[BW.desenlace == d]
        obs = 1000 * T[f"{PRE[d]}_lt1a"].to_numpy(float) / nv
        rotulo = rotulo_rrr(*RRR[("LN", d)])
        ax.axvspan(f_rsv, fechaT.iloc[-1] + 6 * DIA, color=C_POST, lw=0, zorder=0)
        ax.fill_between(
            g.fecha, g.cf_prediccion_p2_5_tasa_x1000nv, g.cf_prediccion_p97_5_tasa_x1000nv, color=C_PRED, lw=0, zorder=1
        )
        ax.fill_between(
            g.fecha, g.cf_media_p2_5_tasa_x1000nv, g.cf_media_p97_5_tasa_x1000nv, color=C_BAND2, lw=0, zorder=1.5
        )
        ax.plot(g.fecha, g.contrafactual_tasa_x1000nv, ls=DC, color=C_CF, lw=1.3, zorder=3)
        ax.plot(fechaT, obs, ls="-", color=C_OBS, lw=1.0, zorder=4)
        ax.axvline(f_rsv, color=C_RSV, ls=":", lw=1.0, zorder=2)
        ax.axvline(f_nir, color=C_NIR, ls=DN, lw=1.0, zorder=2)
        ax.set_ylim(0, max(obs.max(), g.cf_prediccion_p97_5_tasa_x1000nv.max()) * 1.20)
        ax.set_xlim(fechaT.iloc[0] - 10 * DIA, fechaT.iloc[-1] + 10 * DIA)
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v_, _: f"{v_:,.0f}"))
        ax.grid(axis="y", color="#DDDDDD", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.098, 1.03, letra, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="left", va="bottom")
        ax.text(
            0.012,
            0.955,
            rotulo,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9),
            zorder=6,
        )
        tr = ax.get_xaxis_transform()
        ax.text(
            f_rsv - 6 * DIA,
            1.015,
            "RSVpreF, EW 47/2025",
            transform=tr,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
        ax.text(
            f_nir + 6 * DIA,
            1.015,
            "Nirsevimab, EW 9/2026",
            transform=tr,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
    eje_x(axes[-1])
    fig.legend(
        [
            Line2D([0], [0], color=C_OBS, lw=1.0),
            Line2D([0], [0], color=C_CF, ls=DC, lw=1.3),
            Patch(facecolor=C_BAND2, edgecolor="none"),
            Patch(facecolor=C_PRED, edgecolor="#E5C3A5", lw=0.4),
            Patch(facecolor=C_POST, edgecolor="#CCCCCC", lw=0.4),
            Line2D([0], [0], color=C_RSV, ls=":", lw=1.0),
            Line2D([0], [0], color=C_NIR, ls=DN, lw=1.0),
        ],
        [
            "Observed",
            "Counterfactual (no intervention)",
            "95% CI of the mean",
            "95% prediction interval",
            "Post-intervention period",
            "RSVpreF introduction (EW 47/2025)",
            "Nirsevimab introduction (EW 9/2026)",
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.6,
        handlelength=2.6,
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.128, hspace=0.20)
    return fig


guardar(fig_f1b(), R["figure_two_uncertainty_bands"]["destino"], [(".png", "png", 300), (".pdf", "pdf", None)])
# ---------- weekly ratio to the control group
SER = df("2_controls_placebo_forecast/03_controlled_series/razon_semanal_K.csv")
SER["fecha"] = pd.to_datetime(SER.fec_inicio_SE)
IXK = df("2_controls_placebo_forecast/03_controlled_series/impacto_controlado.csv").set_index(
    ["modelo", "desenlace", "ventana"]
)
SF05R = {}


def fig_sf05():
    post = (SER.pre_post_RSVpreF == 1).to_numpy()
    f_rsv = SER.fecha[post].iloc[0]
    f_nir = SER.fecha[SER.pre_post_Nirsevimab == 1].iloc[0]
    rc(RC8)
    fig, axes = plt.subplots(3, 1, figsize=TAM3, sharex=True)
    for ax, (letra, d, ylab) in zip(
        axes,
        [
            ("A", "hospitalizacion", "Hospitalization ratio\n(<1 year / 2–4 years)"),
            ("B", "uci", "PICU admission ratio\n(<1 year / 2–4 years)"),
            ("C", "consulta", "Outpatient/emergency visit ratio" + "\n(<1 year / 2–4 years)"),
        ],
    ):
        obs, fit, cf, lo, hi = (
            SER[f"{d}_{kk}"].to_numpy(float)
            for kk in ("razon_obs", "razon_ajustada", "razon_cf", "razon_cf_p2.5", "razon_cf_p97.5")
        )
        fp = SER.fecha[post]
        r = IXK.loc[("K", d, "a")]
        ax.axvspan(f_rsv, SER.fecha.iloc[-1] + 6 * DIA, color=C_POST, lw=0, zorder=0)
        ax.fill_between(fp, lo[post], hi[post], color=C_BAND, lw=0, zorder=1)
        ax.plot(SER.fecha, fit, ls="-", color=C_FIT, lw=1.7, zorder=2.5)
        ax.plot(fp, cf[post], ls=DC, color=C_CF, lw=1.3, zorder=3)
        ax.plot(SER.fecha, obs, ls="-", color=C_OBS, lw=0.9, zorder=4)
        ax.axvline(f_rsv, color=C_RSV, ls=":", lw=1.0, zorder=2)
        ax.axvline(f_nir, color=C_NIR, ls=DN, lw=1.0, zorder=2)
        ax.set_ylim(0, np.quantile(obs, 0.995) * 1.25)
        ax.set_xlim(SER.fecha.iloc[0] - 10 * DIA, SER.fecha.iloc[-1] + 10 * DIA)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#DDDDDD", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.098, 1.03, letra, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="left", va="bottom")
        SF05R[d] = (
            f"Controlled RRR {r.RRR_vs_observado:.1f}% (95% CI {r.RRR_vs_observado_ic_inf:.1f} to {r.RRR_vs_observado_ic_sup:.1f})".replace(
                "-", MENOS
            )
        )
        ax.text(
            0.012,
            0.955,
            SF05R[d],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9),
            zorder=6,
        )
        tr = ax.get_xaxis_transform()
        ax.text(
            f_rsv - 6 * DIA,
            1.015,
            "RSVpreF, EW 47/2025",
            transform=tr,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
        ax.text(
            f_nir + 6 * DIA,
            1.015,
            "Nirsevimab, EW 9/2026",
            transform=tr,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#222222",
        )
    eje_x(axes[-1])
    fig.legend(
        [
            Line2D([0], [0], color=C_OBS, lw=0.9),
            Line2D([0], [0], color=C_FIT, lw=1.7),
            Line2D([0], [0], color=C_CF, ls=DC, lw=1.3),
            Patch(facecolor=C_BAND, edgecolor="none"),
            Patch(facecolor=C_POST, edgecolor="#CCCCCC", lw=0.4),
            Line2D([0], [0], color=C_RSV, ls=":", lw=1.0),
            Line2D([0], [0], color=C_NIR, ls=DN, lw=1.0),
        ],
        [
            "Observed ratio",
            "Fitted ratio (controlled model)",
            "Counterfactual ratio (no intervention)",
            "95% CI of the counterfactual",
            "Post-intervention period",
            "RSVpreF introduction (EW 47/2025)",
            "Nirsevimab introduction (EW 9/2026)",
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.6,
        handlelength=2.6,
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.128, hspace=0.20)
    return fig


guardar(fig_sf05(), R["figure_controlled_ratio"]["destino"], [(".png", "png", 300), (".pdf", "pdf", None)])
# ---------- residuals, ACF and PACF
ENF = {
    "hospitalizacion": "General hospitalization",
    "uci": "PICU admissions",
    "consulta": "Outpatient/emergency visits",
}
TIT = {"P": "Model P (log live-births offset)", "Kc": "Model with the 2–4-year series as covariate"}
RES = df("3_diagnostics_sensitivity/01_residual_diagnostics/residuos_semanales.csv")
ACF = df("3_diagnostics_sensitivity/01_residual_diagnostics/acf_pacf.csv")
ACF = ACF[ACF.periodo == "serie completa (202 semanas)"]
n = len(T)
lim = 1.96 / np.sqrt(n)


def fig_res(mo):
    EN = ENF
    rc(RC75)
    fig, axes = plt.subplots(3, 4, figsize=(180 / 25.4, 150 / 25.4), gridspec_kw=dict(width_ratios=[1.6, 1, 1, 1]))
    for i, d in enumerate(DES):
        g = RES[(RES.modelo == mo) & (RES.desenlace == d)]
        rp, fit = g.residuo_pearson.to_numpy(float), g.ajustado.to_numpy(float)
        fecha = pd.to_datetime(g.fec_inicio_SE).reset_index(drop=True)
        ac = ACF[(ACF.modelo == mo) & (ACF.desenlace == d) & (ACF.rezago <= 26)].sort_values("rezago")
        assert list(ac.rezago) == list(range(1, 27))
        a1, p1 = ac.acf.to_numpy(float), ac.pacf.to_numpy(float)
        ax = axes[i]
        ax[0].axhline(0, color="#888888", lw=0.5)
        ax[0].plot(fecha, rp, color="#000000", lw=0.7)
        ax[0].axvline(F_RSV, color="#0072B2", ls=":", lw=0.9)
        ax[0].axvline(F_NIR, color="#009E73", ls=DN, lw=0.9)
        for h in (-2, 2):
            ax[0].axhline(h, color="#BBBBBB", lw=0.5, ls="--")
        ax[0].xaxis.set_major_locator(mdates.YearLocator())
        ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax[0].set_ylabel(f"{EN[d]}\nPearson residual")
        for j, (v, lab) in enumerate([(a1, "ACF"), (p1, "PACF")], 1):
            ax[j].axhspan(-lim, lim, color="#E6E6E6", lw=0)
            ax[j].axhline(0, color="#888888", lw=0.5)
            ax[j].vlines(np.arange(1, 27), 0, v, color="#000000", lw=1.0)
            ax[j].set_ylim(-0.45, 0.75)
            ax[j].set_xlim(0, 27)
            ax[j].set_xticks([1, 4, 8, 13, 26])
            ax[j].set_ylabel(lab)
        ax[3].axhline(0, color="#888888", lw=0.5)
        ax[3].scatter(fit, rp, s=4, color="#000000", alpha=0.55, lw=0)
        ax[3].set_ylabel("Pearson residual")
        ax[3].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax[3].tick_params(axis="x", rotation=30)
        for a2 in ax:
            for sp in ("top", "right"):
                a2.spines[sp].set_visible(False)
        if i == 0:
            for a2, tt in zip(
                ax, ["Residuals over time", "Autocorrelation", "Partial autocorrelation", "Residuals vs. fitted"]
            ):
                a2.set_title(tt)
        if i == 2:
            ax[0].set_xlabel("Epidemiological week (start date)")
            ax[1].set_xlabel("Lag (weeks)")
            ax[2].set_xlabel("Lag (weeks)")
            ax[3].set_xlabel("Fitted weekly count")
    fig.suptitle(TIT[mo], x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.text(
        0.01,
        0.005,
        "Dotted line: RSVpreF introduction (EW 47/2025); dash-dotted line: nirsevimab introduction (EW 9/2026).\nDashed gray lines: ±2. Shaded band in ACF/PACF: 95% limits under independence (±1.96/√n).",
        fontsize=6,
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=0.90, bottom=0.115, wspace=0.42, hspace=0.38)
    return fig


for cod, mo in (("figure_residuals_model_P", "P"), ("figure_residuals_model_Kc", "Kc")):
    guardar(fig_res(mo), R[cod]["destino"], [(".png", "png", 300), (".pdf", "pdf", None)])
# ---------- influence of each week and leave-one-week-out
INF = df("3_diagnostics_sensitivity/03_influential_weeks/influencia_semanal.csv")
L1 = df("3_diagnostics_sensitivity/03_influential_weeks/excluir_una_semana.csv")
XB = df("3_diagnostics_sensitivity/03_influential_weeks/excluir_bloques.csv")
XB = XB[XB.bloque.astype(str) == "0"].set_index(["modelo", "desenlace"])


def fig_inf(mo):
    EN = ENF
    rc(RC75)
    fig, axes = plt.subplots(3, 2, figsize=(180 / 25.4, 150 / 25.4), sharex=True)
    for i, d in enumerate(DES):
        g = INF[(INF.modelo == mo) & (INF.desenlace == d)]
        l = L1[(L1.modelo == mo) & (L1.desenlace == d)]
        assert len(g) == len(l)
        b = float(XB.RRR[(mo, d)])
        fecha = pd.to_datetime(g.fec_inicio_SE).reset_index(drop=True)
        ax = axes[i]
        ax[0].vlines(fecha, 0, g.cook.to_numpy(), color="#000000", lw=0.8)
        ax[0].axhline(4 / n, color="#D55E00", ls=DC, lw=0.9)
        ax[0].set_ylabel(f"{EN[d]}\nCook's distance")
        ax[0].set_ylim(0, None)
        ax[1].axhline(b, color="#D55E00", ls=DC, lw=0.9)
        ax[1].plot(fecha, l.RRR.to_numpy(), color="#000000", lw=0, marker="o", ms=1.8)
        ax[1].set_ylabel("RRR (%)")
        pad = max(0.6, 1.15 * np.abs(l.RRR - b).max())
        ax[1].set_ylim(b - pad, b + pad)
        for a2 in ax:
            a2.axvline(F_RSV, color="#0072B2", ls=":", lw=0.9)
            a2.axvline(F_NIR, color="#009E73", ls=DN, lw=0.9)
            a2.xaxis.set_major_locator(mdates.YearLocator())
            a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            for sp in ("top", "right"):
                a2.spines[sp].set_visible(False)
        if i == 0:
            ax[0].set_title("Influence of each week")
            ax[1].set_title("Leave-one-week-out: RRR with the week excluded")
        if i == 2:
            ax[0].set_xlabel("Epidemiological week (start date)")
            ax[1].set_xlabel("Excluded epidemiological week (start date)")
    fig.suptitle(TIT[mo], x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.text(
        0.01,
        0.005,
        "Left: Cook's distance; dashed line, 4/n threshold.\nRight: cumulative RRR over EW 47/2025–EW 45/2026 after refitting without each week; dashed line, RRR with all weeks.\nDotted vertical line: RSVpreF introduction (EW 47/2025); dash-dotted line: nirsevimab introduction (EW 9/2026).",
        fontsize=6,
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.10, right=0.99, top=0.90, bottom=0.14, wspace=0.20, hspace=0.20)
    return fig


for cod, mo in (("figure_influence_model_P", "P"), ("figure_influence_model_Kc", "Kc")):
    guardar(fig_inf(mo), R[cod]["destino"], [(".png", "png", 300), (".pdf", "pdf", None)])
# ---------- gap by month
F = df("3_diagnostics_sensitivity/07_gap_by_period/brecha_por_periodo.csv")


def fig_gap():
    EN = ENF
    ev = "events"
    rc(dict(RC75, **{"axes.titlesize": 8.5}))
    fig, axes = plt.subplots(
        2, 3, figsize=(180 / 25.4, 125 / 25.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15])
    )
    for j, d in enumerate(DES):
        x = F[(F.desenlace == d) & (F.tipo == "mes")].reset_index(drop=True)
        assert len(x) == 13
        xx = np.arange(len(x))
        ax = axes[0, j]
        ax.axhline(0, color="#888888", lw=0.5)
        ax.vlines(
            xx,
            100 * (1 - x.ref_razon_obs_ajustado_max),
            100 * (1 - x.ref_razon_obs_ajustado_min),
            color="#56B4E9",
            lw=5,
            alpha=0.9,
            zorder=2,
        )
        ax.plot(
            xx, 100 * (1 - x.ref_razon_obs_ajustado_media), ls="", marker="_", color="#0072B2", ms=6, mew=1.2, zorder=3
        )
        ax.errorbar(
            xx,
            x.brecha_pct,
            yerr=[x.brecha_pct - x.brecha_I1_inf, x.brecha_I1_sup - x.brecha_pct],
            fmt="o",
            color="#000000",
            ms=3,
            lw=0.8,
            capsize=1.5,
            zorder=4,
        )
        ax.set_title(EN[d])
        if j == 0:
            ax.set_ylabel("Gap below the reference (%)")
        ax2 = axes[1, j]
        ax2.axhline(0, color="#888888", lw=0.5)
        ax2.bar(xx, x.evitados, color="#D55E00", width=0.72, zorder=2)
        ax2.errorbar(
            xx,
            x.evitados,
            yerr=[x.evitados - x.evitados_I1_inf, x.evitados_I1_sup - x.evitados],
            fmt="none",
            ecolor="#000000",
            lw=0.8,
            capsize=1.5,
            zorder=3,
        )
        ax2.set_xticks(xx)
        ax2.set_xticklabels(x.periodo_en, rotation=60, ha="right")
        ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        if j == 0:
            ax2.set_ylabel(f"Averted {ev} per month")
        for a2 in (ax, ax2):
            a2.grid(axis="y", color="#DDDDDD", lw=0.4, zorder=0)
            a2.set_axisbelow(True)
            for sp in ("top", "right"):
                a2.spines[sp].set_visible(False)
    fig.text(
        0.01,
        0.005,
        f"Top: black points, gap between observed and counterfactual in the post-intervention period, 1 − observed/counterfactual (95% CI, coefficient draws);\nblue bars, range of 1 − observed/fitted for the same calendar month in the pre-intervention years (dash: mean).\nBottom: averted {ev} (counterfactual − observed) with 95% CI. Weeks are assigned to the month of their Wednesday.\n*Partial months (Nov 2025: EW 47–48; Nov 2026: EW 44–45).",
        fontsize=6,
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.94, bottom=0.245, wspace=0.24, hspace=0.10)
    return fig


guardar(fig_gap(), R["figure_gap_by_month"]["destino"], [(".png", "png", 300), (".pdf", "pdf", None)])
ARCH = sorted(OUT)
# ---------- write the files
for k in ARCH:
    p = PAQ / k
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(OUT[k])
print(f"{len(ARCH)} files written to {PAQ}")
