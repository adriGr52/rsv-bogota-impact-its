"""Main interrupted time series model (Model P): coefficients, covariance matrices and net trends.

What it does
    Fits, for each of three weekly outcomes in infants under 1 year (general hospitalization, intensive care
    admission, outpatient visit), a negative binomial regression with a log offset of weekly live births, a linear
    pre-intervention trend, level and trend terms for each of the two interventions (maternal RSVpreF vaccination and
    nirsevimab) and Fourier terms of 52 and 26 weeks.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit, sum((y - mu)^2 - y) / sum(mu^2).
    Covariance: Newey-West (HAC) with NLAGS = 5 lags. Wald z tests and 95% intervals with 1.96.
    Net trends: linear combinations of coefficients with their standard error from the covariance matrix.

Columns of the analysis table that are used
    hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF,
    pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26.

Files written (in <out>/1_main_model/01_model_p_coefficients/)
    covarianza_modeloP_{hospitalizacion,uci,consulta}.csv, coeficientes_modeloP.csv, tendencias_netas.csv,
    coeficientes_intervencion_formateada.csv (formatted table of the intervention coefficients).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Main model (Model P): coefficients, covariance matrices and net trends.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
NLAGS = 5
f = Path(ARGS.data)
T = pd.read_csv(f)
print("table:", f.name, "| rows", len(T))
OUTCOMES = ["hosp_general_lt1a", "uci_lt1a", "consulta_ext_lt1a"]
NOM = {"hosp_general_lt1a": "hospitalizacion", "uci_lt1a": "uci", "consulta_ext_lt1a": "consulta"}
COLS = [
    "tiempo_centrado",
    "pre_post_RSVpreF",
    "t_postRSVpreF",
    "pre_post_Nirsevimab",
    "t_postNirsevimab",
    "sin_52",
    "cos_52",
    "sin_26",
    "cos_26",
]
names = ["Intercept"] + COLS
DESC = {
    "Intercept": "beta0 constante",
    "tiempo_centrado": "beta1 tendencia previa (por semana)",
    "pre_post_RSVpreF": "beta2 RSVpreF nivel",
    "t_postRSVpreF": "beta3 RSVpreF tendencia (por semana)",
    "pre_post_Nirsevimab": "beta4 nirsevimab nivel",
    "t_postNirsevimab": "beta5 nirsevimab tendencia (por semana)",
    "sin_52": "Fourier sin 52",
    "cos_52": "Fourier cos 52",
    "sin_26": "Fourier sin 26",
    "cos_26": "Fourier cos 26",
}
X = np.column_stack([np.ones(len(T)), T[COLS].to_numpy(float)])
off = T.log_nv.to_numpy(float)
co = []
V = {}
B = {}
for oc in OUTCOMES:
    y = T[oc].to_numpy(float)
    mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0
    m = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
    vc = np.asarray(cov_hac(m, nlags=NLAGS))
    beta = np.asarray(m.params)
    V[oc] = vc
    B[oc] = beta
    se = np.sqrt(np.diag(vc))
    pd.DataFrame(vc, index=names, columns=names).to_csv(
        AQUI / f"covarianza_modeloP_{NOM[oc]}.csv", float_format="%.17g", encoding="utf-8-sig"
    )
    for i, nm in enumerate(names):
        b, s = float(beta[i]), float(se[i])
        z = b / s
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        lo, hi = b - 1.96 * s, b + 1.96 * s
        co.append(
            dict(
                desenlace=NOM[oc],
                parametro=nm,
                descripcion=DESC[nm],
                beta=b,
                se_NW=s,
                ic95_beta_inf=lo,
                ic95_beta_sup=hi,
                pct_cambio=100 * (np.exp(b) - 1),
                pct_ic95_inf=100 * (np.exp(lo) - 1),
                pct_ic95_sup=100 * (np.exp(hi) - 1),
                z=z,
                p=p,
                n=len(T),
                rezagos_NW=NLAGS,
                alpha=alpha,
            )
        )
CO = pd.DataFrame(co)
CO.to_csv(AQUI / "coeficientes_modeloP.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- net trends (linear combinations with the covariance matrix)
TR = [
    ("antes de SE 47/2025: beta1", "Before EW 47/2025", ["tiempo_centrado"]),
    ("SE 47/2025 a SE 8/2026: beta1 + beta3", "EW 47/2025 to EW 8/2026", ["tiempo_centrado", "t_postRSVpreF"]),
    (
        "desde SE 9/2026: beta1 + beta3 + beta5",
        "From EW 9/2026",
        ["tiempo_centrado", "t_postRSVpreF", "t_postNirsevimab"],
    ),
    (
        "cambio frente al periodo previo desde SE 9/2026: beta3 + beta5",
        "Change vs. pre-intervention slope from EW 9/2026",
        ["t_postRSVpreF", "t_postNirsevimab"],
    ),
]
tn = []
for oc in OUTCOMES:
    for tramo, en, comb in TR:
        c = np.array([1.0 if n in comb else 0.0 for n in names])
        e = float(c @ B[oc])
        s = float(np.sqrt(c @ V[oc] @ c))
        z = e / s
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        lo, hi = e - 1.96 * s, e + 1.96 * s
        tn.append(
            dict(
                desenlace=NOM[oc],
                tramo=tramo,
                tramo_en=en,
                combinacion=" + ".join(comb),
                estimado_log=e,
                se_NW=s,
                pct_por_semana=100 * (np.exp(e) - 1),
                pct_ic95_inf=100 * (np.exp(lo) - 1),
                pct_ic95_sup=100 * (np.exp(hi) - 1),
                z=z,
                p=p,
                n=len(T),
            )
        )
TN = pd.DataFrame(tn)
TN.to_csv(AQUI / "tendencias_netas.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- formatted table of the intervention coefficients: everything comes from coeficientes_modeloP.csv
C2 = pd.read_csv(AQUI / "coeficientes_modeloP.csv")
MENOS = "−"


def fpct(v, lo, hi):
    # signed estimate and interval with one decimal
    return (("+" if v >= 0 else MENOS) + f"{abs(v):.1f} ({lo:.1f} to {hi:.1f})").replace("-", MENOS)


def fp(p):
    return "<0.001" if p < 0.001 else (">0.99" if p > 0.99 else f"{p:.3f}")


EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
LB = {
    "pre_post_RSVpreF": "RSVpreF — level change",
    "t_postRSVpreF": "RSVpreF — trend change (per week)",
    "pre_post_Nirsevimab": "Nirsevimab — level change",
    "t_postNirsevimab": "Nirsevimab — trend change (per week)",
}
filas = [["Outcome and parameter", "Percentage change (95% CI)", "p-value"]]
for dn in EN:
    filas.append([EN[dn], "", ""])
    for k in LB:
        r = C2[(C2.desenlace == dn) & (C2.parametro == k)].iloc[0]
        filas.append([LB[k], fpct(r.pct_cambio, r.pct_ic95_inf, r.pct_ic95_sup), fp(r.p)])
T2 = pd.DataFrame(filas[1:], columns=filas[0])
T2.to_csv(AQUI / "coeficientes_intervencion_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
