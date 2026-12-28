"""Cumulative impact of the interventions under Model P: observed versus counterfactual totals.

What it does
    Uses the coefficients and covariance matrices saved by 01_model_p_coefficients.py (the model is not refitted).
    The counterfactual series sets the four intervention terms to zero. For three periods it computes the observed
    total, the counterfactual total, the averted events (counterfactual - observed) and the relative reduction
    (100 x averted / counterfactual), and it saves the weekly observed, fitted and counterfactual series.

Method and parameters
    Intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 draws of the coefficient vector from a multivariate normal
    distribution (mean = estimated coefficients, covariance = Newey-West matrix). One generator with seed
    SEED = 20260604, used in the order hospitalization, intensive care, outpatient. The draws are saved.
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, nv_semanales, log_nv, hosp_general_lt1a, uci_lt1a,
    consulta_ext_lt1a, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52,
    sin_26, cos_26.

Files read from <out>/1_main_model/01_model_p_coefficients/
    coeficientes_modeloP.csv, covarianza_modeloP_{hospitalizacion,uci,consulta}.csv.

Files written (in <out>/1_main_model/02_cumulative_impact/)
    extracciones_{hospitalizacion,uci,consulta}.csv, impacto_acumulado.csv, serie_semanal_obs_cf.csv,
    impacto_acumulado_formateada.csv (formatted table of the cumulative impact in period a).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Cumulative impact under Model P: observed versus counterfactual totals.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
S01 = MAIN / "01_model_p_coefficients"
SEED = 20260604
N_BOOT = 1000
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
ZERO_CF = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
X = np.column_stack([np.ones(len(T)), T[COLS].to_numpy(float)])
off = T.log_nv.to_numpy(float)
nv = T.nv_semanales.to_numpy(float)
Xc = X.copy()
for z in ZERO_CF:
    Xc[:, names.index(z)] = 0
CO = pd.read_csv(S01 / "coeficientes_modeloP.csv")
a, s = T.anio.to_numpy(), T.semana.to_numpy()
VENT = [
    ("a", "SE 47/2025 a SE 45/2026 (principal)", ((a == 2025) & (s >= 47)) | (a == 2026)),
    ("b", "SE 1 a SE 45 de 2026", a == 2026),
    ("c", "SE 47/2025 a SE 31/2026", ((a == 2025) & (s >= 47)) | ((a == 2026) & (s <= 31))),
]
rng = np.random.default_rng(SEED)
q = lambda v: np.quantile(v, [0.025, 0.975])
imp = []
SER = T[
    ["anio", "semana", "fec_inicio_SE", "tiempo_centrado", "nv_semanales", "pre_post_RSVpreF", "pre_post_Nirsevimab"]
].copy()
for oc in OUTCOMES:
    dn = NOM[oc]
    c = CO[CO.desenlace == dn].set_index("parametro").loc[names]
    beta = c.beta.to_numpy(float)
    alpha = float(c.alpha.iloc[0])
    V = pd.read_csv(S01 / f"covarianza_modeloP_{dn}.csv", index_col=0)
    assert list(V.index) == names and list(V.columns) == names
    vc = V.to_numpy(float)
    assert np.allclose(
        np.sqrt(np.diag(vc)), c.se_NW.to_numpy(float), rtol=1e-12, atol=0
    ), "the covariance matrix does not match the standard errors of the coefficient file"
    # one generator, order: hospitalization -> intensive care -> outpatient
    bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
    pd.DataFrame(bb, columns=names).rename_axis("extraccion").to_csv(
        AQUI / f"extracciones_{dn}.csv", float_format="%.17g", encoding="utf-8-sig"
    )
    y = T[oc].to_numpy(float)
    fit = np.exp(X @ beta + off)
    cf = np.exp(Xc @ beta + off)
    cfb = np.exp(Xc @ bb.T + off[:, None]).T
    band = np.quantile(cfb, [0.025, 0.975], axis=0)
    SER[f"{dn}_obs"] = y.astype(int)
    SER[f"{dn}_ajustado"] = fit
    SER[f"{dn}_cf"] = cf
    SER[f"{dn}_cf_p2.5"] = band[0]
    SER[f"{dn}_cf_p97.5"] = band[1]
    for k, col in [("obs", y), ("ajustado", fit), ("cf", cf), ("cf_p2.5", band[0]), ("cf_p97.5", band[1])]:
        SER[f"{dn}_{k}_tasa_x1000nv"] = 1000 * col / nv
    for cod, vn, m in VENT:
        Yo = y[m]
        Yc = cf[m]
        B = cfb[:, m]
        tcf = B.sum(axis=1)
        cer = (B - Yo[None, :]).sum(axis=1)
        rr = 100 * cer / tcf
        ce = float(np.sum(Yc - Yo))
        rrr = 100 * ce / float(np.sum(Yc))
        r = dict(
            desenlace=dn,
            ventana=cod,
            ventana_desc=vn,
            n_semanas=int(m.sum()),
            observado=float(Yo.sum()),
            contrafactual=float(Yc.sum()),
            contrafactual_ic_inf=q(tcf)[0],
            contrafactual_ic_sup=q(tcf)[1],
            evitados=ce,
            evitados_ic_inf=q(cer)[0],
            evitados_ic_sup=q(cer)[1],
            RRR=rrr,
            RRR_ic_inf=q(rr)[0],
            RRR_ic_sup=q(rr)[1],
            alpha=alpha,
            n_serie=len(T),
            extracciones=N_BOOT,
            semilla=SEED,
        )
        imp.append(r)
IMP = pd.DataFrame(imp)
IMP.to_csv(AQUI / "impacto_acumulado.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
SER.to_csv(AQUI / "serie_semanal_obs_cf.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- formatted table of the cumulative impact: everything comes from impacto_acumulado.csv
I2 = pd.read_csv(AQUI / "impacto_acumulado.csv")
I2 = I2[I2.ventana == "a"].set_index("desenlace")
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
M = "−"
mil = lambda x: f"{x:,.0f}".replace("-", M)
d1 = lambda x: f"{x:.1f}".replace("-", M)
cab = [
    "Outcome",
    "Observed cases",
    "Counterfactual cases (95% CI)",
    "Cumulative relative risk reduction, % (95% CI)ᵃ",
    "Averted cases (95% CI)",
]
filas = []
for dn, en in EN.items():
    r = I2.loc[dn]
    filas.append(
        [
            en,
            mil(r.observado),
            f"{mil(r.contrafactual)} ({mil(r.contrafactual_ic_inf)} to {mil(r.contrafactual_ic_sup)})",
            f"{d1(r.RRR)} ({d1(r.RRR_ic_inf)} to {d1(r.RRR_ic_sup)})",
            f"{mil(r.evitados)} ({mil(r.evitados_ic_inf)} to {mil(r.evitados_ic_sup)})",
        ]
    )
T3 = pd.DataFrame(filas, columns=cab)
T3.to_csv(AQUI / "impacto_acumulado_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
