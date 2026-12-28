"""Joint Wald tests of the intervention terms and one-degree-of-freedom test of the cumulative effect.

What it does
    Without refitting any model, reads the coefficients and covariance matrices of Model P (script 01) and of Model A
    (script 04) and computes: (1) joint Wald tests of groups of intervention terms, with the chi-square statistic and
    the finite-sample F version; (2) a z test of log(fitted / counterfactual) = 0 over epidemiological weeks 47/2025
    to 45/2026, with the relative reduction 100 x (1 - fitted / counterfactual) and its 95% interval.

Method and parameters
    Wald: W = b' V^-1 b with the Newey-West covariance (5 lags) of the tested terms; chi-square with q degrees of
    freedom; F = W / q with (q, n - k) degrees of freedom.
    Cumulative effect: delta method; the gradient of log(fitted / counterfactual) uses the design matrix and the
    offset of the analysis table. Intervals with 1.96. No random numbers are used.

Columns of the analysis table that are used
    anio, semana, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26.

Files read from <out>/1_main_model/
    01_model_p_coefficients/coeficientes_modeloP.csv, 01_model_p_coefficients/covarianza_modeloP_*.csv,
    04_model_a/coeficientes_modeloA.csv, 04_model_a/covarianza_modeloA_*.csv.

Files written (in <out>/1_main_model/05_joint_tests/)
    pruebas_conjuntas.csv, pruebas_conjuntas_formateada.csv (formatted table).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Joint Wald tests of the intervention terms and test of the cumulative effect."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
n = len(T)
print("table (design matrix and offset for the delta method):", f.name, "| n", n)
NOMS = ["hospitalizacion", "uci", "consulta"]
COLS_P = [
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
COLS_A = [c for c in COLS_P if not c.endswith("Nirsevimab")]
MOD = {
    "P": dict(
        names=["Intercept"] + COLS_P,
        coef=MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv",
        cov=lambda d: MAIN / f"01_model_p_coefficients/covarianza_modeloP_{d}.csv",
        cero=["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"],
    ),
    "A": dict(
        names=["Intercept"] + COLS_A,
        coef=MAIN / "04_model_a/coeficientes_modeloA.csv",
        cov=lambda d: MAIN / f"04_model_a/covarianza_modeloA_{d}.csv",
        cero=["pre_post_RSVpreF", "t_postRSVpreF"],
    ),
}
HIP = [
    (
        "a",
        "P",
        "Modelo P: los cuatro términos de intervención = 0",
        "Model P: all four intervention terms = 0",
        ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"],
    ),
    (
        "b",
        "P",
        "Modelo P: los dos términos de RSVpreF = 0",
        "Model P: both RSVpreF terms (level and trend) = 0",
        ["pre_post_RSVpreF", "t_postRSVpreF"],
    ),
    (
        "c",
        "P",
        "Modelo P: los dos términos de nirsevimab = 0",
        "Model P: both nirsevimab terms (level and trend) = 0",
        ["pre_post_Nirsevimab", "t_postNirsevimab"],
    ),
    (
        "d",
        "P",
        "Modelo P: las dos tendencias (RSVpreF y nirsevimab) = 0",
        "Model P: both trend changes (RSVpreF and nirsevimab) = 0",
        ["t_postRSVpreF", "t_postNirsevimab"],
    ),
    (
        "e",
        "A",
        "Modelo A: los dos términos de RSVpreF = 0",
        "Model A: both RSVpreF terms (level and trend) = 0",
        ["pre_post_RSVpreF", "t_postRSVpreF"],
    ),
]
# ---------- coefficients and covariance matrices
BETA = {}
VC = {}
for mo, cfg in MOD.items():
    C = pd.read_csv(cfg["coef"], **RT)
    for d in NOMS:
        c = C[C.desenlace == d].set_index("parametro").loc[cfg["names"]]
        V = pd.read_csv(cfg["cov"](d), index_col=0, **RT)
        assert list(V.index) == cfg["names"] == list(V.columns)
        BETA[(mo, d)] = c.beta.to_numpy(float)
        VC[(mo, d)] = V.to_numpy(float)
        assert np.allclose(np.sqrt(np.diag(VC[(mo, d)])), c.se_NW.to_numpy(float), rtol=1e-12, atol=0)
# ---------- 1. Wald tests
out = []
for d in NOMS:
    for cod, mo, hip, hip_en, terms in HIP:
        nm = MOD[mo]["names"]
        idx = [nm.index(t) for t in terms]
        b = BETA[(mo, d)][idx]
        V = VC[(mo, d)][np.ix_(idx, idx)]
        W = float(b @ np.linalg.solve(V, b))
        q = len(idx)
        k = len(nm)
        p_chi = float(stats.chi2.sf(W, q))
        F = W / q
        p_F = float(stats.f.sf(F, q, n - k))
        out.append(
            dict(
                desenlace=d,
                hipotesis=cod,
                modelo=mo,
                hipotesis_desc=hip,
                hipotesis_en=hip_en,
                terminos=" ; ".join(terms),
                tipo="Wald conjunta (covarianza Newey-West)",
                estadistico_chi2=W,
                gl=q,
                p_chi2=p_chi,
                estadistico_F=F,
                gl_num=q,
                gl_den=n - k,
                p_F=p_F,
                estimacion="NA",
                error_estandar="NA",
                z="NA",
                p_z="NA",
                RRR_pct="NA",
                RRR_ic_inf="NA",
                RRR_ic_sup="NA",
                n=n,
                k=k,
            )
        )
# ---------- 2. cumulative effect over weeks 47/2025 to 45/2026: log(fitted / counterfactual) = 0, delta method
a, s = T.anio.to_numpy(), T.semana.to_numpy()
m = ((a == 2025) & (s >= 47)) | (a == 2026)
off = T.log_nv.to_numpy(float)
for d in NOMS:
    for mo, cfg in MOD.items():
        nm = cfg["names"]
        X = np.column_stack([np.ones(n), T[nm[1:]].to_numpy(float)])
        Xc = X.copy()
        for z_ in cfg["cero"]:
            Xc[:, nm.index(z_)] = 0
        b = BETA[(mo, d)]
        fit = np.exp(X @ b + off)[m]
        cf = np.exp(Xc @ b + off)[m]
        A_, C_ = fit.sum(), cf.sum()
        g = (fit @ X[m]) / A_ - (cf @ Xc[m]) / C_
        est = float(np.log(A_ / C_))
        se = float(np.sqrt(g @ VC[(mo, d)] @ g))
        z = est / se
        p = float(2 * stats.norm.sf(abs(z)))
        rrr = 100 * (1 - np.exp(est))
        lo, hi = 100 * (1 - np.exp(est + 1.96 * se)), 100 * (1 - np.exp(est - 1.96 * se))
        cod = "f" if mo == "P" else "g"
        hip = f"Modelo {mo}: efecto acumulado en la ventana principal, log(ajustado/contrafactual) = 0"
        hip_en = f"Model {mo}: cumulative effect over the post-intervention period, log(fitted/counterfactual) = 0"
        out.append(
            dict(
                desenlace=d,
                hipotesis=cod,
                modelo=mo,
                hipotesis_desc=hip,
                hipotesis_en=hip_en,
                terminos=" ; ".join(cfg["cero"]),
                tipo="un grado de libertad, método delta (covarianza Newey-West)",
                estadistico_chi2=z * z,
                gl=1,
                p_chi2=float(stats.chi2.sf(z * z, 1)),
                estadistico_F=z * z,
                gl_num=1,
                gl_den=n - len(nm),
                p_F=float(stats.f.sf(z * z, 1, n - len(nm))),
                estimacion=est,
                error_estandar=se,
                z=z,
                p_z=p,
                RRR_pct=rrr,
                RRR_ic_inf=lo,
                RRR_ic_sup=hi,
                n=n,
                k=len(nm),
            )
        )
O = (
    pd.DataFrame(out)
    .sort_values(
        ["desenlace", "hipotesis"],
        key=lambda c: c.map({v: i for i, v in enumerate(NOMS)}) if c.name == "desenlace" else c,
    )
    .reset_index(drop=True)
)
O.to_csv(AQUI / "pruebas_conjuntas.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- formatted table: everything comes from pruebas_conjuntas.csv
Q = pd.read_csv(AQUI / "pruebas_conjuntas.csv", **RT)
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
fp = lambda p: "<0.001" if p < 0.001 else (">0.99" if p > 0.99 else f"{p:.3f}")
TS = pd.DataFrame(
    [
        {
            "Outcome": EN[r.desenlace],
            "Hypothesis": r.hipotesis_en,
            "Test": (
                "Wald (Newey–West covariance)"
                if r.hipotesis in "abcde"
                else "Delta method, z test (Newey–West covariance)"
            ),
            "Statistic": (
                f"χ² = {r.estadistico_chi2:.2f}"
                if r.hipotesis in "abcde"
                else f"z = {float(r.z):.2f}".replace("-", "−")
            ),
            "Degrees of freedom": int(r.gl),
            "p-value": fp(r.p_chi2 if r.hipotesis in "abcde" else float(r.p_z)),
            "Finite-sample F": f"F({int(r.gl_num)}, {int(r.gl_den)}) = {r.estadistico_F:.2f}",
            "p-value (F)": fp(r.p_F),
        }
        for _, r in Q.iterrows()
    ]
)
TS.to_csv(AQUI / "pruebas_conjuntas_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
