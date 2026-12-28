"""Collinearity of the intervention terms of Model P.

What it does
    Without refitting any model: (1) correlation between the estimated coefficients, from the Newey-West covariance
    matrices of script 01; (2) correlation between the columns of the design matrix, variance inflation factors and
    condition numbers, and the number of weeks in each segment; (3) precision of each coefficient compared with the
    precision of their sums and of the cumulative effect; (4) change of the RSVpreF coefficients between Model P and
    Model A (the model without the nirsevimab terms).

Method and parameters
    Variance inflation factor: diagonal of the inverse of the correlation matrix of the nine design columns.
    Condition numbers: ratio of the largest to the smallest singular value of the standardized columns (mean 0,
    standard deviation 1; nine columns and the five trend and intervention columns), and of the ten columns with the
    constant scaled to unit norm without centering. Standard errors of sums from the covariance matrix; 95% interval
    width with 1.96. No random numbers are used.

Columns of the analysis table that are used
    tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26,
    cos_26.

Files read from <out>/1_main_model/
    01_model_p_coefficients/coeficientes_modeloP.csv, 01_model_p_coefficients/covarianza_modeloP_*.csv,
    04_model_a/coeficientes_modeloA.csv, 05_joint_tests/pruebas_conjuntas.csv.

Files written (in <out>/1_main_model/06_collinearity/)
    colinealidad.csv, precision_coeficientes.csv, cambio_RSVpreF_P_vs_A.csv,
    colinealidad_formateada.csv (formatted table).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Collinearity of the intervention terms of Model P.")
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
print("table (design matrix only):", f.name, "| n", n)
NOMS = ["hospitalizacion", "uci", "consulta"]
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
INT = ["tiempo_centrado", "pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
ES = {
    "tiempo_centrado": "beta1 tendencia previa",
    "pre_post_RSVpreF": "beta2 RSVpreF nivel",
    "t_postRSVpreF": "beta3 RSVpreF tendencia",
    "pre_post_Nirsevimab": "beta4 nirsevimab nivel",
    "t_postNirsevimab": "beta5 nirsevimab tendencia",
    "sin_52": "Fourier sin 52",
    "cos_52": "Fourier cos 52",
    "sin_26": "Fourier sin 26",
    "cos_26": "Fourier cos 26",
}
EN = {
    "tiempo_centrado": "Pre-intervention trend (β1)",
    "pre_post_RSVpreF": "RSVpreF level (β2)",
    "t_postRSVpreF": "RSVpreF trend (β3)",
    "pre_post_Nirsevimab": "Nirsevimab level (β4)",
    "t_postNirsevimab": "Nirsevimab trend (β5)",
    "sin_52": "Fourier sin 52",
    "cos_52": "Fourier cos 52",
    "sin_26": "Fourier sin 26",
    "cos_26": "Fourier cos 26",
}
col = []


def reg(seccion, d, elemento, valor, nota=""):
    col.append(dict(seccion=seccion, desenlace=d, elemento=elemento, valor=valor, nota=nota))


# ---------- 1. correlation between estimated coefficients (Newey-West covariance)
CP = pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
V = {}
CORR = {}
for d in NOMS:
    v = pd.read_csv(MAIN / f"01_model_p_coefficients/covarianza_modeloP_{d}.csv", index_col=0, **RT)
    assert list(v.index) == names
    V[d] = v
    s = np.sqrt(np.diag(v))
    c = v / np.outer(s, s)
    CORR[d] = c.loc[INT, INT]
    for i, a in enumerate(INT):
        for b in INT[i + 1 :]:
            reg("1 correlación entre coeficientes estimados (Newey-West)", d, f"{ES[a]} × {ES[b]}", float(c.loc[a, b]))
# ---------- 2. design matrix
X = T[COLS].to_numpy(float)
R = np.corrcoef(X, rowvar=False)
Rd = pd.DataFrame(R, index=COLS, columns=COLS)
vif = pd.Series(np.diag(np.linalg.inv(R)), index=COLS)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
sv = np.linalg.svd(Z, compute_uv=False)
cond = float(sv[0] / sv[-1])
Zi = (X[:, :5] - X[:, :5].mean(axis=0)) / X[:, :5].std(axis=0, ddof=1)
svi = np.linalg.svd(Zi, compute_uv=False)
cond_i = float(svi[0] / svi[-1])
Xs = np.column_stack([np.ones(n), X])
Xs = Xs / np.sqrt((Xs**2).sum(axis=0))
svb = np.linalg.svd(Xs, compute_uv=False)
cond_b = float(svb[0] / svb[-1])
n_entre = int(((T.pre_post_RSVpreF == 1) & (T.pre_post_Nirsevimab == 0)).sum())
n_desp = int((T.pre_post_Nirsevimab == 1).sum())
n_prev = int((T.pre_post_RSVpreF == 0).sum())
for i, a in enumerate(INT):
    for b in INT[i + 1 :]:
        reg("2 correlación entre columnas de la matriz de diseño", "todos", f"{ES[a]} × {ES[b]}", float(Rd.loc[a, b]))
for c_ in COLS:
    reg("2 VIF", "todos", ES[c_], float(vif[c_]), "1/(1 - R²) de la columna sobre las otras ocho, con constante")
for nom, v_, nt in [
    ("número de condición, 9 columnas estandarizadas (media 0, desviación 1)", cond, "sin la constante"),
    ("número de condición, solo las 5 columnas de tendencia previa e intervención, estandarizadas", cond_i, ""),
    (
        "número de condición de Belsley (10 columnas con constante, escaladas a norma 1, sin centrar)",
        cond_b,
        "complementario",
    ),
    ("semanas previas (antes de SE 47/2025)", n_prev, ""),
    ("semanas entre los dos cortes (SE 47/2025 a SE 8/2026)", n_entre, ""),
    ("semanas después del segundo corte (SE 9/2026 a SE 45/2026)", n_desp, ""),
]:
    reg("2 matriz de diseño", "todos", nom, v_, nt)
# ---------- 3. precision of each coefficient compared with their combinations
PR = pd.read_csv(MAIN / "05_joint_tests/pruebas_conjuntas.csv", **RT)
PR = PR[PR.hipotesis == "f"].set_index("desenlace")
prec = []
for d in NOMS:
    b = CP[CP.desenlace == d].set_index("parametro").beta
    v = V[d]

    def comb(terms):
        c = np.array([1.0 if k in terms else 0.0 for k in names])
        return float(c @ b.loc[names].to_numpy()), float(np.sqrt(c @ v.to_numpy() @ c))

    filas = [
        ("tendencia RSVpreF (beta3)", *comb(["t_postRSVpreF"]), "tendencias"),
        ("tendencia nirsevimab (beta5)", *comb(["t_postNirsevimab"]), "tendencias"),
        ("suma de tendencias (beta3 + beta5)", *comb(["t_postRSVpreF", "t_postNirsevimab"]), "tendencias"),
        ("nivel RSVpreF (beta2)", *comb(["pre_post_RSVpreF"]), "niveles"),
        ("nivel nirsevimab (beta4)", *comb(["pre_post_Nirsevimab"]), "niveles"),
        ("suma de niveles (beta2 + beta4)", *comb(["pre_post_RSVpreF", "pre_post_Nirsevimab"]), "niveles"),
        (
            "log(ajustado/contrafactual), ventana principal",
            float(PR.loc[d].estimacion),
            float(PR.loc[d].error_estandar),
            "acumulado",
        ),
    ]
    se = {k: s_ for k, e_, s_, g in filas}
    for k, e_, s_, g in filas:
        ref = {
            "tendencias": "suma de tendencias (beta3 + beta5)",
            "niveles": "suma de niveles (beta2 + beta4)",
            "acumulado": None,
        }[g]
        rz = (s_ / se[ref]) if ref and k != ref else np.nan
        prec.append(
            dict(
                desenlace=d,
                cantidad=k,
                estimado_log=e_,
                error_estandar=s_,
                ancho_IC95_log=2 * 1.96 * s_,
                estimado_sobre_ee=e_ / s_,
                razon_ee_solo_sobre_ee_suma=rz,
                razon_ee_solo_sobre_ee_log_razon_acumulada=(
                    (s_ / se["log(ajustado/contrafactual), ventana principal"]) if g != "acumulado" else np.nan
                ),
            )
        )
        reg("3 precisión", d, f"error estándar: {k}", s_, f"estimado {e_!r}; ancho del IC95 % (log) {2 * 1.96 * s_!r}")
        if not np.isnan(rz):
            reg("3 precisión", d, f"razón de errores estándar: {k} / {ref}", rz)
PRC = pd.DataFrame(prec)
# ---------- 4. Model P compared with Model A
CA = pd.read_csv(MAIN / "04_model_a/coeficientes_modeloA.csv", **RT)
pa = []
for d in NOMS:
    for k in ("pre_post_RSVpreF", "t_postRSVpreF"):
        p_ = CP[(CP.desenlace == d) & (CP.parametro == k)].iloc[0]
        a_ = CA[(CA.desenlace == d) & (CA.parametro == k)].iloc[0]
        pa.append(
            dict(
                desenlace=d,
                coeficiente=ES[k],
                beta_P=p_.beta,
                ee_P=p_.se_NW,
                pct_P=p_.pct_cambio,
                p_P=p_.p,
                beta_A=a_.beta,
                ee_A=a_.se_NW,
                pct_A=a_.pct_cambio,
                p_A=a_.p,
                cambio_beta_A_menos_P=a_.beta - p_.beta,
                cambio_pct_puntos=a_.pct_cambio - p_.pct_cambio,
                cambio_en_ee_de_P=(a_.beta - p_.beta) / p_.se_NW,
                razon_ee_P_sobre_A=p_.se_NW / a_.se_NW,
            )
        )
        reg(
            "4 P frente a A",
            d,
            f"{ES[k]}: cambio de beta (A menos P)",
            a_.beta - p_.beta,
            f"P {p_.pct_cambio!r} %; A {a_.pct_cambio!r} %; razón de errores estándar P/A {p_.se_NW / a_.se_NW!r}",
        )
PA = pd.DataFrame(pa)
W = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
pd.DataFrame(col).to_csv(AQUI / "colinealidad.csv", **W)
PRC.to_csv(AQUI / "precision_coeficientes.csv", **W)
PA.to_csv(AQUI / "cambio_RSVpreF_P_vs_A.csv", **W)
# ---------- formatted table (built from colinealidad.csv)
K = pd.read_csv(AQUI / "colinealidad.csv", **RT)
ENd = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
M = "−"
f2 = lambda v: f"{v:.2f}".replace("-", M)
ts = []
c1 = K[K.seccion.str.startswith("1 ")]
for a_, b_ in [(x, y) for i, x in enumerate(INT) for y in INT[i + 1 :]]:
    el = f"{ES[a_]} × {ES[b_]}"
    r = {
        "Panel": "A. Correlation between estimated coefficients (Newey–West covariance)",
        "Item": f"{EN[a_]} × {EN[b_]}",
    }
    for d in NOMS:
        r[ENd[d]] = f2(c1[(c1.desenlace == d) & (c1.elemento == el)].valor.iloc[0])
    r["Design matrix (all outcomes)"] = f2(
        K[(K.seccion.str.startswith("2 correlación")) & (K.elemento == el)].valor.iloc[0]
    )
    ts.append(r)
for c_ in COLS:
    ts.append(
        {
            "Panel": "B. Variance inflation factor (design matrix)",
            "Item": EN[c_],
            **{ENd[d]: "" for d in NOMS},
            "Design matrix (all outcomes)": f"{K[(K.seccion == '2 VIF') & (K.elemento == ES[c_])].valor.iloc[0]:.1f}",
        }
    )
for el, lab, fm in [
    (
        "número de condición, 9 columnas estandarizadas (media 0, desviación 1)",
        "Condition number (9 standardized columns, no intercept)",
        "{:.1f}",
    ),
    (
        "semanas entre los dos cortes (SE 47/2025 a SE 8/2026)",
        "Weeks between the two cut-points (EW 47/2025 to EW 8/2026)",
        "{:.0f}",
    ),
    (
        "semanas después del segundo corte (SE 9/2026 a SE 45/2026)",
        "Weeks after the second cut-point (EW 9/2026 to EW 45/2026)",
        "{:.0f}",
    ),
]:
    ts.append(
        {
            "Panel": "C. Design",
            "Item": lab,
            **{ENd[d]: "" for d in NOMS},
            "Design matrix (all outcomes)": fm.format(
                K[(K.seccion == "2 matriz de diseño") & (K.elemento == el)].valor.iloc[0]
            ),
        }
    )
TS = pd.DataFrame(ts)
TS.to_csv(AQUI / "colinealidad_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
