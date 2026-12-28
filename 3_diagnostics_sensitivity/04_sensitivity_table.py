"""Sensitivity table of the main model (P): one change at a time, three outcomes in infants under 1 year.

What it does
    Families A to E are fitted here, rebuilding the design from the week index: seasonality (1, 3 or 4 harmonics,
    year-end indicator, month indicators, harmonics on the calendar date), trend (none, quadratic), series from
    week 1/2024, shifted cut-points and earlier ends of the series. For the base, A and B specifications a placebo
    is fitted with the pre-intervention weeks and cut-points one year earlier. Family F keeps the fit of model P
    and changes the covariance (Newey-West with 0 to 20 lags, two automatic bandwidths, AR(1) prewhitening of the
    scores). Family G is a log-linear model of the weekly rate with AR(1) errors. Family H collects nine
    specifications computed elsewhere: two from an external file (see below) and seven from the outputs of earlier
    scripts. It writes the complete table, the range by outcome and a formatted table.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC) with 5 lags unless
    stated; own HAC function, checked against the library with 5 lags. Counterfactual: the four intervention terms
    set to zero; impact period from week 47/2025.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; a new generator
    with seed SEED = 20260604 for each specification, order hospitalization, intensive care, outpatient.
    Prewhitening: one AR(1) per score component, coefficient clipped to +/-0.97, recoloured with 1 / (1 - rho).
    Family G: GLSAR with iterative fit (at most 50 iterations).

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, log_nv, pre_post_RSVpreF, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    <out>/1_main_model/04_model_a/: coeficientes_modeloA.csv, impacto_modeloA.csv.
    <out>/2_controls_placebo_forecast/: 01_control_group_models/impacto_C_L.csv,
    03_controlled_series/sensibilidad_K.csv.
    <out>/3_diagnostics_sensitivity/: 02_dispersion/coeficientes_y_RRR_por_alpha.csv, 03_influential_weeks/excluir_bloques.csv.
    External input (--record-rule-variants, no default): a CSV with the results of the same model computed from
    weekly counts built under two alternative rules for selecting records; it is not produced by this code and
    cannot be recomputed from the analysis table. It feeds the two "regla de registros" rows of family H.

Files written (in <out>/3_diagnostics_sensitivity/04_sensitivity_table/)
    sensibilidad_completa.csv, rango_por_desenlace.csv, sensibilidad_formateada.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac, _get_sandwich_arrays, S_hac_simple, weights_bartlett
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Sensitivity table of the main model: one change at a time.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    ap.add_argument(
        "--record-rule-variants",
        required=True,
        help="external input (no default): CSV with the results of the model under two alternative record rules, columns variante, desenlace, RRR, rrr_lo, rrr_hi, pct|t_postRSVpreF, p|t_postRSVpreF",
    )
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
CTRL = Path(ARGS.out) / "2_controls_placebo_forecast"
BLOCK = Path(ARGS.out) / "3_diagnostics_sensitivity"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
SEED = 20260604
N_BOOT = 1000
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
print("table:", f.name, "| rows", len(T))
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
q = lambda v: np.quantile(v, [0.025, 0.975])
CUTS = ((2025, 47), (2026, 9))


def geq(D, cut):
    a, s = D.anio.to_numpy(), D.semana.to_numpy()
    return (a > cut[0]) | ((a == cut[0]) & (s >= cut[1]))


def diseno(D, est="fourier2", tend="lineal", cuts=CUTS):
    n = len(D)
    t = np.arange(n, dtype=float)
    c = {}
    if tend in ("lineal", "cuadratica"):
        c["tiempo_centrado"] = t
    if tend == "cuadratica":
        c["tiempo2"] = (t / 100) ** 2
    x1 = geq(D, cuts[0]).astype(float)
    x2 = geq(D, cuts[1]).astype(float)
    c["pre_post_RSVpreF"] = x1
    c["t_postRSVpreF"] = np.maximum(0, t - t[x1 == 1].min())
    c["pre_post_Nirsevimab"] = x2
    c["t_postNirsevimab"] = np.maximum(0, t - t[x2 == 1].min())
    K = {"fourier1": 1, "fourier2": 2, "fourier3": 3, "fourier4": 4, "fourier2_fin": 2}.get(est)
    if K:
        for k in range(1, K + 1):
            c[f"sin_k{k}"] = np.sin(2 * np.pi * k * t / 52)
            c[f"cos_k{k}"] = np.cos(2 * np.pi * k * t / 52)
    if est == "fourier2_fin":
        c["fin_de_anio"] = ((D.semana >= 51) | (D.semana <= 2)).to_numpy(float)
    if est == "meses":
        mes = D.fecha.dt.month.to_numpy()
        for m_ in range(2, 13):
            c[f"mes_{m_:02d}"] = (mes == m_).astype(float)
    if est == "fourier2_fecha":
        dias = (D.fecha - pd.Timestamp("2023-01-01")).dt.days.to_numpy(float)
        for k in (1, 2):
            c[f"sin_d{k}"] = np.sin(2 * np.pi * k * dias / 365.25)
            c[f"cos_d{k}"] = np.cos(2 * np.pi * k * dias / 365.25)
    return np.column_stack([np.ones(n)] + list(c.values())), ["Intercept"] + list(c)


def hac(m, L, prew=False):
    xu, hinv = _get_sandwich_arrays(m)
    n, k = xu.shape
    if not prew:
        S = S_hac_simple(xu, nlags=L, weights_func=weights_bartlett)
    else:
        rho = np.array(
            [np.clip(np.sum(xu[1:, j] * xu[:-1, j]) / np.sum(xu[:-1, j] ** 2), -0.97, 0.97) for j in range(k)]
        )
        e = xu[1:] - xu[:-1] * rho
        Dm = np.diag(1 / (1 - rho))
        S = Dm @ S_hac_simple(e, nlags=L, weights_func=weights_bartlett) @ Dm * n / (n - 1)
    return hinv @ S @ hinv * n / (n - k)


def ajustar(y, X, off):
    mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0, "non-positive moment estimate of alpha"
    return sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(), alpha


def correr(D, est="fourier2", tend="lineal", cuts=CUTS, win=None, vc_fn=None, subs=None):
    """Returns one row per outcome; win is the mask of the impact window over D."""
    D = D.reset_index(drop=True)
    X, names = diseno(D, est, tend, cuts)
    Xc = X.copy()
    for z in ZERO:
        Xc[:, names.index(z)] = 0
    off = D.log_nv.to_numpy(float)
    win = geq(D, (2025, 47)) if win is None else win
    rng = np.random.default_rng(SEED)
    out = []
    for d in DES:
        y = D[f"{PRE[d]}_lt1a"].to_numpy(float)
        m, alpha = ajustar(y, X, off)
        beta = np.asarray(m.params)
        vc = np.asarray(cov_hac(m, nlags=5)) if vc_fn is None else vc_fn(m)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        fit = np.exp(X @ beta + off)
        cf = np.exp(Xc @ beta + off)
        fb = np.exp(X @ bb.T + off[:, None]).T
        cb = np.exp(Xc @ bb.T + off[:, None]).T
        O, A_, C_ = y[win].sum(), fit[win].sum(), cf[win].sum()
        r1 = 100 * (1 - O / cb[:, win].sum(axis=1))
        r2 = 100 * (1 - fb[:, win].sum(axis=1) / cb[:, win].sum(axis=1))
        rp = np.asarray(m.resid_pearson)
        pz = lambda k: float(2 * stats.norm.sf(abs(beta[names.index(k)] / se[names.index(k)])))
        pc = lambda k: float(100 * (np.exp(beta[names.index(k)]) - 1))
        r = dict(
            desenlace=d,
            n=len(D),
            n_parametros=len(names),
            semanas_ventana=int(win.sum()),
            alpha=alpha,
            observado=float(O),
            contrafactual=float(C_),
            RRR=float(100 * (1 - O / C_)),
            RRR_ic_inf=q(r1)[0],
            RRR_ic_sup=q(r1)[1],
            RRR_modelada=float(100 * (1 - A_ / C_)),
            RRR_modelada_ic_inf=q(r2)[0],
            RRR_modelada_ic_sup=q(r2)[1],
            tend_RSVpreF_pct=pc("t_postRSVpreF"),
            p_tend_RSVpreF=pz("t_postRSVpreF"),
            tend_nirsevimab_pct=pc("t_postNirsevimab"),
            p_tend_nirsevimab=pz("t_postNirsevimab"),
            nivel_RSVpreF_pct=pc("pre_post_RSVpreF"),
            p_nivel_RSVpreF=pz("pre_post_RSVpreF"),
            acf1_pearson=float(acf(rp, nlags=1, fft=False)[1]),
            ljung_box_p10=float(acorr_ljungbox(rp, lags=[10], return_df=True).lb_pvalue[10]),
            AIC=float(m.aic),
            pearson_chi2_gl=float(m.pearson_chi2 / m.df_resid),
        )
        if subs is not None:
            for nom, mk in subs.items():
                r[f"brecha|{nom}"] = float(100 * (1 - y[mk].sum() / cf[mk].sum()))
                gb = 100 * (1 - y[mk].sum() / cb[:, mk].sum(axis=1))
                r[f"brecha_lo|{nom}"] = q(gb)[0]
                r[f"brecha_hi|{nom}"] = q(gb)[1]
        out.append(r)
    return out


# ---------- specifications A to E
ESPEC = [
    ("P", "base", "Modelo P (base)", "Model P (primary specification)", {}),
    ("A1", "A", "1 armónico (52 semanas)", "Seasonality: 1 harmonic", dict(est="fourier1")),
    ("A2", "A", "3 armónicos", "Seasonality: 3 harmonics", dict(est="fourier3")),
    ("A3", "A", "4 armónicos", "Seasonality: 4 harmonics", dict(est="fourier4")),
    (
        "A4",
        "A",
        "2 armónicos + indicador de fin de año (SE 51 a SE 2)",
        "Seasonality: 2 harmonics + year-end indicator (EW 51 to EW 2)",
        dict(est="fourier2_fin"),
    ),
    (
        "A5",
        "A",
        "11 indicadores de mes en lugar de Fourier",
        "Seasonality: 11 calendar-month indicators instead of Fourier terms",
        dict(est="meses"),
    ),
    (
        "A6",
        "A",
        "2 armónicos con la fecha (periodo 365.25 días)",
        "Seasonality: 2 harmonics on calendar date (365.25-day period)",
        dict(est="fourier2_fecha"),
    ),
    ("B1", "B", "sin tendencia previa", "Trend: no pre-intervention trend", dict(tend="ninguna")),
    ("B2", "B", "tendencia cuadrática", "Trend: quadratic", dict(tend="cuadratica")),
    ("C1", "C", "sin 2023 (desde SE 1/2024)", "Pre-intervention period: excluding 2023", dict(desde=(2024, 1))),
]
ESPEC += [
    (
        f"D{i}",
        "D",
        f"corte de RSVpreF en SE {w}/2025",
        f"RSVpreF cut-point at EW {w}/2025",
        dict(cuts=((2025, w), (2026, 9))),
    )
    for i, w in enumerate((45, 46, 48, 49), 1)
] + [
    (
        f"D{i}",
        "D",
        f"corte de nirsevimab en SE {w}/2026",
        f"Nirsevimab cut-point at EW {w}/2026",
        dict(cuts=((2025, 47), (2026, w))),
    )
    for i, w in enumerate((7, 8, 10, 11), 5)
]
ESPEC += [
    (f"E{i}", "E", f"serie hasta SE {w}/2026", f"End of series: EW {w}/2026", dict(hasta=(2026, w)))
    for i, w in enumerate((31, 40, 44), 1)
]
PRE150 = T[T.pre_post_RSVpreF == 0]
CUTP = ((2024, 47), (2025, 9))
F = []
PLA = []
for cod, fam, nom, en, kw in ESPEC:
    D = T
    if "desde" in kw:
        D = T[geq(T, kw["desde"])]
    if "hasta" in kw:
        D = T[~geq(T, (kw["hasta"][0], kw["hasta"][1] + 1))]
    k2 = {k: v for k, v in kw.items() if k in ("est", "tend", "cuts")}
    for r in correr(D, **k2):
        F.append(dict(codigo=cod, familia=fam, especificacion=nom, especificacion_en=en, **r))
    if fam in ("base", "A", "B"):
        Dp = PRE150.reset_index(drop=True)
        sub = {"SE 1-4/2025": ((Dp.anio == 2025) & (Dp.semana <= 4)).to_numpy()}
        for r in correr(Dp, cuts=CUTP, win=geq(Dp, CUTP[0]), subs=sub, **{k: v for k, v in k2.items() if k != "cuts"}):
            PLA.append(
                dict(
                    codigo=cod,
                    familia=fam,
                    especificacion=nom,
                    desenlace=r["desenlace"],
                    placebo_RRR=r["RRR"],
                    placebo_RRR_ic_inf=r["RRR_ic_inf"],
                    placebo_RRR_ic_sup=r["RRR_ic_sup"],
                    placebo_brecha_SE1_4_2025=r["brecha|SE 1-4/2025"],
                    placebo_brecha_ic_inf=r["brecha_lo|SE 1-4/2025"],
                    placebo_brecha_ic_sup=r["brecha_hi|SE 1-4/2025"],
                    placebo_tend_1er_corte_pct=r["tend_RSVpreF_pct"],
                    placebo_p_tend_1er_corte=r["p_tend_RSVpreF"],
                    placebo_acf1=r["acf1_pearson"],
                    placebo_AIC=r["AIC"],
                )
            )
F = pd.DataFrame(F)
PLA = pd.DataFrame(PLA)
b = F[F.codigo == "P"].set_index("desenlace")
# ---------- F: other covariance estimators on the same fit of model P
D = T.reset_index(drop=True)
X, names = diseno(D)
Xc = X.copy()
for z in ZERO:
    Xc[:, names.index(z)] = 0
off = D.log_nv.to_numpy(float)
win = geq(D, (2025, 47))
n = len(D)
MP = {d: ajustar(D[f"{PRE[d]}_lt1a"].to_numpy(float), X, off)[0] for d in DES}
chk = max(
    np.abs(hac(MP[d], 5) - np.asarray(cov_hac(MP[d], nlags=5))).max()
    / np.abs(np.asarray(cov_hac(MP[d], nlags=5))).max()
    for d in DES
)
assert chk < 1e-10
L_nw94 = int(np.floor(4 * (n / 100) ** (2 / 9)))
COVS = [
    (
        f"F{i}",
        f"Newey-West con {L} rezagos" + (" (el de P)" if L == 5 else ""),
        f"Newey–West, {L} lag" + ("s" if L != 1 else "") + (" (Model P)" if L == 5 else ""),
        L,
    )
    for i, L in enumerate((0, 1, 3, 5, 8, 12, 16, 20), 1)
]
FF = []


def fila_F(cod, nom, en, vc_de, nota_de):
    rng = np.random.default_rng(SEED)
    for d in DES:
        m = MP[d]
        vc, nota = vc_de(m, d), nota_de(d)
        beta = np.asarray(m.params)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        y = D[f"{PRE[d]}_lt1a"].to_numpy(float)
        cb = np.exp(Xc @ bb.T + off[:, None]).T[:, win].sum(axis=1)
        r1 = 100 * (1 - y[win].sum() / cb)
        pz = lambda k: float(2 * stats.norm.sf(abs(beta[names.index(k)] / se[names.index(k)])))
        FF.append(
            dict(
                codigo=cod,
                familia="F",
                especificacion=nom,
                especificacion_en=en,
                desenlace=d,
                n=n,
                RRR=float(b.RRR[d]),
                RRR_ic_inf=q(r1)[0],
                RRR_ic_sup=q(r1)[1],
                ancho_IC=q(r1)[1] - q(r1)[0],
                p_tend_RSVpreF=pz("t_postRSVpreF"),
                p_tend_nirsevimab=pz("t_postNirsevimab"),
                ee_tend_RSVpreF=float(se[names.index("t_postRSVpreF")]),
                tend_RSVpreF_pct=float(b.tend_RSVpreF_pct[d]),
                nota=nota,
            )
        )


for cod, nom, en, L in COVS:
    fila_F(cod, nom, en, lambda m, d, L=L: hac(m, L), lambda d: "")


def andrews(m):
    rp = np.asarray(m.resid_pearson)
    rho = float(np.sum(rp[1:] * rp[:-1]) / np.sum(rp[:-1] ** 2))
    a1 = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    return int(np.ceil(1.1447 * (a1 * n) ** (1 / 3))), rho


AND = {d: andrews(MP[d]) for d in DES}
fila_F(
    "F9",
    f"ancho de banda automático: regla de Newey-West 1994 ({L_nw94} rezagos)",
    f"Automatic bandwidth, Newey–West (1994) rule ({L_nw94} lags)",
    lambda m, d: hac(m, L_nw94),
    lambda d: "L = entero de 4·(n/100)^(2/9)",
)
fila_F(
    "F10",
    "ancho de banda automático: Andrews 1991 con AR(1) de los residuos",
    "Automatic bandwidth, Andrews (1991) AR(1) plug-in",
    lambda m, d: hac(m, AND[d][0]),
    lambda d: f"rezagos {AND[d][0]}; rho de los residuos de Pearson {AND[d][1]!r}; aproximación: el rho se toma de los residuos, no de cada componente del score",
)
fila_F(
    "F11",
    "preblanqueo AR(1) de los scores + Newey-West 5 rezagos",
    "AR(1) prewhitening of the scores + Newey–West, 5 lags",
    lambda m, d: hac(m, 5, prew=True),
    lambda d: "preblanqueo escalar (un AR(1) por componente del score), recoloreado con 1/(1 - rho); rho acotado a ±0.97",
)
FF = pd.DataFrame(FF)
w5 = FF[FF.codigo == "F4"].set_index("desenlace").ancho_IC
e5 = FF[FF.codigo == "F4"].set_index("desenlace").ee_tend_RSVpreF
FF["razon_ancho_IC_vs_P"] = FF.ancho_IC / FF.desenlace.map(w5)
FF["razon_ee_tendencia_vs_P"] = FF.ee_tend_RSVpreF / FF.desenlace.map(e5)
# ---------- G: log-linear model of the weekly rate with AR(1) errors
G = []
rng = np.random.default_rng(SEED)
for d in DES:
    y = D[f"{PRE[d]}_lt1a"].to_numpy(float)
    assert (y > 0).all()
    z = np.log(y) - off
    g = sm.GLSAR(z, X, rho=1).iterative_fit(maxiter=50)
    rho = float(np.atleast_1d(g.model.rho)[0])
    beta = np.asarray(g.params)
    vc = np.asarray(g.cov_params())
    se = np.sqrt(np.diag(vc))
    bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
    fit = np.exp(X @ beta + off)
    cf = np.exp(Xc @ beta + off)
    fb = np.exp(X @ bb.T + off[:, None]).T
    cb = np.exp(Xc @ bb.T + off[:, None]).T
    r2 = 100 * (1 - fb[:, win].sum(axis=1) / cb[:, win].sum(axis=1))
    inn = np.asarray(g.wresid)
    i = names.index("t_postRSVpreF")
    j = names.index("t_postNirsevimab")
    ols = sm.OLS(z, X).fit()
    G.append(
        dict(
            codigo="G1",
            familia="G",
            especificacion="log-lineal de la tasa semanal con errores AR(1)",
            especificacion_en="Log-linear model of the weekly rate with AR(1) errors (fitted vs. counterfactual)",
            desenlace=d,
            n=n,
            n_parametros=len(names),
            semanas_ventana=int(win.sum()),
            rho_AR1=rho,
            RRR=np.nan,
            RRR_ic_inf=np.nan,
            RRR_ic_sup=np.nan,
            RRR_modelada=float(100 * (1 - fit[win].sum() / cf[win].sum())),
            RRR_modelada_ic_inf=q(r2)[0],
            RRR_modelada_ic_sup=q(r2)[1],
            tend_RSVpreF_pct=float(100 * (np.exp(beta[i]) - 1)),
            p_tend_RSVpreF=float(g.pvalues[i]),
            tend_nirsevimab_pct=float(100 * (np.exp(beta[j]) - 1)),
            p_tend_nirsevimab=float(g.pvalues[j]),
            acf1_pearson=float(acf(inn, nlags=1, fft=False)[1]),
            ljung_box_p10=float(acorr_ljungbox(inn, lags=[10], return_df=True).lb_pvalue[10]),
            AIC=np.nan,
            acf1_residuos_MCO=float(acf(np.asarray(ols.resid), nlags=1, fft=False)[1]),
        )
    )
G = pd.DataFrame(G)
# ---------- H: specifications computed elsewhere (read only)
H = []


def h(cod, nom, en, d, v, lo, hi, mod=(np.nan, np.nan, np.nan), tend=(np.nan, np.nan)):
    H.append(
        dict(
            codigo=cod,
            familia="H",
            especificacion=nom,
            especificacion_en=en,
            desenlace=d,
            RRR=float(v),
            RRR_ic_inf=float(lo),
            RRR_ic_sup=float(hi),
            RRR_modelada=mod[0],
            RRR_modelada_ic_inf=mod[1],
            RRR_modelada_ic_sup=mod[2],
            tend_RSVpreF_pct=tend[0],
            p_tend_RSVpreF=tend[1],
        )
    )


v14 = pd.read_csv(Path(ARGS.record_rule_variants), **RT)
for var, cod, nom, en in [
    (
        "V1",
        "H1",
        "regla de registros: todas las filas (con 'D')",
        "Record rule: all rows, including discarded adjustments",
    ),
    ("V2", "H2", "regla de registros: sin 'D' ni ACTIVO='No'", "Record rule: excluding discarded and inactive rows"),
]:
    for _, r in v14[v14.variante == var].iterrows():
        h(cod, nom, en, r.desenlace, r.RRR, r.rrr_lo, r.rrr_hi, tend=(r["pct|t_postRSVpreF"], r["p|t_postRSVpreF"]))
a42 = pd.read_csv(BLOCK / "02_dispersion/coeficientes_y_RRR_por_alpha.csv", **RT)
for pref, cod, nom, en in [
    ("c)", "H3", "alpha de máxima verosimilitud", "Dispersion: maximum-likelihood α"),
    ("d)", "H4", "alpha que hace Pearson/gl = 1", "Dispersion: α giving Pearson χ²/df = 1"),
    ("cuasi", "H5", "cuasi-Poisson", "Quasi-Poisson"),
]:
    for _, r in a42[a42.metodo.str.startswith(pref)].iterrows():
        h(
            cod,
            nom,
            en,
            r.desenlace,
            r.RRR,
            r.RRR_ic_inf,
            r.RRR_ic_sup,
            tend=(r["pct|t_postRSVpreF"], r["p|t_postRSVpreF"]),
        )
for _, r in (
    pd.read_csv(CTRL / "01_control_group_models/impacto_C_L.csv", **RT)
    .query("modelo == 'L' and ventana == 'a'")
    .iterrows()
):
    h(
        "H6",
        "sin offset (conteos)",
        "No offset (counts)",
        r.desenlace,
        r.RRR_vs_observado,
        r.RRR_vs_observado_ic_inf,
        r.RRR_vs_observado_ic_sup,
        (r.RRR_modelado, r.RRR_modelado_ic_inf, r.RRR_modelado_ic_sup),
    )
for _, r in (
    pd.read_csv(CTRL / "03_controlled_series/sensibilidad_K.csv", **RT).query("sensibilidad == 'K-cov'").iterrows()
):
    h(
        "H7",
        "serie de 2 a 4 años como covariable (sin offset)",
        "2–4-year series as covariate (no offset)",
        r.desenlace,
        r.RRR_vs_observado,
        r.RRR_vs_observado_ic_inf,
        r.RRR_vs_observado_ic_sup,
        (r.RRR_modelado, r.RRR_modelado_ic_inf, r.RRR_modelado_ic_sup),
    )
cA = (
    pd.read_csv(MAIN / "04_model_a/coeficientes_modeloA.csv", **RT)
    .query("parametro == 't_postRSVpreF'")
    .set_index("desenlace")
)
for _, r in pd.read_csv(MAIN / "04_model_a/impacto_modeloA.csv", **RT).query("ventana == 'a'").iterrows():
    h(
        "H8",
        "Modelo A (sin términos de nirsevimab)",
        "Model A (no nirsevimab terms)",
        r.desenlace,
        r.RRR_vs_observado,
        r.RRR_vs_observado_ic_inf,
        r.RRR_vs_observado_ic_sup,
        (r.RRR_modelado, r.RRR_modelado_ic_inf, r.RRR_modelado_ic_sup),
        (cA.pct_cambio[r.desenlace], cA.p[r.desenlace]),
    )
for _, r in (
    pd.read_csv(BLOCK / "03_influential_weeks/excluir_bloques.csv", **RT)
    .query("modelo == 'P' and bloque == 'd'")
    .iterrows()
):
    h(
        "H9",
        "sin SE 1 a 8 de 2026 (fuera del ajuste y de la ventana)",
        "Excluding EW 1–8/2026 from the fit and from the impact window",
        r.desenlace,
        r.RRR,
        r.RRR_ic_inf,
        r.RRR_ic_sup,
        tend=(r["pct|t_postRSVpreF"], r["p|t_postRSVpreF"]),
    )
H = pd.DataFrame(H)
# ---------- complete output
F = F.merge(PLA.drop(columns=["familia", "especificacion"]), on=["codigo", "desenlace"], how="left")
TODO = pd.concat([F, FF, G, H], ignore_index=True)
base = b.RRR.to_dict()
TODO["RRR_referencia"] = TODO.RRR.where(TODO.RRR.notna(), TODO.RRR_modelada)
TODO["dif_vs_P_pp"] = TODO.RRR_referencia - TODO.desenlace.map(base)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
TODO.to_csv(AQUI / "sensibilidad_completa.csv", **Wk)
# ---------- range by outcome
rg = []
for d in DES:
    x = TODO[(TODO.desenlace == d) & (TODO.familia != "F")]
    lej = x[x.dif_vs_P_pp.abs() > 3]
    lo_, hi_ = x.loc[x.RRR_referencia.idxmin()], x.loc[x.RRR_referencia.idxmax()]
    xs = x[~x.codigo.isin(["H6", "H7"])]
    rg.append(
        dict(
            desenlace=d,
            RRR_P=base[d],
            n_especificaciones=len(x),
            RRR_min=lo_.RRR_referencia,
            especificacion_min=f"{lo_.codigo} {lo_.especificacion}",
            RRR_max=hi_.RRR_referencia,
            especificacion_max=f"{hi_.codigo} {hi_.especificacion}",
            RRR_min_sin_H6_H7=xs.RRR_referencia.min(),
            RRR_max_sin_H6_H7=xs.RRR_referencia.max(),
            n_a_mas_de_3_puntos=len(lej),
            a_mas_de_3_puntos="; ".join(
                f"{r.codigo} {r.especificacion} ({r.RRR_referencia:.1f}; {r.dif_vs_P_pp:+.1f})"
                for _, r in lej.iterrows()
            ),
            IC_que_incluyen_cero="; ".join(
                f"{r.codigo} {r.especificacion}"
                for _, r in x.iterrows()
                if (r.RRR_ic_inf if pd.notna(r.RRR_ic_inf) else r.RRR_modelada_ic_inf) <= 0
            ),
        )
    )
RG = pd.DataFrame(rg)
RG.to_csv(AQUI / "rango_por_desenlace.csv", **Wk)
# ---------- formatted table (built from sensibilidad_completa.csv)
K = pd.read_csv(AQUI / "sensibilidad_completa.csv", **RT)
FAMEN = {
    "base": "Primary",
    "A": "A. Seasonality",
    "B": "B. Trend",
    "C": "C. Pre-intervention period",
    "D": "D. Cut-points",
    "E": "E. End of series",
    "F": "F. Inference (same fit as Model P)",
    "G": "G. Autocorrelation model",
    "H": "H. Other specifications",
}
M_ = "\u2212"
ts = []
for cod in list(dict.fromkeys(K.codigo)):
    x = K[K.codigo == cod].set_index("desenlace")
    r = {"Family": FAMEN[x.familia.iloc[0]], "Specification": x.especificacion_en.iloc[0]}
    for d in DES:
        z = x.loc[d]
        v, lo, hi = (
            (z.RRR, z.RRR_ic_inf, z.RRR_ic_sup)
            if pd.notna(z.RRR)
            else (z.RRR_modelada, z.RRR_modelada_ic_inf, z.RRR_modelada_ic_sup)
        )
        r[f"{EN[d]}: RRR, % (95% CI)"] = f"{v:.1f} ({lo:.1f} to {hi:.1f})".replace("-", M_)
    ts.append(r)
TS = pd.DataFrame(ts)
TS.to_csv(AQUI / "sensibilidad_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
