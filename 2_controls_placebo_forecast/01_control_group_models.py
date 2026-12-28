"""Same model in a control age group (children aged 2 to 4 years, model C) and in infants under 1 year without offset (model L).

What it does
    Fits, for three weekly outcomes (general hospitalization, intensive care admission, outpatient visit) and for
    each of the two age groups, the negative binomial model with a linear pre-intervention trend, level and trend
    terms for the two interventions (maternal RSVpreF vaccination and nirsevimab) and Fourier terms of 52 and 26
    weeks, WITHOUT an offset (weekly counts). It saves coefficients, covariance matrices, net trends, a joint Wald
    test of the four intervention terms, the impact in three periods with two contrasts, the weekly series and the
    weekly ratio of fitted to counterfactual. It then compares the relative reductions with those of infants under
    1 year with the live-birth offset (read from the first block), computes a crude ratio of ratios for
    epidemiological weeks 1 to 45, and describes the comparability of the two series before the interventions.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit, sum((y - mu)^2 - y) / sum(mu^2).
    Covariance: Newey-West (HAC) with NLAGS = 5 lags; 95% intervals with 1.96; delta method for
    log(fitted / counterfactual). Counterfactual: the four intervention terms set to zero.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws of the coefficients;
    a new generator with seed SEED = 20260604 for each age group, used in the order hospitalization, intensive care,
    outpatient. The draws are saved.
    Crude ratio of ratios: moving-block bootstrap paired by calendar week, NREP = 2000 replicates, one generator
    with seed SEED (indices for blocks of 4 weeks first, then for blocks of 8), the same blocks for both groups and
    both periods; p = 2 * min(P(R >= 1), P(R <= 1)) with the (+1)/(B+1) correction.
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab,
    t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read from <out>/1_main_model/
    02_cumulative_impact/impacto_acumulado.csv, 03_fitted_vs_counterfactual/contraste_modelado.csv.

Files written (in <out>/2_controls_placebo_forecast/01_control_group_models/)
    extracciones_{C,L}_{outcome}.csv, covarianza_{C,L}_{outcome}.csv, coeficientes_C_L.csv,
    tendencias_netas_C_L.csv, impacto_C_L.csv, razon_modelada_semanal_C_L.csv, prueba_conjunta_C_L.csv,
    serie_semanal_C_L.csv, comparacion_control.csv, comparacion_cruda_razon_de_razones.csv,
    conteos_SE1_45_por_anio.csv, comparabilidad_periodo_previo.csv, picos_anuales.csv.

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
    ap = argparse.ArgumentParser(
        description="Model without offset in the 2-to-4-year control group and in infants under 1 year."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
BLOCK = Path(ARGS.out) / "2_controls_placebo_forecast"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
SEED = 20260604
N_BOOT = 1000
NLAGS = 5
NREP = 2000
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
n = len(T)
print("table:", f.name, "| rows", n)
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
GR = {"C": ("2a4a", "2 a 4 años"), "L": ("lt1a", "menores de 1 año")}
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
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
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
X = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
Xc = X.copy()
for z in ZERO:
    Xc[:, names.index(z)] = 0
a, s = T.anio.to_numpy(), T.semana.to_numpy()
post = ((a == 2025) & (s >= 47)) | (a == 2026)
VENT = [
    ("a", "SE 47/2025 a SE 45/2026 (principal)", post),
    ("b", "SE 1 a SE 45 de 2026", a == 2026),
    ("c", "SE 47/2025 a SE 31/2026", ((a == 2025) & (s >= 47)) | ((a == 2026) & (s <= 31))),
]
TRAMOS = [
    ("antes de SE 47/2025: beta1", ["tiempo_centrado"]),
    ("SE 47/2025 a SE 8/2026: beta1 + beta3", ["tiempo_centrado", "t_postRSVpreF"]),
    ("desde SE 9/2026: beta1 + beta3 + beta5", ["tiempo_centrado", "t_postRSVpreF", "t_postNirsevimab"]),
    ("cambio frente al periodo previo desde SE 9/2026: beta3 + beta5", ["t_postRSVpreF", "t_postNirsevimab"]),
]
q = lambda v: np.quantile(v, [0.025, 0.975])
co = []
tn = []
imp = []
sem = []
wal = []
SER = T[["anio", "semana", "fec_inicio_SE", "tiempo_centrado", "pre_post_RSVpreF", "pre_post_Nirsevimab"]].copy()
for g, (suf, gn) in GR.items():
    rng = np.random.default_rng(SEED)
    for d in DES:
        y = T[f"{PRE[d]}_{suf}"].to_numpy(float)
        mu = sm.GLM(y, X, family=sm.families.Poisson()).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        assert alpha > 0, f"non-positive moment estimate of alpha ({g}, {d})"
        m = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
        vc = np.asarray(cov_hac(m, nlags=NLAGS))
        beta = np.asarray(m.params)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        pd.DataFrame(bb, columns=names).rename_axis("extraccion").to_csv(
            AQUI / f"extracciones_{g}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
        )
        pd.DataFrame(vc, index=names, columns=names).to_csv(
            AQUI / f"covarianza_{g}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
        )
        for i, nm in enumerate(names):
            b, e = float(beta[i]), float(se[i])
            p = float(2 * stats.norm.sf(abs(b / e)))
            lo, hi = b - 1.96 * e, b + 1.96 * e
            co.append(
                dict(
                    modelo=g,
                    grupo_edad=gn,
                    desenlace=d,
                    parametro=nm,
                    descripcion=DESC[nm],
                    beta=b,
                    se_NW=e,
                    ic95_beta_inf=lo,
                    ic95_beta_sup=hi,
                    pct_cambio=100 * (np.exp(b) - 1),
                    pct_ic95_inf=100 * (np.exp(lo) - 1),
                    pct_ic95_sup=100 * (np.exp(hi) - 1),
                    z=b / e,
                    p=p,
                    n=n,
                    rezagos_NW=NLAGS,
                    alpha=alpha,
                )
            )
        for tramo, comb in TRAMOS:
            c = np.array([1.0 if k in comb else 0.0 for k in names])
            e_ = float(c @ beta)
            s_ = float(np.sqrt(c @ vc @ c))
            p = float(2 * stats.norm.sf(abs(e_ / s_)))
            lo, hi = e_ - 1.96 * s_, e_ + 1.96 * s_
            tn.append(
                dict(
                    modelo=g,
                    grupo_edad=gn,
                    desenlace=d,
                    tramo=tramo,
                    estimado_log=e_,
                    se_NW=s_,
                    pct_por_semana=100 * (np.exp(e_) - 1),
                    pct_ic95_inf=100 * (np.exp(lo) - 1),
                    pct_ic95_sup=100 * (np.exp(hi) - 1),
                    p=p,
                )
            )
        idx = [names.index(z) for z in ZERO]
        W = float(beta[idx] @ np.linalg.solve(vc[np.ix_(idx, idx)], beta[idx]))
        pW = float(stats.chi2.sf(W, 4))
        F = W / 4
        pF = float(stats.f.sf(F, 4, n - len(names)))
        wal.append(
            dict(
                modelo=g,
                grupo_edad=gn,
                desenlace=d,
                hipotesis="los cuatro términos de intervención = 0",
                estadistico_chi2=W,
                gl=4,
                p_chi2=pW,
                estadistico_F=F,
                gl_den=n - len(names),
                p_F=pF,
                alpha=alpha,
            )
        )
        fit = np.exp(X @ beta)
        cf = np.exp(Xc @ beta)
        fb = np.exp(X @ bb.T).T
        cb = np.exp(Xc @ bb.T).T
        band = np.quantile(cb, [0.025, 0.975], axis=0)
        for k, v in [("obs", y), ("ajustado", fit), ("cf", cf), ("cf_p2.5", band[0]), ("cf_p97.5", band[1])]:
            SER[f"{g}_{d}_{k}"] = v
        for cod, vn, mk in VENT:
            O, A_, C_ = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
            Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
            e1b, r1b, e2b, r2b = Cb - O, 100 * (Cb - O) / Cb, Cb - Ab, 100 * (1 - Ab / Cb)
            gdl = (fit[mk] @ X[mk]) / A_ - (cf[mk] @ Xc[mk]) / C_
            sd = float(np.sqrt(gdl @ vc @ gdl))
            lr = np.log(A_ / C_)
            r = dict(
                modelo=g,
                grupo_edad=gn,
                desenlace=d,
                ventana=cod,
                ventana_desc=vn,
                n_semanas=int(mk.sum()),
                observado=O,
                ajustado=A_,
                contrafactual=C_,
                contrafactual_ic_inf=q(Cb)[0],
                contrafactual_ic_sup=q(Cb)[1],
                diferencia_vs_observado=C_ - O,
                diferencia_vs_observado_ic_inf=q(e1b)[0],
                diferencia_vs_observado_ic_sup=q(e1b)[1],
                RRR_vs_observado=100 * (C_ - O) / C_,
                RRR_vs_observado_ic_inf=q(r1b)[0],
                RRR_vs_observado_ic_sup=q(r1b)[1],
                diferencia_modelado=C_ - A_,
                diferencia_modelado_ic_inf=q(e2b)[0],
                diferencia_modelado_ic_sup=q(e2b)[1],
                RRR_modelado=100 * (1 - A_ / C_),
                RRR_modelado_ic_inf=q(r2b)[0],
                RRR_modelado_ic_sup=q(r2b)[1],
                RRR_modelado_delta_ic_inf=100 * (1 - np.exp(lr + 1.96 * sd)),
                RRR_modelado_delta_ic_sup=100 * (1 - np.exp(lr - 1.96 * sd)),
                z_log_razon=lr / sd,
                p_log_razon=float(2 * stats.norm.sf(abs(lr / sd))),
                alpha=alpha,
            )
            imp.append(r)
        rz = fit[post] / cf[post]
        lo, hi = np.quantile(fb[:, post] / cb[:, post], [0.025, 0.975], axis=0)
        for i, t in enumerate(np.where(post)[0]):
            sem.append(
                dict(
                    modelo=g,
                    grupo_edad=gn,
                    desenlace=d,
                    anio=int(a[t]),
                    semana=int(s[t]),
                    fec_inicio_SE=T.fec_inicio_SE[t],
                    ajustado=fit[t],
                    contrafactual=cf[t],
                    observado=y[t],
                    razon_ajustado_cf=rz[i],
                    razon_ic_inf=lo[i],
                    razon_ic_sup=hi[i],
                    brecha_pct=100 * (1 - rz[i]),
                    brecha_pct_ic_inf=100 * (1 - hi[i]),
                    brecha_pct_ic_sup=100 * (1 - lo[i]),
                )
            )
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
CO = pd.DataFrame(co)
TN = pd.DataFrame(tn)
IM = pd.DataFrame(imp)
SM = pd.DataFrame(sem)
WA = pd.DataFrame(wal)
CO.to_csv(AQUI / "coeficientes_C_L.csv", **Wk)
TN.to_csv(AQUI / "tendencias_netas_C_L.csv", **Wk)
IM.to_csv(AQUI / "impacto_C_L.csv", **Wk)
SM.to_csv(AQUI / "razon_modelada_semanal_C_L.csv", **Wk)
WA.to_csv(AQUI / "prueba_conjunta_C_L.csv", **Wk)
SER.to_csv(AQUI / "serie_semanal_C_L.csv", **Wk)
# ---------- comparison with infants under 1 year with the live-birth offset (first block)
I22 = pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT).set_index(["desenlace", "ventana"])
K23 = pd.read_csv(MAIN / "03_fitted_vs_counterfactual/contraste_modelado.csv", **RT).set_index(["desenlace", "ventana"])
IX = IM.set_index(["modelo", "desenlace", "ventana"])
cc = []
for d in DES:
    for cod, vn, _ in VENT:
        l, c = IX.loc[("L", d, cod)], IX.loc[("C", d, cod)]
        b2, k3 = I22.loc[(d, cod)], K23.loc[(d, cod)]
        for contraste, off, L_, C_ in [
            (
                "contrafactual frente a observado",
                (b2.RRR, b2.RRR_ic_inf, b2.RRR_ic_sup),
                ("RRR_vs_observado",),
                ("RRR_vs_observado",),
            ),
            (
                "modelado contra modelado",
                (k3.RRR_modelado, k3.RRR_modelado_ic_inf, k3.RRR_modelado_ic_sup),
                ("RRR_modelado",),
                ("RRR_modelado",),
            ),
        ]:
            k = L_[0]
            cc.append(
                dict(
                    desenlace=d,
                    ventana=cod,
                    ventana_desc=vn,
                    contraste=contraste,
                    RRR_lt1a_con_offset=off[0],
                    lt1a_con_offset_ic_inf=off[1],
                    lt1a_con_offset_ic_sup=off[2],
                    RRR_L_lt1a_sin_offset=l[k],
                    L_ic_inf=l[k + "_ic_inf"],
                    L_ic_sup=l[k + "_ic_sup"],
                    RRR_C_2a4a_sin_offset=c[k],
                    C_ic_inf=c[k + "_ic_inf"],
                    C_ic_sup=c[k + "_ic_sup"],
                    diferencia_L_menos_C_pp=l[k] - c[k],
                    diferencia_offset_menos_L_pp=off[0] - l[k],
                )
            )
CC = pd.DataFrame(cc)
CC.to_csv(AQUI / "comparacion_control.csv", **Wk)
# ---------- crude comparison, weeks 1 to 45: ratio of ratios with a paired moving-block bootstrap
W45 = T[T.semana <= 45]
ANIOS = [2023, 2024, 2025, 2026]
Y = {
    (g, d): W45.pivot(index="semana", columns="anio", values=f"{PRE[d]}_{GR[g][0]}")
    .loc[range(1, 46), ANIOS]
    .to_numpy(float)
    for g in GR
    for d in DES
}
rngb = np.random.default_rng(SEED)


def indices(L):
    nb = int(np.ceil(45 / L))
    ini = rngb.integers(0, 45 - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :45]


IDX = {4: indices(4), 8: indices(8)}
cr = []
cnt = []
for d in DES:
    for g in GR:
        cnt.append(
            dict(
                desenlace=d, grupo_edad=GR[g][1], **{str(y_): int(Y[(g, d)][:, j].sum()) for j, y_ in enumerate(ANIOS)}
            )
        )
    for nom, cols in [("2026/2025", [2]), ("2026/2023-2025 (frente al promedio anual)", [0, 1, 2])]:

        def razon(g, ix=None):
            y_ = Y[(g, d)]
            num = y_[:, 3] if ix is None else y_[ix, 3]
            den = y_[:, cols] if ix is None else y_[ix][:, :, cols]
            return (num.sum(axis=-1) if ix is not None else num.sum()) / (
                (den.sum(axis=(1, 2)) if ix is not None else den.sum()) / len(cols)
            )

        rL, rC = razon("L"), razon("C")
        for L_ in (4, 8):
            bL, bC = razon("L", IDX[L_]), razon("C", IDX[L_])
            rr = bL / bC
            pv = lambda v: min(1.0, 2 * min((np.sum(v >= 1) + 1) / (NREP + 1), (np.sum(v <= 1) + 1) / (NREP + 1)))
            cr.append(
                dict(
                    desenlace=d,
                    comparacion=nom,
                    bloque_semanas=L_,
                    razon_lt1a=rL,
                    lt1a_ic_inf=q(bL)[0],
                    lt1a_ic_sup=q(bL)[1],
                    p_lt1a=pv(bL),
                    razon_2a4a=rC,
                    c2a4a_ic_inf=q(bC)[0],
                    c2a4a_ic_sup=q(bC)[1],
                    p_2a4a=pv(bC),
                    razon_de_razones=rL / rC,
                    rr_ic_inf=q(rr)[0],
                    rr_ic_sup=q(rr)[1],
                    p_razon_de_razones=pv(rr),
                    replicas=NREP,
                )
            )
CR = pd.DataFrame(cr)
CR.to_csv(AQUI / "comparacion_cruda_razon_de_razones.csv", **Wk)
CN = pd.DataFrame(cnt)
CN.to_csv(AQUI / "conteos_SE1_45_por_anio.csv", index=False, encoding="utf-8-sig")
# ---------- comparability before the interventions
pre = ~post
cb_ = []
pk = []
for d in DES:
    yl, yc = T[f"{PRE[d]}_lt1a"].to_numpy(float), T[f"{PRE[d]}_2a4a"].to_numpy(float)
    assert (yl[pre] > 0).all() and (yc[pre] > 0).all(), "there are weeks with zero events: the logarithm is not defined"
    r_log = float(np.corrcoef(np.log(yl[pre]), np.log(yc[pre]))[0, 1])
    r_dif = float(np.corrcoef(np.diff(np.log(yl[pre])), np.diff(np.log(yc[pre])))[0, 1])
    b1 = CO[(CO.desenlace == d) & (CO.parametro == "tiempo_centrado")].set_index("modelo")
    cb_.append(
        dict(
            desenlace=d,
            n_semanas_previas=int(pre.sum()),
            correlacion_log_conteos=r_log,
            correlacion_log_primeras_diferencias=r_dif,
            tendencia_previa_L_pct_semana=b1.pct_cambio["L"],
            L_ic_inf=b1.pct_ic95_inf["L"],
            L_ic_sup=b1.pct_ic95_sup["L"],
            p_L=b1.p["L"],
            tendencia_previa_C_pct_semana=b1.pct_cambio["C"],
            C_ic_inf=b1.pct_ic95_inf["C"],
            C_ic_sup=b1.pct_ic95_sup["C"],
            p_C=b1.p["C"],
        )
    )
    for g, yy in [("L", yl), ("C", yc)]:
        for an in ANIOS:
            mk = a == an
            i = np.where(mk)[0][np.argmax(yy[mk])]
            pk.append(
                dict(
                    desenlace=d,
                    grupo_edad=GR[g][1],
                    anio=an,
                    semana_pico=int(s[i]),
                    valor_pico=int(yy[i]),
                    semanas_del_anio_en_la_serie=int(mk.sum()),
                )
            )
CB = pd.DataFrame(cb_)
CB.to_csv(AQUI / "comparabilidad_periodo_previo.csv", **Wk)
PK = pd.DataFrame(pk)
PK.to_csv(AQUI / "picos_anuales.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
