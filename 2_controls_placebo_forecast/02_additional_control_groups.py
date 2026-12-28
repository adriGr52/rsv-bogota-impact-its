"""Same model without offset in two more control age groups: children aged 1 year (C1) and 1 to 4 years (C14).

What it does
    Fits the model of the previous script (negative binomial, no offset, level and trend terms for the two
    interventions, Fourier terms of 52 and 26 weeks) to the weekly counts of children aged 1 year and of children
    aged 1 to 4 years (weekly sum of the 1-year and 2-to-4-year counts). It saves the same outputs as the previous
    script, the crude ratio of ratios of infants under 1 year versus each control group, the comparability before
    the interventions, and a comparison of the four groups (L and C are read from the previous script).

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC), NLAGS = 5 lags; 1.96.
    Counterfactual: the four intervention terms set to zero. Simulation intervals: percentiles 2.5 and 97.5 of
    N_BOOT = 1000 multivariate normal draws; a new generator with seed SEED = 20260604 for each group, order
    hospitalization, intensive care, outpatient. The draws are saved.
    Crude ratio of ratios: moving-block bootstrap paired by calendar week, NREP = 2000 replicates, one generator
    with seed SEED (blocks of 4 weeks first, then of 8).
    Relative reduction of infants versus a control: 100 * (1 - (1 - RRR_L / 100) / (1 - RRR_control / 100)).
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab,
    t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    hosp_general_1a, uci_1a, consulta_ext_1a, hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read from <out>/2_controls_placebo_forecast/01_control_group_models/
    comparacion_cruda_razon_de_razones.csv, coeficientes_C_L.csv, impacto_C_L.csv, prueba_conjunta_C_L.csv.

Files written (in <out>/2_controls_placebo_forecast/02_additional_control_groups/)
    extracciones_{C1,C14}_{outcome}.csv, covarianza_{C1,C14}_{outcome}.csv, coeficientes_C1_C14.csv,
    tendencias_netas_C1_C14.csv, impacto_C1_C14.csv, razon_modelada_semanal_C1_C14.csv,
    prueba_conjunta_C1_C14.csv, serie_semanal_C1_C14.csv, comparacion_cruda_razon_de_razones.csv,
    conteos_SE1_45_por_anio.csv, comparabilidad_periodo_previo.csv, picos_anuales.csv, comparacion_controles.csv.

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
        description="Model without offset in two more control age groups (1 year and 1 to 4 years)."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
BLOCK = Path(ARGS.out) / "2_controls_placebo_forecast"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
S01 = BLOCK / "01_control_group_models"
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
GR = {"C1": "1 año", "C14": "1 a 4 años"}


def serie(g, d):
    if g == "C1":
        return T[f"{PRE[d]}_1a"].to_numpy(float)
    if g == "C14":
        return (T[f"{PRE[d]}_1a"] + T[f"{PRE[d]}_2a4a"]).to_numpy(float)
    if g == "L":
        return T[f"{PRE[d]}_lt1a"].to_numpy(float)
    raise KeyError(g)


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
for g, gn in GR.items():
    rng = np.random.default_rng(SEED)
    for d in DES:
        y = serie(g, d)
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
CO.to_csv(AQUI / "coeficientes_C1_C14.csv", **Wk)
TN.to_csv(AQUI / "tendencias_netas_C1_C14.csv", **Wk)
IM.to_csv(AQUI / "impacto_C1_C14.csv", **Wk)
SM.to_csv(AQUI / "razon_modelada_semanal_C1_C14.csv", **Wk)
WA.to_csv(AQUI / "prueba_conjunta_C1_C14.csv", **Wk)
SER.to_csv(AQUI / "serie_semanal_C1_C14.csv", **Wk)
# ---------- crude comparison, weeks 1 to 45: ratio of ratios versus infants under 1 year
W45 = T[T.semana <= 45].reset_index(drop=True)
ANIOS = [2023, 2024, 2025, 2026]


def mat(g, d):
    return (
        pd.DataFrame({"semana": W45.semana, "anio": W45.anio, "y": serie(g, d)[(T.semana <= 45).to_numpy()]})
        .pivot(index="semana", columns="anio", values="y")
        .loc[range(1, 46), ANIOS]
        .to_numpy(float)
    )


rngb = np.random.default_rng(SEED)


def indices(L):
    nb = int(np.ceil(45 / L))
    ini = rngb.integers(0, 45 - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :45]


IDX = {4: indices(4), 8: indices(8)}
cr = []
cnt = []
CR31 = pd.read_csv(S01 / "comparacion_cruda_razon_de_razones.csv", **RT).set_index(
    ["desenlace", "comparacion", "bloque_semanas"]
)
for d in DES:
    YL = mat("L", d)
    for g in GR:
        cnt.append(
            dict(desenlace=d, grupo_edad=GR[g], **{str(y_): int(mat(g, d)[:, j].sum()) for j, y_ in enumerate(ANIOS)})
        )
    for nom, cols in [("2026/2025", [2]), ("2026/2023-2025 (frente al promedio anual)", [0, 1, 2])]:

        def razon(Y_, ix=None):
            num = Y_[:, 3] if ix is None else Y_[ix, 3]
            den = Y_[:, cols] if ix is None else Y_[ix][:, :, cols]
            return (num.sum(axis=-1) if ix is not None else num.sum()) / (
                (den.sum(axis=(1, 2)) if ix is not None else den.sum()) / len(cols)
            )

        pv = lambda v: min(1.0, 2 * min((np.sum(v >= 1) + 1) / (NREP + 1), (np.sum(v <= 1) + 1) / (NREP + 1)))
        for L_ in (4, 8):
            rL = razon(YL)
            bL = razon(YL, IDX[L_])
            for g in GR:
                YC = mat(g, d)
                rC = razon(YC)
                bC = razon(YC, IDX[L_])
                rr = bL / bC
                cr.append(
                    dict(
                        control=g,
                        grupo_control=GR[g],
                        desenlace=d,
                        comparacion=nom,
                        bloque_semanas=L_,
                        razon_lt1a=rL,
                        lt1a_ic_inf=q(bL)[0],
                        lt1a_ic_sup=q(bL)[1],
                        razon_control=rC,
                        control_ic_inf=q(bC)[0],
                        control_ic_sup=q(bC)[1],
                        p_control=pv(bC),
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
B1L = pd.read_csv(S01 / "coeficientes_C_L.csv", **RT)
B1L = B1L[(B1L.modelo == "L") & (B1L.parametro == "tiempo_centrado")].set_index("desenlace")
for g in GR:
    for d in DES:
        yl, yc = serie("L", d), serie(g, d)
        assert (yl[pre] > 0).all() and (yc[pre] > 0).all(), "there are weeks with zero events"
        r_log = float(np.corrcoef(np.log(yl[pre]), np.log(yc[pre]))[0, 1])
        r_dif = float(np.corrcoef(np.diff(np.log(yl[pre])), np.diff(np.log(yc[pre])))[0, 1])
        b1 = CO[(CO.modelo == g) & (CO.desenlace == d) & (CO.parametro == "tiempo_centrado")].iloc[0]
        cb_.append(
            dict(
                control=g,
                grupo_control=GR[g],
                desenlace=d,
                n_semanas_previas=int(pre.sum()),
                correlacion_log_conteos_con_lt1a=r_log,
                correlacion_log_primeras_diferencias=r_dif,
                tendencia_previa_control_pct_semana=b1.pct_cambio,
                control_ic_inf=b1.pct_ic95_inf,
                control_ic_sup=b1.pct_ic95_sup,
                p_control=b1.p,
                tendencia_previa_L_pct_semana=B1L.pct_cambio[d],
                p_L=B1L.p[d],
            )
        )
        for an in ANIOS:
            mk = a == an
            i = np.where(mk)[0][np.argmax(yc[mk])]
            pk.append(
                dict(control=g, grupo_edad=GR[g], desenlace=d, anio=an, semana_pico=int(s[i]), valor_pico=int(yc[i]))
            )
CB = pd.DataFrame(cb_)
CB.to_csv(AQUI / "comparabilidad_periodo_previo.csv", **Wk)
PK = pd.DataFrame(pk)
PK.to_csv(AQUI / "picos_anuales.csv", index=False, encoding="utf-8-sig")
# ---------- comparison of the four groups (L and C are read from the previous script)
I31 = pd.read_csv(S01 / "impacto_C_L.csv", **RT)
W31 = pd.read_csv(S01 / "prueba_conjunta_C_L.csv", **RT)
IA = pd.concat([I31, IM])
IA = IA[IA.ventana == "a"].set_index(["modelo", "desenlace"])
WA_ = pd.concat([W31, WA]).set_index(["modelo", "desenlace"])
CRa = pd.concat(
    [
        CR31.reset_index()
        .assign(control="C")
        .rename(
            columns={"razon_2a4a": "razon_control", "c2a4a_ic_inf": "control_ic_inf", "c2a4a_ic_sup": "control_ic_sup"}
        ),
        CR,
    ]
)
CRa = CRa[CRa.bloque_semanas == 4].set_index(["control", "desenlace", "comparacion"])
cg = []
NG = {"L": "menores de 1 año", "C": "2 a 4 años", "C1": "1 año", "C14": "1 a 4 años"}
for d in DES:
    for g in ("L", "C", "C1", "C14"):
        r = IA.loc[(g, d)]
        fila = dict(
            desenlace=d,
            modelo=g,
            grupo_edad=NG[g],
            RRR_vs_observado=r.RRR_vs_observado,
            RRR_vs_observado_ic_inf=r.RRR_vs_observado_ic_inf,
            RRR_vs_observado_ic_sup=r.RRR_vs_observado_ic_sup,
            RRR_modelado=r.RRR_modelado,
            RRR_modelado_ic_inf=r.RRR_modelado_ic_inf,
            RRR_modelado_ic_sup=r.RRR_modelado_ic_sup,
            p_prueba_conjunta=WA_.loc[(g, d)].p_chi2,
            chi2_prueba_conjunta=WA_.loc[(g, d)].estadistico_chi2,
        )
        if g != "L":
            l = IA.loc[("L", d)]
            fila["reduccion_relativa_L_vs_control_obs_pct"] = 100 * (
                1 - (1 - l.RRR_vs_observado / 100) / (1 - r.RRR_vs_observado / 100)
            )
            fila["reduccion_relativa_L_vs_control_modelado_pct"] = 100 * (
                1 - (1 - l.RRR_modelado / 100) / (1 - r.RRR_modelado / 100)
            )
            for nom, et in [
                ("2026/2025", "2026_2025"),
                ("2026/2023-2025 (frente al promedio anual)", "2026_2023_2025"),
            ]:
                c_ = CRa.loc[(g, d, nom)]
                fila[f"razon_de_razones_{et}"] = c_.razon_de_razones
                fila[f"razon_de_razones_{et}_ic_inf"] = c_.rr_ic_inf
                fila[f"razon_de_razones_{et}_ic_sup"] = c_.rr_ic_sup
                fila[f"razon_cruda_control_{et}"] = c_.razon_control
        cg.append(fila)
CG = pd.DataFrame(cg)
CG.to_csv(AQUI / "comparacion_controles.csv", **Wk)
print("outputs written to:", AQUI)
