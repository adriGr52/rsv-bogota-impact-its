"""Controlled interrupted time series: counts of infants under 1 year with the control group as the offset.

What it does
    Fits the model for the weekly counts of infants under 1 year changing only the offset: the log of the weekly
    count of a control age group in the same outcome, so that the ratio infants / control is modelled. Models:
    K (control 2 to 4 years), K1 (1 year), K14 (1 to 4 years). It saves coefficients, covariance matrices, net
    trends, a joint Wald test, the impact in three periods, the gap by sub-period (next to the gap of the model
    without control, from the first block), residual diagnostics, two sensitivity analyses for K (control as a
    covariate; a third harmonic) and a comparison table.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC), NLAGS = 5 lags; 1.96;
    delta method for log(fitted / counterfactual). Counterfactual: the four intervention terms set to zero.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; a new generator
    with seed SEED = 20260604 for each model and for each sensitivity analysis, order hospitalization, intensive
    care, outpatient. The draws of K, K1 and K14 are saved.
    Diagnostics: autocorrelation of Pearson residuals (lags 1 to 8) and Ljung-Box test (lags 5 and 8).
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, log_nv, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab,
    t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    hosp_general_1a, uci_1a, consulta_ext_1a, hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read
    <out>/1_main_model/02_cumulative_impact/: serie_semanal_obs_cf.csv, extracciones_{outcome}.csv,
    impacto_acumulado.csv. <out>/2_controls_placebo_forecast/01_control_group_models/: impacto_C_L.csv,
    comparacion_cruda_razon_de_razones.csv. <out>/2_controls_placebo_forecast/02_additional_control_groups/:
    comparacion_cruda_razon_de_razones.csv.

Files written (in <out>/2_controls_placebo_forecast/03_controlled_series/)
    extracciones_{K,K1,K14}_{outcome}.csv, covarianza_{K,K1,K14}_{outcome}.csv, coeficientes_controlado.csv,
    tendencias_netas_controlado.csv, impacto_controlado.csv, prueba_conjunta_controlado.csv,
    brecha_por_subperiodo.csv, diagnostico_controlado.csv, razon_semanal_K.csv, sensibilidad_K.csv,
    comparacion_controlada.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Controlled interrupted time series: infants under 1 year with the control group as the offset."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
BLOCK = Path(ARGS.out) / "2_controls_placebo_forecast"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
P02 = MAIN / "02_cumulative_impact"
RT = dict(float_precision="round_trip")
SEED = 20260604
N_BOOT = 1000
NLAGS = 5
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
n = len(T)
print("table:", f.name, "| rows", n)
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
KS = {
    "K": ("2 a 4 años", "controlado, offset 2 a 4 años"),
    "K1": ("1 año", "controlado, offset 1 año"),
    "K14": ("1 a 4 años", "controlado, offset 1 a 4 años"),
}


def ctrl(k, d):
    return {"K": T[f"{PRE[d]}_2a4a"], "K1": T[f"{PRE[d]}_1a"], "K14": T[f"{PRE[d]}_1a"] + T[f"{PRE[d]}_2a4a"]}[
        k
    ].to_numpy(float)


mn = {(k, d): int(ctrl(k, d).min()) for k in KS for d in DES}
assert min(mn.values()) > 0, "there are weeks with zero events of the control group"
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
pre = ~post
VENT = [
    ("a", "SE 47/2025 a SE 45/2026 (principal)", post),
    ("b", "SE 1 a SE 45 de 2026", a == 2026),
    ("c", "SE 47/2025 a SE 31/2026", ((a == 2025) & (s >= 47)) | ((a == 2026) & (s <= 31))),
]
SUB = [("SE 47-53/2025", (a == 2025) & (s >= 47))] + [
    (f"SE {i}-{j}/2026", (a == 2026) & (s >= i) & (s <= j))
    for i, j in [(1, 4), (5, 8), (9, 13), (14, 17), (18, 22), (23, 26), (27, 31), (32, 35), (36, 40), (41, 45)]
]
TRAMOS = [
    ("antes de SE 47/2025: beta1", ["tiempo_centrado"]),
    ("SE 47/2025 a SE 8/2026: beta1 + beta3", ["tiempo_centrado", "t_postRSVpreF"]),
    ("desde SE 9/2026: beta1 + beta3 + beta5", ["tiempo_centrado", "t_postRSVpreF", "t_postNirsevimab"]),
    ("cambio frente al periodo previo desde SE 9/2026: beta3 + beta5", ["t_postRSVpreF", "t_postNirsevimab"]),
]
q = lambda v: np.quantile(v, [0.025, 0.975])


def ajustar(y, Xm, off):
    mu = sm.GLM(y, Xm, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0, "non-positive moment estimate of alpha"
    m = sm.GLM(y, Xm, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
    return m, np.asarray(cov_hac(m, nlags=NLAGS)), np.asarray(m.params), alpha


def impacto(y, fit, cf, fb, cb, Xm, Xmc, vc, mk):
    O, A_, C_ = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
    Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
    e1b, r1b, e2b, r2b = Cb - O, 100 * (Cb - O) / Cb, Cb - Ab, 100 * (1 - Ab / Cb)
    g = (fit[mk] @ Xm[mk]) / A_ - (cf[mk] @ Xmc[mk]) / C_
    sd = float(np.sqrt(g @ vc @ g))
    lr = np.log(A_ / C_)
    return dict(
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
    )


co = []
tn = []
imp = []
wal = []
sub = []
dg = []
SER = T[["anio", "semana", "fec_inicio_SE", "tiempo_centrado", "pre_post_RSVpreF", "pre_post_Nirsevimab"]].copy()
for k, (cn, _) in KS.items():
    rng = np.random.default_rng(SEED)
    for d in DES:
        y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
        c_ = ctrl(k, d)
        off = np.log(c_)
        m, vc, beta, alpha = ajustar(y, X, off)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        pd.DataFrame(bb, columns=names).rename_axis("extraccion").to_csv(
            AQUI / f"extracciones_{k}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
        )
        pd.DataFrame(vc, index=names, columns=names).to_csv(
            AQUI / f"covarianza_{k}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
        )
        for i, nm in enumerate(names):
            b, e = float(beta[i]), float(se[i])
            p = float(2 * stats.norm.sf(abs(b / e)))
            lo, hi = b - 1.96 * e, b + 1.96 * e
            co.append(
                dict(
                    modelo=k,
                    control=cn,
                    desenlace=d,
                    parametro=nm,
                    descripcion=DESC[nm],
                    beta=b,
                    se_NW=e,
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
            c = np.array([1.0 if kk in comb else 0.0 for kk in names])
            e_ = float(c @ beta)
            s_ = float(np.sqrt(c @ vc @ c))
            p = float(2 * stats.norm.sf(abs(e_ / s_)))
            lo, hi = e_ - 1.96 * s_, e_ + 1.96 * s_
            tn.append(
                dict(
                    modelo=k,
                    control=cn,
                    desenlace=d,
                    tramo=tramo,
                    pct_por_semana=100 * (np.exp(e_) - 1),
                    pct_ic95_inf=100 * (np.exp(lo) - 1),
                    pct_ic95_sup=100 * (np.exp(hi) - 1),
                    p=p,
                )
            )
        ix = [names.index(z) for z in ZERO]
        W = float(beta[ix] @ np.linalg.solve(vc[np.ix_(ix, ix)], beta[ix]))
        pW = float(stats.chi2.sf(W, 4))
        pF = float(stats.f.sf(W / 4, 4, n - len(names)))
        wal.append(
            dict(
                modelo=k,
                control=cn,
                desenlace=d,
                estadistico_chi2=W,
                gl=4,
                p_chi2=pW,
                estadistico_F=W / 4,
                gl_den=n - len(names),
                p_F=pF,
                alpha=alpha,
            )
        )
        fit = np.exp(X @ beta + off)
        cf = np.exp(Xc @ beta + off)
        fb = np.exp(X @ bb.T + off[:, None]).T
        cb = np.exp(Xc @ bb.T + off[:, None]).T
        if k == "K":
            band = np.quantile(np.exp(Xc @ bb.T).T, [0.025, 0.975], axis=0)
            for kk, v in [
                ("razon_obs", y / c_),
                ("razon_ajustada", np.exp(X @ beta)),
                ("razon_cf", np.exp(Xc @ beta)),
                ("razon_cf_p2.5", band[0]),
                ("razon_cf_p97.5", band[1]),
            ]:
                SER[f"{d}_{kk}"] = v
        for cod, vn, mk in VENT:
            r = impacto(y, fit, cf, fb, cb, X, Xc, vc, mk)
            imp.append(dict(modelo=k, control=cn, desenlace=d, ventana=cod, ventana_desc=vn, **r, alpha=alpha))
        for nom, mk in SUB:
            O, C_ = y[mk].sum(), cf[mk].sum()
            gb = 100 * (1 - O / cb[:, mk].sum(axis=1))
            sub.append(
                dict(
                    modelo=k,
                    control=cn,
                    desenlace=d,
                    subperiodo=nom,
                    n_semanas=int(mk.sum()),
                    observado=O,
                    contrafactual=C_,
                    brecha_pct=100 * (1 - O / C_),
                    brecha_ic_inf=q(gb)[0],
                    brecha_ic_sup=q(gb)[1],
                )
            )
        rp = np.asarray(m.resid_pearson)
        ac = acf(rp, nlags=8, fft=False)
        lb = acorr_ljungbox(rp, lags=[5, 8], return_df=True)
        ry = {int(an): float(y[pre & (a == an)].sum() / fit[pre & (a == an)].sum()) for an in (2023, 2024, 2025)}
        dg.append(
            dict(
                modelo=k,
                control=cn,
                desenlace=d,
                alpha=alpha,
                dispersion_pearson_chi2_gl=float(m.pearson_chi2 / m.df_resid),
                desviacion_gl=float(m.deviance / m.df_resid),
                **{f"acf_{i}": float(ac[i]) for i in range(1, 9)},
                banda_95_acf=1.96 / np.sqrt(n),
                ljung_box_Q5=float(lb.lb_stat[5]),
                ljung_box_p5=float(lb.lb_pvalue[5]),
                ljung_box_Q8=float(lb.lb_stat[8]),
                ljung_box_p8=float(lb.lb_pvalue[8]),
                **{f"obs_sobre_ajustado_previo_{an}": v for an, v in ry.items()},
            )
        )
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
CO = pd.DataFrame(co)
TN = pd.DataFrame(tn)
IM = pd.DataFrame(imp)
WA = pd.DataFrame(wal)
SB = pd.DataFrame(sub)
DG = pd.DataFrame(dg)
# gap without control in the same sub-periods (weekly series and saved draws of the first block)
S22 = pd.read_csv(P02 / "serie_semanal_obs_cf.csv", **RT)
offnv = T.log_nv.to_numpy(float)
sc = []
for d in DES:
    E = pd.read_csv(P02 / f"extracciones_{d}.csv", index_col=0, **RT).to_numpy(float)
    cbn = np.exp(Xc @ E.T + offnv[:, None]).T
    o_, c_ = S22[f"{d}_obs"].to_numpy(float), S22[f"{d}_cf"].to_numpy(float)
    for nom, mk in SUB:
        gb = 100 * (1 - o_[mk].sum() / cbn[:, mk].sum(axis=1))
        sc.append(
            dict(
                desenlace=d,
                subperiodo=nom,
                brecha_sin_control_pct=100 * (1 - o_[mk].sum() / c_[mk].sum()),
                sin_control_ic_inf=q(gb)[0],
                sin_control_ic_sup=q(gb)[1],
            )
        )
SB = SB.merge(pd.DataFrame(sc), on=["desenlace", "subperiodo"], how="left", validate="m:1")
CO.to_csv(AQUI / "coeficientes_controlado.csv", **Wk)
TN.to_csv(AQUI / "tendencias_netas_controlado.csv", **Wk)
IM.to_csv(AQUI / "impacto_controlado.csv", **Wk)
WA.to_csv(AQUI / "prueba_conjunta_controlado.csv", **Wk)
SB.to_csv(AQUI / "brecha_por_subperiodo.csv", **Wk)
DG.to_csv(AQUI / "diagnostico_controlado.csv", **Wk)
SER.to_csv(AQUI / "razon_semanal_K.csv", **Wk)
# ---------- sensitivity analyses for K
sen = []
yK = {d: T[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES}
t = T.tiempo_centrado.to_numpy(float)
for et, desc in [
    ("K-cov", "control como covariable (log del conteo, coeficiente libre), sin offset"),
    ("K-3arm", "offset 2 a 4 años con un tercer armónico (periodo 52/3)"),
]:
    rng = np.random.default_rng(SEED)
    for d in DES:
        c_ = ctrl("K", d)
        if et == "K-cov":
            Xm = np.column_stack([X, np.log(c_)])
            nm_ = names + ["log_control"]
            off = np.zeros(n)
        else:
            Xm = np.column_stack([X, np.sin(2 * np.pi * 3 * t / 52), np.cos(2 * np.pi * 3 * t / 52)])
            nm_ = names + ["sin_17", "cos_17"]
            off = np.log(c_)
        Xmc = Xm.copy()
        for z_ in ZERO:
            Xmc[:, nm_.index(z_)] = 0
        m, vc, beta, alpha = ajustar(yK[d], Xm, off)
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        fit = np.exp(Xm @ beta + off)
        cf = np.exp(Xmc @ beta + off)
        fb = np.exp(Xm @ bb.T + off[:, None]).T
        cb = np.exp(Xmc @ bb.T + off[:, None]).T
        r = impacto(yK[d], fit, cf, fb, cb, Xm, Xmc, vc, post)
        ix = [nm_.index(z_) for z_ in ZERO]
        W = float(beta[ix] @ np.linalg.solve(vc[np.ix_(ix, ix)], beta[ix]))
        ex = {}
        if et == "K-cov":
            j = nm_.index("log_control")
            sj = float(np.sqrt(vc[j, j]))
            ex = dict(
                coef_log_control=float(beta[j]),
                coef_log_control_ic_inf=float(beta[j] - 1.96 * sj),
                coef_log_control_ic_sup=float(beta[j] + 1.96 * sj),
                p_coef_igual_1=float(2 * stats.norm.sf(abs((beta[j] - 1) / sj))),
            )
        sen.append(
            dict(
                sensibilidad=et,
                descripcion=desc,
                desenlace=d,
                alpha=alpha,
                AIC=float(m.aic),
                **{
                    kk: r[kk]
                    for kk in (
                        "observado",
                        "ajustado",
                        "contrafactual",
                        "RRR_vs_observado",
                        "RRR_vs_observado_ic_inf",
                        "RRR_vs_observado_ic_sup",
                        "RRR_modelado",
                        "RRR_modelado_ic_inf",
                        "RRR_modelado_ic_sup",
                        "p_log_razon",
                    )
                },
                chi2_conjunta=W,
                p_conjunta=float(stats.chi2.sf(W, 4)),
                **ex,
            )
        )
SE = pd.DataFrame(sen)
SE.to_csv(AQUI / "sensibilidad_K.csv", **Wk)
IXK = IM.set_index(["modelo", "desenlace", "ventana"])
# ---------- comparison
I22 = pd.read_csv(P02 / "impacto_acumulado.csv", **RT)
I22 = I22[I22.ventana == "a"].set_index("desenlace")
I31 = pd.read_csv(BLOCK / "01_control_group_models/impacto_C_L.csv", **RT)
L = I31[(I31.modelo == "L") & (I31.ventana == "a")].set_index("desenlace")
C31 = pd.read_csv(BLOCK / "01_control_group_models/comparacion_cruda_razon_de_razones.csv", **RT)
C31 = C31[C31.bloque_semanas == 4].set_index(["desenlace", "comparacion"])
C32 = pd.read_csv(BLOCK / "02_additional_control_groups/comparacion_cruda_razon_de_razones.csv", **RT)
C32 = C32[C32.bloque_semanas == 4].set_index(["control", "desenlace", "comparacion"])
cmp = []
ff = lambda v, lo, hi, dd=1: f"{v:.{dd}f} ({lo:.{dd}f} a {hi:.{dd}f})"
for d in DES:
    r = dict(
        desenlace=d,
        RRR_sin_control_offset_NV=ff(I22.RRR[d], I22.RRR_ic_inf[d], I22.RRR_ic_sup[d]),
        RRR_L_sin_offset=ff(L.RRR_vs_observado[d], L.RRR_vs_observado_ic_inf[d], L.RRR_vs_observado_ic_sup[d]),
    )
    for k in KS:
        x = IXK.loc[(k, d, "a")]
        r[f"RRR_{k}_vs_observado"] = ff(x.RRR_vs_observado, x.RRR_vs_observado_ic_inf, x.RRR_vs_observado_ic_sup)
        r[f"RRR_{k}_modelado"] = ff(x.RRR_modelado, x.RRR_modelado_ic_inf, x.RRR_modelado_ic_sup)
        r[f"p_conjunta_{k}"] = WA.set_index(["modelo", "desenlace"]).p_chi2[(k, d)]
    for nom, et in [("2026/2025", "2026_2025"), ("2026/2023-2025 (frente al promedio anual)", "2026_2023_2025")]:
        x = C31.loc[(d, nom)]
        r[f"razon_de_razones_cruda_{et}_2a4a"] = ff(x.razon_de_razones, x.rr_ic_inf, x.rr_ic_sup, 2)
        for g, etg in [("C1", "1a"), ("C14", "1a4a")]:
            x = C32.loc[(g, d, nom)]
            r[f"razon_de_razones_cruda_{et}_{etg}"] = ff(x.razon_de_razones, x.rr_ic_inf, x.rr_ic_sup, 2)
    cmp.append(r)
CM = pd.DataFrame(cmp)
CM.to_csv(AQUI / "comparacion_controlada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
