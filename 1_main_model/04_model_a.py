"""Model A (Model P without the two nirsevimab terms), next to Model P.

What it does
    Fits Model A for the three weekly outcomes in infants under 1 year: negative binomial regression with a log
    offset of weekly live births, linear pre-intervention trend, level and trend terms for maternal RSVpreF
    vaccination and Fourier terms of 52 and 26 weeks. It saves coefficients, covariance matrices, net trends, fit
    statistics of both models, the impact in three periods with two contrasts (counterfactual versus observed and
    counterfactual versus fitted), the weekly ratio of fitted to counterfactual, and a comparison with Model P.
    The values of Model P are read from the outputs of scripts 01 to 03. Only the deviance and the AIC of Model P are
    obtained by refitting it with its saved dispersion; the refit is required to return the saved coefficients.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit, sum((y - mu)^2 - y) / sum(mu^2), re-estimated for Model A.
    Covariance: Newey-West (HAC) with NLAGS = 5 lags. Wald z tests and 95% intervals with 1.96.
    Counterfactual: the two RSVpreF terms set to zero. Intervals of totals: percentiles 2.5 and 97.5 of
    N_BOOT = 1000 draws of the coefficient vector (multivariate normal), one generator with seed SEED = 20260604,
    order hospitalization, intensive care, outpatient. The draws are saved.
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, log_nv, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26.

Files read from <out>/1_main_model/
    01_model_p_coefficients/coeficientes_modeloP.csv, 01_model_p_coefficients/tendencias_netas.csv,
    02_cumulative_impact/impacto_acumulado.csv, 03_fitted_vs_counterfactual/contraste_modelado.csv,
    03_fitted_vs_counterfactual/razon_modelada_semanal.csv.

Files written (in <out>/1_main_model/04_model_a/)
    extracciones_modeloA_{hospitalizacion,uci,consulta}.csv, covarianza_modeloA_{hospitalizacion,uci,consulta}.csv,
    coeficientes_modeloA.csv, ajuste_modelos_A_P.csv, tendencias_netas_modeloA.csv, impacto_modeloA.csv,
    razon_modelada_semanal_A.csv, comparacion_P_A.csv, modelos_P_A_formateada.csv (formatted table).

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
    ap = argparse.ArgumentParser(description="Model A (Model P without the nirsevimab terms), next to Model P.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
SEED = 20260604
N_BOOT = 1000
NLAGS = 5
f = Path(ARGS.data)
T = pd.read_csv(f)
print("table:", f.name, "| rows", len(T))
OUTCOMES = ["hosp_general_lt1a", "uci_lt1a", "consulta_ext_lt1a"]
NOM = {"hosp_general_lt1a": "hospitalizacion", "uci_lt1a": "uci", "consulta_ext_lt1a": "consulta"}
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
nA = ["Intercept"] + COLS_A
nP = ["Intercept"] + COLS_P
ZERO_A = ["pre_post_RSVpreF", "t_postRSVpreF"]
DESC = {
    "Intercept": "beta0 constante",
    "tiempo_centrado": "beta1 tendencia previa (por semana)",
    "pre_post_RSVpreF": "beta2 RSVpreF nivel",
    "t_postRSVpreF": "beta3 RSVpreF tendencia (por semana)",
    "sin_52": "Fourier sin 52",
    "cos_52": "Fourier cos 52",
    "sin_26": "Fourier sin 26",
    "cos_26": "Fourier cos 26",
}
XA = np.column_stack([np.ones(len(T)), T[COLS_A].to_numpy(float)])
XP = np.column_stack([np.ones(len(T)), T[COLS_P].to_numpy(float)])
off = T.log_nv.to_numpy(float)
XAc = XA.copy()
for z in ZERO_A:
    XAc[:, nA.index(z)] = 0
a, s = T.anio.to_numpy(), T.semana.to_numpy()
VENT = [
    ("a", "SE 47/2025 a SE 45/2026 (principal)", ((a == 2025) & (s >= 47)) | (a == 2026)),
    ("b", "SE 1 a SE 45 de 2026", a == 2026),
    ("c", "SE 47/2025 a SE 31/2026", ((a == 2025) & (s >= 47)) | ((a == 2026) & (s <= 31))),
]
q = lambda v: np.quantile(v, [0.025, 0.975])
RT = dict(float_precision="round_trip")
# ---------- Model P: values read from the outputs of the previous scripts
CP = pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
TNP = pd.read_csv(MAIN / "01_model_p_coefficients/tendencias_netas.csv", **RT)
IP = pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT)
KP = pd.read_csv(MAIN / "03_fitted_vs_counterfactual/contraste_modelado.csv", **RT)
SP = pd.read_csv(MAIN / "03_fitted_vs_counterfactual/razon_modelada_semanal.csv", **RT)
# ---------- Model A
rng = np.random.default_rng(SEED)
co = []
tn = []
imp = []
sem = []
aj = []
for oc in OUTCOMES:
    dn = NOM[oc]
    y = T[oc].to_numpy(float)
    mu = sm.GLM(y, XA, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0
    m = sm.GLM(y, XA, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
    vc = np.asarray(cov_hac(m, nlags=NLAGS))
    beta = np.asarray(m.params)
    se = np.sqrt(np.diag(vc))
    bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
    pd.DataFrame(bb, columns=nA).rename_axis("extraccion").to_csv(
        AQUI / f"extracciones_modeloA_{dn}.csv", float_format="%.17g", encoding="utf-8-sig"
    )
    pd.DataFrame(vc, index=nA, columns=nA).to_csv(
        AQUI / f"covarianza_modeloA_{dn}.csv", float_format="%.17g", encoding="utf-8-sig"
    )
    # Model P refitted ONLY for deviance and AIC; the refit must return the saved coefficients
    cp = CP[CP.desenlace == dn].set_index("parametro").loc[nP]
    aP = float(cp.alpha.iloc[0])
    mP = sm.GLM(y, XP, family=sm.families.NegativeBinomial(alpha=aP), offset=off).fit()
    assert np.allclose(
        mP.params, cp.beta.to_numpy(float), rtol=1e-9, atol=1e-12
    ), "the refit of Model P does not return the saved coefficients"
    mA_aP = sm.GLM(y, XA, family=sm.families.NegativeBinomial(alpha=aP), offset=off).fit()
    aj.append(
        dict(
            desenlace=dn,
            n=len(T),
            rezagos_NW=NLAGS,
            alpha_A=alpha,
            alpha_P=aP,
            parametros_A=len(nA),
            parametros_P=len(nP),
            desviacion_A=m.deviance,
            desviacion_P=mP.deviance,
            AIC_A=m.aic,
            AIC_P=mP.aic,
            AIC_A_menos_P=m.aic - mP.aic,
            loglik_A=m.llf,
            loglik_P=mP.llf,
            AIC_A_con_alpha_de_P=mA_aP.aic,
            AIC_A_menos_P_mismo_alpha=mA_aP.aic - mP.aic,
            pearson_chi2_gl_A=m.pearson_chi2 / m.df_resid,
            pearson_chi2_gl_P=mP.pearson_chi2 / mP.df_resid,
        )
    )
    for i, nm in enumerate(nA):
        b, e = float(beta[i]), float(se[i])
        z = b / e
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        lo, hi = b - 1.96 * e, b + 1.96 * e
        co.append(
            dict(
                desenlace=dn,
                parametro=nm,
                descripcion=DESC[nm],
                beta=b,
                se_NW=e,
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
                desviacion=m.deviance,
                AIC=m.aic,
            )
        )
    for tramo, comb in [
        ("antes de SE 47/2025: beta1", ["tiempo_centrado"]),
        ("desde SE 47/2025: beta1 + beta3", ["tiempo_centrado", "t_postRSVpreF"]),
    ]:
        c = np.array([1.0 if n in comb else 0.0 for n in nA])
        e_ = float(c @ beta)
        s_ = float(np.sqrt(c @ vc @ c))
        p = 2 * (1 - stats.norm.cdf(abs(e_ / s_)))
        lo, hi = e_ - 1.96 * s_, e_ + 1.96 * s_
        tn.append(
            dict(
                desenlace=dn,
                tramo=tramo,
                combinacion=" + ".join(comb),
                estimado_log=e_,
                se_NW=s_,
                pct_por_semana=100 * (np.exp(e_) - 1),
                pct_ic95_inf=100 * (np.exp(lo) - 1),
                pct_ic95_sup=100 * (np.exp(hi) - 1),
                z=e_ / s_,
                p=p,
                n=len(T),
            )
        )
    fit = np.exp(XA @ beta + off)
    cf = np.exp(XAc @ beta + off)
    fb = np.exp(XA @ bb.T + off[:, None]).T
    cb = np.exp(XAc @ bb.T + off[:, None]).T
    for cod, vn, mk in VENT:
        O, A_, C = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
        Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
        e1, r1 = C - O, 100 * (C - O) / C
        e1b, r1b = Cb - O, 100 * (Cb - O) / Cb
        e2, r2 = C - A_, 100 * (1 - A_ / C)
        e2b, r2b = Cb - Ab, 100 * (1 - Ab / Cb)
        r = dict(
            desenlace=dn,
            ventana=cod,
            ventana_desc=vn,
            n_semanas=int(mk.sum()),
            observado=O,
            ajustado=A_,
            ajustado_ic_inf=q(Ab)[0],
            ajustado_ic_sup=q(Ab)[1],
            contrafactual=C,
            contrafactual_ic_inf=q(Cb)[0],
            contrafactual_ic_sup=q(Cb)[1],
            evitados_vs_observado=e1,
            evitados_vs_observado_ic_inf=q(e1b)[0],
            evitados_vs_observado_ic_sup=q(e1b)[1],
            RRR_vs_observado=r1,
            RRR_vs_observado_ic_inf=q(r1b)[0],
            RRR_vs_observado_ic_sup=q(r1b)[1],
            evitados_modelado=e2,
            evitados_modelado_ic_inf=q(e2b)[0],
            evitados_modelado_ic_sup=q(e2b)[1],
            RRR_modelado=r2,
            RRR_modelado_ic_inf=q(r2b)[0],
            RRR_modelado_ic_sup=q(r2b)[1],
            suma_residuos_obs_menos_ajustado=O - A_,
            alpha=alpha,
        )
        imp.append(r)
    mk = VENT[0][2]
    rz = fit[mk] / cf[mk]
    lo, hi = np.quantile(fb[:, mk] / cb[:, mk], [0.025, 0.975], axis=0)
    for i, t in enumerate(np.where(mk)[0]):
        sem.append(
            dict(
                desenlace=dn,
                anio=int(a[t]),
                semana=int(s[t]),
                fec_inicio_SE=T.fec_inicio_SE[t],
                tiempo_centrado=int(T.tiempo_centrado[t]),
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
W = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
CA = pd.DataFrame(co)
CA.to_csv(AQUI / "coeficientes_modeloA.csv", **W)
AJ = pd.DataFrame(aj)
AJ.to_csv(AQUI / "ajuste_modelos_A_P.csv", **W)
TNA = pd.DataFrame(tn)
TNA.to_csv(AQUI / "tendencias_netas_modeloA.csv", **W)
IA = pd.DataFrame(imp)
IA.to_csv(AQUI / "impacto_modeloA.csv", **W)
SA = pd.DataFrame(sem)
SA.to_csv(AQUI / "razon_modelada_semanal_A.csv", **W)
# ---------- comparison of Model P and Model A (period a)
f3 = lambda v, lo, hi, p=None: f"{v:.2f} ({lo:.2f} a {hi:.2f})" + (f"; p={p:.4f}" if p is not None else "")
f0 = lambda v, lo, hi: f"{v:,.0f} ({lo:,.0f} a {hi:,.0f})"
cmp = []
for oc in OUTCOMES:
    dn = NOM[oc]
    cp = CP[CP.desenlace == dn].set_index("parametro")
    ca = CA[CA.desenlace == dn].set_index("parametro")
    tp = TNP[TNP.desenlace == dn].set_index("tramo")
    ta = TNA[TNA.desenlace == dn].set_index("tramo")
    ip = IP[(IP.desenlace == dn) & (IP.ventana == "a")].iloc[0]
    kp = KP[(KP.desenlace == dn) & (KP.ventana == "a")].iloc[0]
    ia = IA[(IA.desenlace == dn) & (IA.ventana == "a")].iloc[0]
    aa = AJ[AJ.desenlace == dn].iloc[0]

    def fila(est, P, A, dif=""):
        cmp.append(dict(desenlace=dn, estimando=est, modelo_P=P, modelo_A=A, diferencia_A_menos_P=dif))

    for k, lab in [("pre_post_RSVpreF", "RSVpreF nivel (%)"), ("t_postRSVpreF", "RSVpreF tendencia (% por semana)")]:
        fila(
            lab,
            f3(cp.pct_cambio[k], cp.pct_ic95_inf[k], cp.pct_ic95_sup[k], cp.p[k]),
            f3(ca.pct_cambio[k], ca.pct_ic95_inf[k], ca.pct_ic95_sup[k], ca.p[k]),
            round(ca.pct_cambio[k] - cp.pct_cambio[k], 2),
        )
    for k, lab in [
        ("pre_post_Nirsevimab", "nirsevimab nivel (%)"),
        ("t_postNirsevimab", "nirsevimab tendencia (% por semana)"),
    ]:
        fila(lab, f3(cp.pct_cambio[k], cp.pct_ic95_inf[k], cp.pct_ic95_sup[k], cp.p[k]), "no está en el modelo")
    t1 = "antes de SE 47/2025: beta1"
    x, w = tp.loc[t1], ta.loc[t1]
    fila(
        "tendencia neta antes de SE 47/2025 (% por semana)",
        f3(x.pct_por_semana, x.pct_ic95_inf, x.pct_ic95_sup, x.p),
        f3(w.pct_por_semana, w.pct_ic95_inf, w.pct_ic95_sup, w.p),
        dif=round(w.pct_por_semana - x.pct_por_semana, 3),
    )
    x1, x2, w = (
        tp.loc["SE 47/2025 a SE 8/2026: beta1 + beta3"],
        tp.loc["desde SE 9/2026: beta1 + beta3 + beta5"],
        ta.loc["desde SE 47/2025: beta1 + beta3"],
    )
    fila(
        "tendencia neta SE 47/2025 a SE 8/2026 (% por semana)",
        f3(x1.pct_por_semana, x1.pct_ic95_inf, x1.pct_ic95_sup, x1.p),
        f3(w.pct_por_semana, w.pct_ic95_inf, w.pct_ic95_sup, w.p) + " [un solo tramo desde SE 47/2025]",
        dif=round(w.pct_por_semana - x1.pct_por_semana, 2),
    )
    fila(
        "tendencia neta desde SE 9/2026 (% por semana)",
        f3(x2.pct_por_semana, x2.pct_ic95_inf, x2.pct_ic95_sup, x2.p),
        f3(w.pct_por_semana, w.pct_ic95_inf, w.pct_ic95_sup, w.p) + " [un solo tramo desde SE 47/2025]",
        dif=round(w.pct_por_semana - x2.pct_por_semana, 2),
    )
    fila(
        "total contrafactual, ventana principal",
        f0(ip.contrafactual, ip.contrafactual_ic_inf, ip.contrafactual_ic_sup),
        f0(ia.contrafactual, ia.contrafactual_ic_inf, ia.contrafactual_ic_sup),
        dif=round(ia.contrafactual - ip.contrafactual),
    )
    fila(
        "RRR (%), contrafactual frente a observado, ventana principal",
        f3(ip.RRR, ip.RRR_ic_inf, ip.RRR_ic_sup),
        f3(ia.RRR_vs_observado, ia.RRR_vs_observado_ic_inf, ia.RRR_vs_observado_ic_sup),
        round(ia.RRR_vs_observado - ip.RRR, 2),
    )
    fila(
        "eventos evitados, contrafactual frente a observado, ventana principal",
        f0(ip.evitados, ip.evitados_ic_inf, ip.evitados_ic_sup),
        f0(ia.evitados_vs_observado, ia.evitados_vs_observado_ic_inf, ia.evitados_vs_observado_ic_sup),
        round(ia.evitados_vs_observado - ip.evitados),
    )
    fila(
        "RRR (%), modelado contra modelado, ventana principal",
        f3(kp.RRR_modelado, kp.RRR_modelado_ic_inf, kp.RRR_modelado_ic_sup),
        f3(ia.RRR_modelado, ia.RRR_modelado_ic_inf, ia.RRR_modelado_ic_sup),
        dif=round(ia.RRR_modelado - kp.RRR_modelado, 2),
    )
    fila(
        "eventos evitados, modelado contra modelado, ventana principal",
        f0(kp.evitados_modelado, kp.evitados_modelado_ic_inf, kp.evitados_modelado_ic_sup),
        f0(ia.evitados_modelado, ia.evitados_modelado_ic_inf, ia.evitados_modelado_ic_sup),
        dif=round(ia.evitados_modelado - kp.evitados_modelado),
    )
    for sw in (8, 22, 45):
        x = SP[(SP.desenlace == dn) & (SP.anio == 2026) & (SP.semana == sw)].iloc[0]
        w = SA[(SA.desenlace == dn) & (SA.anio == 2026) & (SA.semana == sw)].iloc[0]
        fila(
            f"brecha modelada en SE {sw}/2026 (%)",
            f3(x.brecha_pct, x.brecha_pct_ic_inf, x.brecha_pct_ic_sup),
            f3(w.brecha_pct, w.brecha_pct_ic_inf, w.brecha_pct_ic_sup),
            dif=round(w.brecha_pct - x.brecha_pct, 1),
        )
    fila("alpha", f"{aa.alpha_P:.5f}", f"{aa.alpha_A:.5f}", round(aa.alpha_A - aa.alpha_P, 5))
    fila(
        "desviación",
        f"{aa.desviacion_P:.2f}",
        f"{aa.desviacion_A:.2f}",
        dif=round(aa.desviacion_A - aa.desviacion_P, 2),
    )
    fila("AIC (cada modelo con su alpha)", f"{aa.AIC_P:.2f}", f"{aa.AIC_A:.2f}", dif=round(aa.AIC_A_menos_P, 2))
    fila(
        "AIC (los dos con el alpha de P)",
        f"{aa.AIC_P:.2f}",
        f"{aa.AIC_A_con_alpha_de_P:.2f}",
        dif=round(aa.AIC_A_menos_P_mismo_alpha, 2),
    )
CMP = pd.DataFrame(cmp)
CMP.to_csv(AQUI / "comparacion_P_A.csv", index=False, encoding="utf-8-sig")
# ---------- formatted table of the intervention coefficients of both models; everything comes from the coefficient files
MN = "−"
fpct = lambda v, lo, hi: (("+" if v >= 0 else MN) + f"{abs(v):.1f} ({lo:.1f} to {hi:.1f})").replace("-", MN)
fp = lambda p: "<0.001" if p < 0.001 else (">0.99" if p > 0.99 else f"{p:.3f}")
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
LB = {
    "pre_post_RSVpreF": "RSVpreF — level change",
    "t_postRSVpreF": "RSVpreF — trend change (per week)",
    "pre_post_Nirsevimab": "Nirsevimab — level change",
    "t_postNirsevimab": "Nirsevimab — trend change (per week)",
}
C1 = pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
C2 = pd.read_csv(AQUI / "coeficientes_modeloA.csv", **RT)
filas = []
for dn, en in EN.items():
    filas.append([en, "", "", "", ""])
    for k, lb in LB.items():
        r = C1[(C1.desenlace == dn) & (C1.parametro == k)].iloc[0]
        x = C2[(C2.desenlace == dn) & (C2.parametro == k)]
        filas.append(
            [lb, fpct(r.pct_cambio, r.pct_ic95_inf, r.pct_ic95_sup), fp(r.p)]
            + (
                [fpct(x.pct_cambio.iloc[0], x.pct_ic95_inf.iloc[0], x.pct_ic95_sup.iloc[0]), fp(x.p.iloc[0])]
                if len(x)
                else ["—", "—"]
            )
        )
TM = pd.DataFrame(
    filas,
    columns=[
        "Outcome and parameter",
        "Model P: percentage change (95% CI)",
        "Model P: p-value",
        "Model A: percentage change (95% CI)",
        "Model A: p-value",
    ],
)
TM.to_csv(AQUI / "modelos_P_A_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
