"""Dispersion of the main model (P): overdispersion, four values of alpha, and results under each of them.

What it does
    For three weekly outcomes in infants under 1 year: (1) overdispersion with respect to a Poisson model (Pearson
    chi-square over degrees of freedom and the auxiliary-regression test); (2) the negative binomial dispersion
    parameter alpha by four routes: (a) mean of ((y - mu)^2 - y) / mu, (b) moment estimator
    sum((y - mu)^2 - y) / sum(mu^2), (c) maximum likelihood, (d) the value that makes the Pearson chi-square over
    degrees of freedom equal to 1; (3) coefficients of the intervention terms and cumulative relative reduction
    with each alpha and with a Poisson model with Newey-West covariance; (4) empirical variance by deciles of the
    fitted mean against the quadratic and the linear variance functions; (5) a formatted table.

Method and parameters
    Auxiliary regression through the origin of ((y - mu)^2 - y) / mu on mu (ordinary and HC1 standard errors).
    Maximum likelihood: bounded minimisation of the profile negative log-likelihood over log(alpha) in
    [log(1e-5), log(5)]; 95% interval by likelihood ratio (root finding with brentq).
    Covariance: Newey-West (HAC), NLAGS = 5 lags; 95% intervals with 1.96. Counterfactual: the four intervention
    terms set to zero; period from the first intervention to the end of the series.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws of the coefficients;
    a new generator with seed SEED = 20260604 for each method, used in the order hospitalization, intensive care,
    outpatient.

Columns of the analysis table that are used
    log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    Only the analysis table (the formatted table re-reads two files written by this script).

Files written (in <out>/3_diagnostics_sensitivity/02_dispersion/)
    sobredispersion_y_alpha.csv, coeficientes_y_RRR_por_alpha.csv, varianza_por_deciles.csv,
    forma_varianza_resumen.csv, dispersion_formateada.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy import stats
from scipy.optimize import minimize_scalar, brentq

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Dispersion of the main model: overdispersion, four values of alpha and results under each."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
BLOCK = Path(ARGS.out) / "3_diagnostics_sensitivity"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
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
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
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
X = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
Xc = X.copy()
for z in ZERO:
    Xc[:, names.index(z)] = 0
off = T.log_nv.to_numpy(float)
post = (T.pre_post_RSVpreF == 1).to_numpy()
q = lambda v: np.quantile(v, [0.025, 0.975])
Y = {d: T[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES}
# ---------- 1 and 2: overdispersion and alpha by four routes
nb = lambda y, a_: sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=a_), offset=off).fit()
ALPHA = {}
sob = []
for d in DES:
    y = Y[d]
    mp = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
    mu = mp.mu
    disp = float(mp.pearson_chi2 / mp.df_resid)
    z = ((y - mu) ** 2 - y) / mu
    ols = sm.OLS(z, mu).fit()
    a_ct = float(ols.params[0])
    se_ct = float(ols.bse[0])
    t_ct = float(ols.tvalues[0])
    p2 = float(ols.pvalues[0])
    p1 = float(stats.t.sf(t_ct, ols.df_resid))
    assert np.isclose(
        a_ct, np.sum((y - mu) ** 2 - y) / np.sum(mu**2), rtol=1e-12
    ), "the auxiliary regression does not reproduce the closed-form moment estimator"
    olsr = sm.OLS(z, mu).fit(cov_type="HC1")
    a_env = float(np.mean(z))
    nll = lambda la: -nb(y, float(np.exp(la))).llf
    o = minimize_scalar(nll, bounds=(np.log(1e-5), np.log(5.0)), method="bounded", options={"xatol": 1e-9})
    a_ml = float(np.exp(o.x))
    ll_max = -o.fun
    g = lambda la: 2 * (ll_max + nll(la)) - stats.chi2.ppf(0.95, 1)
    ml_lo = float(np.exp(brentq(g, np.log(1e-5), o.x)))
    ml_hi = float(np.exp(brentq(g, o.x, np.log(5.0))))
    h = lambda la: nb(y, float(np.exp(la))).pearson_chi2 / (n - len(names)) - 1
    a_p1 = float(np.exp(brentq(h, np.log(1e-5), np.log(5.0))))
    ALPHA[d] = {"a": a_env, "b": a_ct, "c": a_ml, "d": a_p1}
    sob.append(
        dict(
            desenlace=d,
            pearson_chi2_gl_Poisson=disp,
            pearson_chi2_Poisson=float(mp.pearson_chi2),
            gl=int(mp.df_resid),
            CT_estadistico_t=t_ct,
            CT_p_unilateral=p1,
            CT_p_bilateral=p2,
            CT_t_robusto_HC1=float(olsr.tvalues[0]),
            CT_p_robusto_bilateral=float(olsr.pvalues[0]),
            alpha_a_media_de_razones=a_env,
            alpha_b_Cameron_Trivedi=a_ct,
            alpha_b_ee=se_ct,
            alpha_b_ic_inf=a_ct - 1.96 * se_ct,
            alpha_b_ic_sup=a_ct + 1.96 * se_ct,
            alpha_c_maxima_verosimilitud=a_ml,
            alpha_c_ic_inf=ml_lo,
            alpha_c_ic_sup=ml_hi,
            alpha_d_pearson_igual_1=a_p1,
            loglik_NB_en_alpha_MV=ll_max,
            loglik_Poisson=float(mp.llf),
            LR_Poisson_vs_NB=float(2 * (ll_max - mp.llf)),
        )
    )
S = pd.DataFrame(sob)
# ---------- 3: coefficients and relative reduction with each alpha and with quasi-Poisson
MET = [
    ("a", "a) media de ((y-mu)^2 - y)/mu"),
    ("b", "b) Cameron-Trivedi"),
    ("c", "c) máxima verosimilitud"),
    ("d", "d) Pearson/gl = 1"),
    ("qp", "cuasi-Poisson (Poisson con Newey-West)"),
]
F = []
for cod, nom in MET:
    rng = np.random.default_rng(SEED)
    for d in DES:
        y = Y[d]
        if cod == "qp":
            m = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
            al = np.nan
        else:
            al = ALPHA[d][cod]
            m = nb(y, al)
        vc = np.asarray(cov_hac(m, nlags=NLAGS))
        beta = np.asarray(m.params)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        cf = np.exp(Xc @ beta + off)[post]
        cb = np.exp(Xc @ bb.T + off[:, None]).T[:, post]
        O = y[post].sum()
        rr = 100 * (cb.sum(axis=1) - O) / cb.sum(axis=1)
        ev = cb.sum(axis=1) - O
        r = dict(
            metodo=nom,
            cod=cod,
            desenlace=d,
            alpha=al,
            pearson_chi2_gl=float(m.pearson_chi2 / m.df_resid),
            desviacion_gl=float(m.deviance / m.df_resid),
            loglik=float(m.llf),
            observado=float(O),
            contrafactual=float(cf.sum()),
            evitados=float(cf.sum() - O),
            evitados_ic_inf=q(ev)[0],
            evitados_ic_sup=q(ev)[1],
            RRR=float(100 * (cf.sum() - O) / cf.sum()),
            RRR_ic_inf=q(rr)[0],
            RRR_ic_sup=q(rr)[1],
        )
        for k in ZERO:
            i = names.index(k)
            b, e = float(beta[i]), float(se[i])
            r[f"pct|{k}"] = 100 * (np.exp(b) - 1)
            r[f"lo|{k}"] = 100 * (np.exp(b - 1.96 * e) - 1)
            r[f"hi|{k}"] = 100 * (np.exp(b + 1.96 * e) - 1)
            r[f"p|{k}"] = float(2 * stats.norm.sf(abs(b / e)))
            r[f"ee|{k}"] = e
        F.append(r)
F = pd.DataFrame(F)
B = F[F.cod == "b"].set_index("desenlace")
F["dif_RRR_vs_P_pp"] = F.RRR - F.desenlace.map(B.RRR)
F["ancho_IC_RRR"] = F.RRR_ic_sup - F.RRR_ic_inf
F["razon_ancho_IC_vs_P"] = F.ancho_IC_RRR / F.desenlace.map(B.RRR_ic_sup - B.RRR_ic_inf)
for k in ZERO:
    F[f"dif_pct_vs_P|{k}"] = F[f"pct|{k}"] - F.desenlace.map(B[f"pct|{k}"])
    F[f"razon_ee_vs_P|{k}"] = F[f"ee|{k}"] / F.desenlace.map(B[f"ee|{k}"])
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
S.to_csv(AQUI / "sobredispersion_y_alpha.csv", **Wk)
F.drop(columns=["cod"]).to_csv(AQUI / "coeficientes_y_RRR_por_alpha.csv", **Wk)
# ---------- 4: shape of the variance by deciles of the fitted mean
V = []
aj = []
for d in DES:
    y = Y[d]
    a_ = ALPHA[d]["b"]
    m = nb(y, a_)
    mu = np.asarray(m.fittedvalues)
    mp = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
    phi = float(mp.pearson_chi2 / mp.df_resid)
    dec = pd.qcut(mu, 10, labels=False)
    for j in range(10):
        mk = dec == j
        V.append(
            dict(
                desenlace=d,
                decil=j + 1,
                n_semanas=int(mk.sum()),
                media_ajustada=float(mu[mk].mean()),
                varianza_empirica=float(np.mean((y[mk] - mu[mk]) ** 2)),
                varianza_NB2=float(np.mean(mu[mk] + a_ * mu[mk] ** 2)),
                varianza_lineal=float(np.mean(phi * mu[mk])),
                varianza_Poisson=float(mu[mk].mean()),
            )
        )
    v = pd.DataFrame([x for x in V if x["desenlace"] == d])
    e2 = np.sqrt(np.mean(np.log(v.varianza_empirica / v.varianza_NB2) ** 2))
    e1 = np.sqrt(np.mean(np.log(v.varianza_empirica / v.varianza_lineal) ** 2))
    pend = sm.OLS(np.log(v.varianza_empirica), sm.add_constant(np.log(v.media_ajustada))).fit()
    aj.append(
        dict(
            desenlace=d,
            alpha_b=a_,
            phi_cuasi_Poisson=phi,
            error_log_NB2=float(e2),
            error_log_lineal=float(e1),
            mejor="NB2 (mu + alpha·mu²)" if e2 < e1 else "lineal (phi·mu)",
            pendiente_log_varianza_sobre_log_media=float(pend.params.iloc[1]),
            pendiente_ic_inf=float(pend.conf_int().iloc[1, 0]),
            pendiente_ic_sup=float(pend.conf_int().iloc[1, 1]),
            razon_var_emp_NB2_decil_1=float(v.varianza_empirica[0] / v.varianza_NB2[0]),
            razon_var_emp_NB2_decil_10=float(v.varianza_empirica[9] / v.varianza_NB2[9]),
            razon_var_emp_lineal_decil_1=float(v.varianza_empirica[0] / v.varianza_lineal[0]),
            razon_var_emp_lineal_decil_10=float(v.varianza_empirica[9] / v.varianza_lineal[9]),
        )
    )
V = pd.DataFrame(V)
AJ = pd.DataFrame(aj)
V.to_csv(AQUI / "varianza_por_deciles.csv", **Wk)
AJ.to_csv(AQUI / "forma_varianza_resumen.csv", **Wk)
# ---------- 5: formatted table (all the figures come from the CSV files written above)
S2 = pd.read_csv(AQUI / "sobredispersion_y_alpha.csv", **RT).set_index("desenlace")
F2 = pd.read_csv(AQUI / "coeficientes_y_RRR_por_alpha.csv", **RT)
f3 = lambda v: f"{v:.3f}"
pf = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
rr_ = lambda d, met: F2[(F2.desenlace == d) & F2.metodo.str.startswith(met)].iloc[0]
fr = lambda r: f"{r.RRR:.1f} ({r.RRR_ic_inf:.1f} to {r.RRR_ic_sup:.1f})"
TS = pd.DataFrame(
    [
        {
            "Outcome": EN[d],
            "Poisson model: Pearson χ²/df": f"{S2.pearson_chi2_gl_Poisson[d]:.1f}",
            "Cameron–Trivedi test: t (one-sided p)": f"{S2.CT_estadistico_t[d]:.2f} ({pf(S2.CT_p_unilateral[d])})",
            "α, Cameron–Trivedi (95% CI) [Model P]": f"{f3(S2.alpha_b_Cameron_Trivedi[d])} ({f3(S2.alpha_b_ic_inf[d])} to {f3(S2.alpha_b_ic_sup[d])})",
            "α, maximum likelihood (95% CI)": f"{f3(S2.alpha_c_maxima_verosimilitud[d])} ({f3(S2.alpha_c_ic_inf[d])} to {f3(S2.alpha_c_ic_sup[d])})",
            "α giving Pearson χ²/df = 1": f3(S2.alpha_d_pearson_igual_1[d]),
            "NB2 model (Model P): Pearson χ²/df": f"{rr_(d, 'b)').pearson_chi2_gl:.2f}",
            "RRR, % (95% CI): Cameron–Trivedi α [Model P]": fr(rr_(d, "b)")),
            "RRR: maximum-likelihood α": fr(rr_(d, "c)")),
            "RRR: α giving Pearson χ²/df = 1": fr(rr_(d, "d)")),
            "RRR: quasi-Poisson": fr(rr_(d, "cuasi")),
        }
        for d in DES
    ]
)
TS.to_csv(AQUI / "dispersion_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
