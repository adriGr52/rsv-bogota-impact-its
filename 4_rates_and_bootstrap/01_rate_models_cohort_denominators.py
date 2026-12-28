"""Rate models with rolling birth-cohort denominators for the age groups not eligible for the interventions and for
infants under 1 year, crude rates and rate ratios, and gap between observed and counterfactual by month.

What it does
    For three weekly outcomes (general hospitalization, intensive care admission, outpatient visit) it fits the same
    interrupted time series model in four series whose only difference is the denominator used as offset: children
    aged 12 to 23 months (C1), 2 to 4 years (C), 1 to 4 years (C14) and infants under 1 year with the cohort born in
    the previous 52 weeks (L52). It also refits, as references, the count model of infants under 1 year without offset (L) and the
    main model of infants under 1 year with the live births of the week as offset (P), complete and without the
    pre-intervention trend. It then writes: coefficients, net trends, joint Wald test, cumulative impact in three
    windows, residual diagnostics, the sensitivity without pre-intervention trend, crude rates per year (weeks 1 to
    45) with rate ratios and ratios of ratios, crude rates per calendar month, the gap by month and by stretch of each
    group with its own model, a side-by-side table of rates and counts, and the weekly series of rates.

Method and parameters
    Negative binomial GLM with log link; alpha is the moment estimate from a Poisson fit with the same offset.
    Design: intercept, linear pre-intervention trend, level and slope change at epidemiological week 47/2025 and at
    week 9/2026, two Fourier pairs (52 and 26 weeks). Covariance: Newey-West with 5 lags. Counterfactual: the four
    intervention terms set to zero. Intervals: 1,000 multivariate normal draws of the coefficients, seed 20260604,
    one generator per group (outcomes in the order hospitalization, intensive care, outpatient); delta method for the
    modelled ratio. Crude ratios: paired moving-block bootstrap over weeks 1 to 45 (blocks of 4 weeks, and of 8 as
    sensitivity), 2,000 replicates, same seed, the same blocks of weeks for every year, group and outcome. Each week
    is assigned to the calendar month of its Wednesday. Single process.

Columns used
    Analysis table: anio, semana, fec_inicio_SE, nv_semanales, log_nv, tiempo_centrado, pre_post_RSVpreF,
    t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, and the weekly counts
    hosp_general_*, uci_* and consulta_ext_* with suffixes lt1a, 1a and 2a4a.
    Cohort denominators: anio, semana, fec_inicio_SE, nv_semana, den_menores_1a, den_12a23m, den_2a4a, den_1a4a.

Reads
    --data          weekly analysis table (CSV)
    <out>/0_cohort_denominators/01_cohort_denominators/denominadores_cohorte_semanales.csv
    <out>/1_main_model/02_cumulative_impact/serie_semanal_obs_cf.csv
    <out>/2_controls_placebo_forecast/02_additional_control_groups/comparacion_controles.csv
    <out>/3_diagnostics_sensitivity/07_gap_by_period/brecha_por_periodo.csv

Writes, in <out>/4_rates_and_bootstrap/01_rate_models_cohort_denominators/
    coeficientes_tasas.csv, tendencias_netas_tasas.csv, prueba_conjunta_tasas.csv, impacto_tasas.csv,
    diagnostico_tasas.csv, sensibilidad_sin_tendencia.csv, tasas_crudas_y_razones.csv, tasas_crudas_por_mes.csv,
    brecha_por_mes_grupos.csv, comparacion_tasas_y_conteos.csv, series_semanales_tasas.csv, and, for each of the
    four rate models, complete and without pre-intervention trend, and each outcome, extracciones_<model>_<outcome>.csv
    (coefficient draws) and covarianza_<model>_<outcome>.csv (covariance matrix).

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
    ap = argparse.ArgumentParser(description="Rate models with cohort denominators, crude rates and gap by month.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
CTRL = Path(ARGS.out) / "2_controls_placebo_forecast"
DIAG = Path(ARGS.out) / "3_diagnostics_sensitivity"
BLOCK = Path(ARGS.out) / "4_rates_and_bootstrap"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
U8 = dict(encoding="utf-8-sig")
fT = Path(ARGS.data)
fD = Path(ARGS.out) / "0_cohort_denominators" / "01_cohort_denominators" / "denominadores_cohorte_semanales.csv"
fS22 = MAIN / "02_cumulative_impact" / "serie_semanal_obs_cf.csv"
fC32 = CTRL / "02_additional_control_groups" / "comparacion_controles.csv"
fB47 = DIAG / "07_gap_by_period" / "brecha_por_periodo.csv"
SEED = 20260604
N_BOOT = 1000
NLAGS = 5
NREP = 2000
SE_FIN = 45
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
q = lambda v: np.quantile(v, [0.025, 0.975])


def rd(p, **kw):
    return pd.read_csv(p, **{**RT, **U8, **kw})


T = rd(fT)
n = len(T)
T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
DEN = rd(fD)
okd = bool(
    (DEN.anio.to_numpy() == T.anio.to_numpy()).all()
    and (DEN.semana.to_numpy() == T.semana.to_numpy()).all()
    and (DEN.fec_inicio_SE.to_numpy() == T.fec_inicio_SE.to_numpy()).all()
    and (DEN.nv_semana.to_numpy() == T.nv_semanales.to_numpy()).all()
)
assert okd, "the cohort denominators are not aligned with the analysis table"
# model functions (design matrix, Newey-West covariance, negative binomial fit)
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


def ajustar(y, X, off):
    mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0, "non-positive moment estimate of alpha"
    return sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(), alpha


# indices of the moving-block bootstrap (one generator: blocks of 4 first, then blocks of 8)
rng = np.random.default_rng(SEED)


def indices(L):
    """Moving blocks: start weeks drawn with replacement, blocks of L consecutive weeks concatenated up to SE_FIN weeks."""
    nb = int(np.ceil(SE_FIN / L))
    ini = rng.integers(0, SE_FIN - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :SE_FIN]


IDX = {4: indices(4), 8: indices(8)}

# ---------- common data
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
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
X = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
Xd = diseno(T)[0]
assert (Xd == X).all(), "the design matrix built from the calendar differs from the columns of the analysis table"
Xs = np.delete(X, names.index("tiempo_centrado"), axis=1)
names_s = [k for k in names if k != "tiempo_centrado"]
Xds, nds = diseno(T, tend="ninguna")
assert (Xds == Xs).all() and len(nds) == len(names_s)
a, s = T.anio.to_numpy(), T.semana.to_numpy()
post = ((a == 2025) & (s >= 47)) | (a == 2026)
pre = ~post
assert (post == (T.pre_post_RSVpreF == 1).to_numpy()).all()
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
YS = {
    "L": {d: T[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES},
    "C1": {d: T[f"{PRE[d]}_1a"].to_numpy(float) for d in DES},
    "C": {d: T[f"{PRE[d]}_2a4a"].to_numpy(float) for d in DES},
}
YS["C14"] = {d: YS["C1"][d] + YS["C"][d] for d in DES}
NV = T.nv_semanales.to_numpy(float)
assert np.allclose(np.log(NV), T.log_nv.to_numpy(float), rtol=1e-14)
DV = {
    "L52": DEN.den_menores_1a.to_numpy(float),
    "C1": DEN.den_12a23m.to_numpy(float),
    "C": DEN.den_2a4a.to_numpy(float),
    "C14": DEN.den_1a4a.to_numpy(float),
    "LN": NV,
}
for k, v in DV.items():
    assert not np.isnan(v).any() and (v > 0).all(), f"denominator {k} has a zero or a missing value"
NOM = {
    "L52": "menores de 1 año",
    "LN": "menores de 1 año",
    "L": "menores de 1 año",
    "C1": "12 a 23 meses",
    "C": "2 a 4 años",
    "C14": "1 a 4 años",
}
DNOM = {
    "L52": "cohorte de 52 semanas (t-52 a t-1)",
    "LN": "NV de la semana",
    "C1": "cohorte de 12 a 23 meses (t-104 a t-53)",
    "C": "cohorte de 2 a 4 años (t-260 a t-105)",
    "C14": "cohorte de 1 a 4 años (t-260 a t-53)",
}
YG = {"L52": "L", "LN": "L", "C1": "C1", "C": "C", "C14": "C14"}
NUEVOS = ["C1", "C", "C14", "L52"]


def familia(ys, Xm, nm, off, guardar=None):
    """One generator per group; outcomes in the order hospitalization, intensive care, outpatient. off=None: no offset."""
    Xc = Xm.copy()
    for z in ZERO:
        Xc[:, nm.index(z)] = 0
    rng = np.random.default_rng(SEED)
    o = np.zeros(len(Xm)) if off is None else off
    out = {}
    for d in DES:
        y = ys[d]
        m, alpha = ajustar(y, Xm, off)
        vc = np.asarray(cov_hac(m, nlags=NLAGS))
        beta = np.asarray(m.params)
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        if guardar:
            pd.DataFrame(bb, columns=nm).rename_axis("extraccion").to_csv(
                AQUI / f"extracciones_{guardar}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
            )
            pd.DataFrame(vc, index=nm, columns=nm).to_csv(
                AQUI / f"covarianza_{guardar}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
            )
        fit = np.exp(Xm @ beta + o)
        cf = np.exp(Xc @ beta + o)
        fb = np.exp(Xm @ bb.T + o[:, None]).T
        cb = np.exp(Xc @ bb.T + o[:, None]).T
        rp = np.asarray(m.resid_pearson)
        out[d] = dict(
            y=y,
            m=m,
            alpha=float(alpha),
            beta=beta,
            vc=vc,
            se=np.sqrt(np.diag(vc)),
            bb=bb,
            fit=fit,
            cf=cf,
            fb=fb,
            cb=cb,
            X=Xm,
            Xc=Xc,
            names=nm,
            rp=rp,
            converge=bool(m.converged),
        )
    return out


def impacto(r, mk):
    """Cumulative impact over the weeks in mk: observed, fitted and counterfactual totals, percentile and delta-method intervals."""
    y, fit, cf, fb, cb, Xm, Xc, vc = r["y"], r["fit"], r["cf"], r["fb"], r["cb"], r["X"], r["Xc"], r["vc"]
    O, A_, C_ = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
    Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
    e1b, r1b, e2b, r2b = Cb - O, 100 * (Cb - O) / Cb, Cb - Ab, 100 * (1 - Ab / Cb)
    gdl = (fit[mk] @ Xm[mk]) / A_ - (cf[mk] @ Xc[mk]) / C_
    sd = float(np.sqrt(gdl @ vc @ gdl))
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
        alpha=r["alpha"],
    )


def wald(r):
    """Joint Wald test of the four intervention terms."""
    idx = [r["names"].index(z) for z in ZERO]
    b = r["beta"]
    W = float(b[idx] @ np.linalg.solve(r["vc"][np.ix_(idx, idx)], b[idx]))
    return W, float(stats.chi2.sf(W, 4)), W / 4, float(stats.f.sf(W / 4, 4, len(r["y"]) - len(r["names"])))


# periods: calendar months (week assigned to the month of its Wednesday) and stretches of the post-intervention period
mie = T.fecha + pd.Timedelta(days=3)
mes = mie.dt.month.to_numpy()
am = mie.dt.year.to_numpy()
MES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
MES_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
se_rango = lambda y, i, j: (a == y) & (s >= i) & (s <= j)
PER = []
for Y, M in [(2025, 11), (2025, 12)] + [(2026, m_) for m_ in range(1, 12)]:
    obj = post & (am == Y) & (mes == M)
    extra = (s >= 47) if (Y, M) == (2025, 11) else (s <= 45) if (Y, M) == (2026, 11) else np.ones(n, bool)
    parcial = (Y, M) in ((2025, 11), (2026, 11))
    refs = {str(y): pre & (am == y) & (mes == M) & extra for y in ((2023, 2024) if Y == 2025 else (2023, 2024, 2025))}
    pla = (am == Y - 1) & (mes == M) & extra
    PER.append(
        dict(
            clave=f"{Y}-{M:02d}",
            tipo="mes",
            es=f"{MES_ES[M - 1]}-{Y}" + (" (parcial)" if parcial else ""),
            en=f"{MES_EN[M - 1]} {Y}" + ("*" if parcial else ""),
            parcial=parcial,
            obj=obj,
            refs=refs,
            pla=pla,
        )
    )
t1 = lambda y: se_rango(y, 47, 53) | se_rango(y + 1, 1, 8)
PER.append(
    dict(
        clave="T1",
        tipo="tramo",
        es="SE 47/2025 a SE 8/2026",
        en="EW 47/2025–EW 8/2026",
        parcial=False,
        obj=t1(2025),
        refs={"2023-24": t1(2023), "2024-25": t1(2024)},
        pla=t1(2024),
    )
)
for k, (i, j) in zip(("T2", "T3", "T4"), ((9, 17), (18, 35), (36, 45))):
    PER.append(
        dict(
            clave=k,
            tipo="tramo",
            es=f"SE {i} a {j} de 2026",
            en=f"EW {i}–{j}/2026",
            parcial=False,
            obj=se_rango(2026, i, j),
            refs={str(y): se_rango(y, i, j) for y in (2023, 2024, 2025)},
            pla=se_rango(2025, i, j),
        )
    )
PMES = [p for p in PER if p["tipo"] == "mes"]


def brechas(y, fit, cf, cb=None):
    """Gap between observed and counterfactual in each period, with the observed/fitted ratio of the same weeks in earlier years."""
    out = []
    for p in PER:
        mk = p["obj"]
        O, C_ = y[mk].sum(), cf[mk].sum()
        ra = {k: float(y[m_].sum() / fit[m_].sum()) for k, m_ in p["refs"].items() if m_.sum()}
        rv = np.array(list(ra.values()))
        r26 = O / C_
        g1 = 100 * (1 - O / cb[:, mk].sum(axis=1)) if cb is not None else np.array([np.nan, np.nan])
        out.append(
            dict(
                periodo=p["clave"],
                tipo=p["tipo"],
                periodo_es=p["es"],
                parcial=p["parcial"],
                n_semanas=int(mk.sum()),
                observado=float(O),
                contrafactual=float(C_),
                brecha_pct=float(100 * (1 - r26)),
                brecha_ic_inf=(q(g1)[0] if cb is not None else np.nan),
                brecha_ic_sup=(q(g1)[1] if cb is not None else np.nan),
                brecha_ajustado_vs_cf_pct=float(100 * (1 - fit[mk].sum() / C_)),
                ref_razon_obs_ajustado_min=float(rv.min()),
                ref_razon_obs_ajustado_max=float(rv.max()),
                ref_razon_obs_ajustado_media=float(rv.mean()),
                ref_n_anios=len(rv),
                ref_detalle="; ".join(f"{k}: {v:.3f}" for k, v in ra.items()),
                brecha_calibrada_pct=float(100 * (1 - r26 / rv.mean())),
            )
        )
    return pd.DataFrame(out)


# paired block bootstrap: rate ratio of 2026 against the columns cols; P_ = denominator (ones: counts)
ANIOS = [2023, 2024, 2025, 2026]
m45 = s <= SE_FIN
assert all(((a == y_) & m45).sum() == SE_FIN for y_ in ANIOS)


def mat(v):
    return (
        pd.DataFrame({"semana": s[m45], "anio": a[m45], "v": np.asarray(v, float)[m45]})
        .pivot(index="semana", columns="anio", values="v")
        .loc[range(1, SE_FIN + 1), ANIOS]
        .to_numpy(float)
    )


def razon(Y_, P_, cols, ix=None):
    y1, n1, y0, n0 = Y_[:, 3], P_[:, 3], Y_[:, cols], P_[:, cols]
    if ix is None:
        return (y1.sum() / n1.sum()) / (y0.sum() / n0.sum())
    return (y1[ix].sum(axis=1) / n1[ix].sum(axis=1)) / (y0[ix].sum(axis=(1, 2)) / n0[ix].sum(axis=(1, 2)))


pv = lambda rb: min(1.0, 2 * min((np.sum(rb >= 1) + 1) / (NREP + 1), (np.sum(rb <= 1) + 1) / (NREP + 1)))
COMP = [("2026/2025", [2]), ("2026/2023-2025", [0, 1, 2])]
UNOS = np.ones((SE_FIN, 4))
YM = {g: {d: mat(YS[g][d]) for d in DES} for g in YS}
PM = {k: mat(v) for k, v in DV.items()}

# ---------- reference models: counts without offset (L) and main model with the live births of the week (P)
G = {"L": familia(YS["L"], X, names, None), "P": familia(YS["L"], X, names, np.log(NV))}
GI = {"P": {d: impacto(G["P"][d], post) for d in DES}}
GB1 = familia(YS["L"], Xs, names_s, np.log(NV))


def rz3(Y_, P_, cols, L):
    rb = razon(Y_, P_, cols, IDX[L])
    return (razon(Y_, P_, cols), q(rb)[0], q(rb)[1], pv(rb), rb)


def ror3(YL, PL, YC, PC, cols, L):
    bl, bc = razon(YL, PL, cols, IDX[L]), razon(YC, PC, cols, IDX[L])
    rr = bl / bc
    return (razon(YL, PL, cols) / razon(YC, PC, cols), q(rr)[0], q(rr)[1], pv(rr))


S22 = rd(fS22)
B47 = rd(fB47)
assert (S22.anio.to_numpy() == a).all() and (S22.semana.to_numpy() == s).all()

# ---------- rate models: offset = log of the cohort denominator
MT = {g: familia(YS[YG[g]], X, names, np.log(DV[g]), guardar=g) for g in NUEVOS}
MS = {g: familia(YS[YG[g]], Xs, names_s, np.log(DV[g]), guardar=f"{g}_sin_tendencia") for g in NUEVOS}
co, tn, wal, imp, dg, sens = [], [], [], [], [], []


def diag(r):
    """Residual diagnostics: autocorrelation of the Pearson residuals, Ljung-Box with 10 lags, Pearson chi-square over degrees of freedom."""
    rp = r["rp"]
    ac = acf(rp, nlags=52, fft=False)
    lb = acorr_ljungbox(rp, lags=[10], return_df=True)
    m = r["m"]
    return dict(
        acf1_pearson=float(ac[1]),
        acf2=float(ac[2]),
        acf3=float(ac[3]),
        acf4=float(ac[4]),
        acf5=float(ac[5]),
        acf52=float(ac[52]),
        limite_2_raiz_n=float(2 / np.sqrt(len(rp))),
        ljung_box_Q10=float(lb.lb_stat[10]),
        ljung_box_p10=float(lb.lb_pvalue[10]),
        pearson_chi2_gl=float(m.pearson_chi2 / m.df_resid),
        desviacion=float(m.deviance),
        AIC=float(m.aic),
        gl_residuales=int(m.df_resid),
        alpha=r["alpha"],
        converge=r["converge"],
    )


for esp, MM in (("completo", MT), ("sin tendencia previa", MS)):
    for g in MM:
        for d in DES:
            r = MM[g][d]
            nm = r["names"]
            dd = diag(r)
            base = dict(modelo=g, grupo_edad=NOM[g], denominador=DNOM[g], especificacion=esp, desenlace=d)
            for i, k in enumerate(nm):
                b, e = float(r["beta"][i]), float(r["se"][i])
                p = float(2 * stats.norm.sf(abs(b / e)))
                lo, hi = b - 1.96 * e, b + 1.96 * e
                co.append(
                    dict(
                        **base,
                        parametro=k,
                        descripcion=DESC[k],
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
                        alpha=r["alpha"],
                        desviacion=dd["desviacion"],
                        AIC=dd["AIC"],
                        pearson_chi2_gl=dd["pearson_chi2_gl"],
                    )
                )
            W, pW, F, pF = wald(r)
            wal.append(
                dict(
                    **base,
                    hipotesis="los cuatro términos de intervención = 0",
                    estadistico_chi2=W,
                    gl=4,
                    p_chi2=pW,
                    estadistico_F=F,
                    gl_den=n - len(nm),
                    p_F=pF,
                    alpha=r["alpha"],
                )
            )
            dg.append(dict(**base, **dd))
            if esp == "completo":
                for tramo, comb in TRAMOS:
                    c = np.array([1.0 if k in comb else 0.0 for k in nm])
                    e_ = float(c @ r["beta"])
                    s_ = float(np.sqrt(c @ r["vc"] @ c))
                    p = float(2 * stats.norm.sf(abs(e_ / s_)))
                    lo, hi = e_ - 1.96 * s_, e_ + 1.96 * s_
                    tn.append(
                        dict(
                            **base,
                            tramo=tramo,
                            estimado_log=e_,
                            se_NW=s_,
                            pct_por_semana=100 * (np.exp(e_) - 1),
                            pct_ic95_inf=100 * (np.exp(lo) - 1),
                            pct_ic95_sup=100 * (np.exp(hi) - 1),
                            p=p,
                        )
                    )
                for cod, vn, mk in VENT:
                    i = impacto(r, mk)
                    imp.append(dict(**base, ventana=cod, ventana_desc=vn, **i))
            else:
                i = impacto(r, post)
                ic = impacto(MT[g][d], post)
                sens.append(
                    dict(
                        **{**base, "especificacion": "sin tendencia previa"},
                        ventana="a",
                        observado=i["observado"],
                        contrafactual=i["contrafactual"],
                        RRR_vs_observado=i["RRR_vs_observado"],
                        RRR_vs_observado_ic_inf=i["RRR_vs_observado_ic_inf"],
                        RRR_vs_observado_ic_sup=i["RRR_vs_observado_ic_sup"],
                        RRR_modelado=i["RRR_modelado"],
                        RRR_modelado_ic_inf=i["RRR_modelado_ic_inf"],
                        RRR_modelado_ic_sup=i["RRR_modelado_ic_sup"],
                        p_log_razon=i["p_log_razon"],
                        AIC_sin_tendencia=dd["AIC"],
                        AIC_completo=float(MT[g][d]["m"].aic),
                        dif_AIC_sin_menos_completo=dd["AIC"] - float(MT[g][d]["m"].aic),
                        RRR_vs_observado_completo=ic["RRR_vs_observado"],
                        completo_ic_inf=ic["RRR_vs_observado_ic_inf"],
                        completo_ic_sup=ic["RRR_vs_observado_ic_sup"],
                        RRR_modelado_completo=ic["RRR_modelado"],
                        dif_RRR_sin_menos_completo_pp=i["RRR_vs_observado"] - ic["RRR_vs_observado"],
                        alpha=r["alpha"],
                        p_prueba_conjunta=pW,
                    )
                )
for d in DES:
    i = impacto(GB1[d], post)
    ic = GI["P"][d]
    sens.append(
        dict(
            modelo="LN",
            grupo_edad=NOM["LN"],
            denominador=DNOM["LN"] + " (Modelo P)",
            especificacion="sin tendencia previa: reajuste del Modelo P",
            desenlace=d,
            ventana="a",
            observado=i["observado"],
            contrafactual=i["contrafactual"],
            RRR_vs_observado=i["RRR_vs_observado"],
            RRR_vs_observado_ic_inf=i["RRR_vs_observado_ic_inf"],
            RRR_vs_observado_ic_sup=i["RRR_vs_observado_ic_sup"],
            RRR_modelado=i["RRR_modelado"],
            RRR_modelado_ic_inf=i["RRR_modelado_ic_inf"],
            RRR_modelado_ic_sup=i["RRR_modelado_ic_sup"],
            p_log_razon=i["p_log_razon"],
            AIC_sin_tendencia=float(GB1[d]["m"].aic),
            AIC_completo=float(G["P"][d]["m"].aic),
            dif_AIC_sin_menos_completo=float(GB1[d]["m"].aic - G["P"][d]["m"].aic),
            RRR_vs_observado_completo=ic["RRR_vs_observado"],
            completo_ic_inf=ic["RRR_vs_observado_ic_inf"],
            completo_ic_sup=ic["RRR_vs_observado_ic_sup"],
            RRR_modelado_completo=ic["RRR_modelado"],
            dif_RRR_sin_menos_completo_pp=i["RRR_vs_observado"] - ic["RRR_vs_observado"],
            alpha=GB1[d]["alpha"],
            p_prueba_conjunta=wald(GB1[d])[1],
        )
    )
for g_, et in (("P", "Modelo P: NV de la semana (reajuste)"), ("L", "conteos, sin offset (reajuste)")):
    for d in DES:
        for cod, vn, mk in VENT:
            imp.append(
                dict(
                    modelo="LN" if g_ == "P" else "L",
                    grupo_edad="menores de 1 año",
                    denominador=et,
                    especificacion="completo (referencia)",
                    desenlace=d,
                    ventana=cod,
                    ventana_desc=vn,
                    **impacto(G[g_][d], mk),
                )
            )
CO = pd.DataFrame(co)
TN = pd.DataFrame(tn)
WA = pd.DataFrame(wal)
IM = pd.DataFrame(imp)
DG = pd.DataFrame(dg)
SE_ = pd.DataFrame(sens)
CO.to_csv(AQUI / "coeficientes_tasas.csv", **Wk)
TN.to_csv(AQUI / "tendencias_netas_tasas.csv", **Wk)
WA.to_csv(AQUI / "prueba_conjunta_tasas.csv", **Wk)
IM.to_csv(AQUI / "impacto_tasas.csv", **Wk)
DG.to_csv(AQUI / "diagnostico_tasas.csv", **Wk)
SE_.to_csv(AQUI / "sensibilidad_sin_tendencia.csv", **Wk)

# ---------- crude rates and rate ratios per year, weeks 1 to SE_FIN
G5 = ["LN", "L52", "C1", "C", "C14"]
tc = []
for d in DES:
    for g in G5:
        Y_, P_ = YM[YG[g]][d], PM[g]
        for j, an in enumerate(ANIOS):
            ev = Y_[:, j].sum()
            tasa = 1000 * ev / P_[:, j].sum() if g == "LN" else 1000 * ev / P_[:, j].mean()
            tc.append(
                dict(
                    tipo="1 tasa por año",
                    desenlace=d,
                    grupo=g,
                    grupo_edad=NOM[g],
                    denominador=DNOM[g],
                    anio=an,
                    eventos=ev,
                    media_semanal_denominador=P_[:, j].mean(),
                    suma_denominador=P_[:, j].sum(),
                    tasa_x1000=tasa,
                    definicion_tasa=(
                        "eventos / suma de NV de las mismas semanas x 1000"
                        if g == "LN"
                        else "eventos / media semanal del denominador x 1000"
                    ),
                )
            )
        for nom, cols in COMP:
            R, lo, hi, p, rb = rz3(Y_, P_, cols, 4)
            _, lo8, hi8, _, _ = rz3(Y_, P_, cols, 8)
            Rc, loc_, hic, _, _ = rz3(Y_, UNOS, cols, 4)
            tc.append(
                dict(
                    tipo="2 razón de tasas",
                    desenlace=d,
                    grupo=g,
                    grupo_edad=NOM[g],
                    denominador=DNOM[g],
                    comparacion=nom,
                    razon=R,
                    ic_inf=lo,
                    ic_sup=hi,
                    p=p,
                    bloque_semanas=4,
                    replicas=NREP,
                    ic_inf_bloques8=lo8,
                    ic_sup_bloques8=hi8,
                    razon_sobre_conteos=Rc,
                    conteos_ic_inf=loc_,
                    conteos_ic_sup=hic,
                    razon_del_denominador=Rc / R,
                )
            )
    for gl in ("LN", "L52"):
        for gc in ("C1", "C", "C14"):
            for nom, cols in COMP:
                R, lo, hi, p = ror3(YM["L"][d], PM[gl], YM[gc][d], PM[gc], cols, 4)
                _, lo8, hi8, _ = ror3(YM["L"][d], PM[gl], YM[gc][d], PM[gc], cols, 8)
                Rc, loc_, hic, _ = ror3(YM["L"][d], UNOS, YM[gc][d], UNOS, cols, 4)
                tc.append(
                    dict(
                        tipo="3 razón de razones",
                        desenlace=d,
                        grupo=f"{gl}/{gc}",
                        grupo_edad=f"menores de 1 año / {NOM[gc]}",
                        denominador=f"{DNOM[gl]} / {DNOM[gc]}",
                        comparacion=nom,
                        razon=R,
                        ic_inf=lo,
                        ic_sup=hi,
                        p=p,
                        bloque_semanas=4,
                        replicas=NREP,
                        ic_inf_bloques8=lo8,
                        ic_sup_bloques8=hi8,
                        razon_sobre_conteos=Rc,
                        conteos_ic_inf=loc_,
                        conteos_ic_sup=hic,
                    )
                )
TC = pd.DataFrame(tc)
TC.to_csv(AQUI / "tasas_crudas_y_razones.csv", **Wk)

# ---------- crude rates per calendar month (no intervals: a month has 4 or 5 weeks)
tm = []
for d in DES:
    for p in PMES:
        fl = {}
        for g in G5:
            yy, dn = YS[YG[g]][d], DV[g]
            mk = p["obj"]
            f_ = dict(
                desenlace=d,
                periodo=p["clave"],
                periodo_es=p["es"],
                parcial=p["parcial"],
                grupo=g,
                grupo_edad=NOM[g],
                denominador=DNOM[g],
                n_semanas=int(mk.sum()),
                eventos=yy[mk].sum(),
                eventos_por_semana=yy[mk].sum() / mk.sum(),
                suma_denominador=dn[mk].sum(),
                tasa_x1000=1000 * yy[mk].sum() / dn[mk].sum(),
            )
            es_, ts_ = [], []
            for an in ("2023", "2024", "2025"):
                m_ = p["refs"].get(an)
                if m_ is None or not m_.sum():
                    f_.update(
                        {
                            f"semanas_{an}": np.nan,
                            f"eventos_{an}": np.nan,
                            f"eventos_por_semana_{an}": np.nan,
                            f"tasa_x1000_{an}": np.nan,
                        }
                    )
                    continue
                f_.update(
                    {
                        f"semanas_{an}": int(m_.sum()),
                        f"eventos_{an}": yy[m_].sum(),
                        f"eventos_por_semana_{an}": yy[m_].sum() / m_.sum(),
                        f"tasa_x1000_{an}": 1000 * yy[m_].sum() / dn[m_].sum(),
                    }
                )
                es_.append(yy[m_].sum() / m_.sum())
                ts_.append(1000 * yy[m_].sum() / dn[m_].sum())
            f_.update(
                anios_previos=len(es_),
                media_previos_eventos_por_semana=float(np.mean(es_)),
                media_previos_tasa_x1000=float(np.mean(ts_)),
                razon_eventos_por_semana=f_["eventos_por_semana"] / float(np.mean(es_)),
                razon_tasas=f_["tasa_x1000"] / float(np.mean(ts_)),
            )
            fl[g] = f_
        for g in G5:
            for gc in ("C1", "C", "C14"):
                fl[g][f"razon_de_razones_eventos_por_semana_sobre_{gc}"] = (
                    fl[g]["razon_eventos_por_semana"] / fl[gc]["razon_eventos_por_semana"]
                    if g in ("LN", "L52")
                    else np.nan
                )
                fl[g][f"razon_de_razones_tasas_sobre_{gc}"] = (
                    fl[g]["razon_tasas"] / fl[gc]["razon_tasas"] if g in ("LN", "L52") else np.nan
                )
            fl[g]["advertencia"] = "sin IC: el mes tiene 4 o 5 semanas" + ("; mes parcial" if p["parcial"] else "")
            tm.append(fl[g])
TMs = pd.DataFrame(tm)
TMs.to_csv(AQUI / "tasas_crudas_por_mes.csv", **Wk)

# ---------- gap by month and by stretch of each group with its own rate model
bl = []
BQ = {}
for g in NUEVOS:
    for d in DES:
        r = MT[g][d]
        b_ = brechas(r["y"], r["fit"], r["cf"], r["cb"])
        b_.insert(0, "desenlace", d)
        b_.insert(0, "denominador", DNOM[g])
        b_.insert(0, "grupo_edad", NOM[g])
        b_.insert(0, "modelo", g)
        b_["fuente"] = "modelo en tasas de este script"
        BQ[(g, d)] = b_.set_index("periodo")
for g in NUEVOS:
    for d in DES:
        b_ = BQ[(g, d)].reset_index()
        if g != "L52":
            l_ = BQ[("L52", d)]
            b_["brecha_pct_menores_1a_cohorte"] = l_.brecha_pct.reindex(b_.periodo).to_numpy()
            b_["diferencia_menores_1a_menos_grupo_pp"] = b_.brecha_pct_menores_1a_cohorte - b_.brecha_pct
            b_["brecha_calibrada_menores_1a_cohorte"] = l_.brecha_calibrada_pct.reindex(b_.periodo).to_numpy()
            b_["nota_diferencia"] = "sin IC: modelos separados"
        bl.append(b_)
k = (
    B47[
        [
            "desenlace",
            "periodo",
            "tipo",
            "periodo_es",
            "parcial",
            "n_semanas",
            "observado",
            "contrafactual",
            "brecha_pct",
            "brecha_I1_inf",
            "brecha_I1_sup",
            "brecha_ajustado_vs_cf_pct",
            "ref_razon_obs_ajustado_min",
            "ref_razon_obs_ajustado_max",
            "ref_razon_obs_ajustado_media",
            "ref_n_anios",
            "ref_detalle",
            "brecha_calibrada_pct",
        ]
    ]
    .rename(columns={"brecha_I1_inf": "brecha_ic_inf", "brecha_I1_sup": "brecha_ic_sup"})
    .copy()
)
k.insert(0, "denominador", DNOM["LN"] + " (Modelo P)")
k.insert(0, "grupo_edad", NOM["LN"])
k.insert(0, "modelo", "LN")
k["fuente"] = "leído de brecha_por_periodo.csv (Modelo P; IC de las extracciones de coeficientes)"
BR = pd.concat(bl + [k], ignore_index=True)
BR.to_csv(AQUI / "brecha_por_mes_grupos.csv", **Wk)

# ---------- rates and counts side by side (main window, counterfactual against observed)
C32 = rd(fC32).set_index(["modelo", "desenlace"])
cmp_ = []


def b1(r):
    i = r["names"].index("tiempo_centrado")
    b, e = r["beta"][i], r["se"][i]
    return float(100 * (np.exp(b) - 1)), float(2 * stats.norm.sf(abs(b / e)))


for g, gcnt in (("C1", "C1"), ("C", "C"), ("C14", "C14"), ("L52", "L"), ("LN", "L")):
    for d in DES:
        c = C32.loc[(gcnt, d)]
        rt = MT[g][d] if g != "LN" else G["P"][d]
        it = impacto(rt, post)
        bt = b1(rt)
        f_ = dict(
            modelo=g,
            grupo_edad=NOM[g],
            denominador_tasas=DNOM[g] + (" (Modelo P)" if g == "LN" else ""),
            desenlace=d,
            RRR_conteos=c.RRR_vs_observado,
            conteos_ic_inf=c.RRR_vs_observado_ic_inf,
            conteos_ic_sup=c.RRR_vs_observado_ic_sup,
            RRR_tasas=it["RRR_vs_observado"],
            tasas_ic_inf=it["RRR_vs_observado_ic_inf"],
            tasas_ic_sup=it["RRR_vs_observado_ic_sup"],
        )
        ss = SE_[(SE_.modelo == g) & (SE_.desenlace == d)].iloc[0]
        f_.update(
            RRR_tasas_sin_tendencia=ss.RRR_vs_observado,
            sin_tendencia_ic_inf=ss.RRR_vs_observado_ic_inf,
            sin_tendencia_ic_sup=ss.RRR_vs_observado_ic_sup,
            p_conjunta_sin_tendencia=ss.p_prueba_conjunta,
        )
        f_.update(
            dif_tasas_menos_conteos_pp=f_["RRR_tasas"] - f_["RRR_conteos"],
            dif_sin_tendencia_menos_tasas_pp=f_["RRR_tasas_sin_tendencia"] - f_["RRR_tasas"],
            tend_previa_tasas_pct_semana=bt[0],
            p_tend_previa_tasas=bt[1],
            p_conjunta_conteos=c.p_prueba_conjunta,
            p_conjunta_tasas=wald(rt)[1],
        )
        cero = lambda lo, hi: bool(lo <= 0 <= hi)
        z = {
            "conteos": cero(f_["conteos_ic_inf"], f_["conteos_ic_sup"]),
            "tasas": cero(f_["tasas_ic_inf"], f_["tasas_ic_sup"]),
            "sin tendencia": cero(f_["sin_tendencia_ic_inf"], f_["sin_tendencia_ic_sup"]),
        }
        f_.update(
            ic_incluye_cero_conteos=z["conteos"],
            ic_incluye_cero_tasas=z["tasas"],
            ic_incluye_cero_sin_tendencia=z["sin tendencia"],
            cambia_signo_conteos_a_tasas=bool(np.sign(f_["RRR_conteos"]) != np.sign(f_["RRR_tasas"])),
            cambia_signo_tasas_a_sin_tendencia=bool(np.sign(f_["RRR_tasas"]) != np.sign(f_["RRR_tasas_sin_tendencia"])),
        )
        cam = []
        if f_["cambia_signo_conteos_a_tasas"]:
            cam.append("cambia el signo de conteos a tasas")
        if z["conteos"] != z["tasas"]:
            cam.append("de conteos a tasas el IC pasa a " + ("incluir" if z["tasas"] else "excluir") + " el cero")
        if f_["cambia_signo_tasas_a_sin_tendencia"]:
            cam.append("cambia el signo al quitar la tendencia previa")
        if z["tasas"] != z["sin tendencia"]:
            cam.append(
                "al quitar la tendencia previa el IC pasa a "
                + ("incluir" if z["sin tendencia"] else "excluir")
                + " el cero"
            )
        f_["cambio"] = "; ".join(cam) if cam else "ninguno"
        cmp_.append(f_)
CM = pd.DataFrame(cmp_)
CM.to_csv(AQUI / "comparacion_tasas_y_conteos.csv", **Wk)

# ---------- weekly series of rates
ss_ = []
for g in G5:
    for d in DES:
        dn = DV[g]
        y = YS[YG[g]][d]
        if g == "LN":
            fit, cf, lo, hi = (S22[f"{d}_{k}"].to_numpy(float) for k in ("ajustado", "cf", "cf_p2.5", "cf_p97.5"))
            fuente = "serie_semanal_obs_cf.csv (Modelo P)"
        else:
            r = MT[g][d]
            fit, cf = r["fit"], r["cf"]
            lo, hi = np.quantile(r["cb"], [0.025, 0.975], axis=0)
            fuente = "modelo en tasas de este script"
        x = pd.DataFrame(
            dict(
                grupo=g,
                grupo_edad=NOM[g],
                denominador=DNOM[g],
                desenlace=d,
                anio=a,
                semana=s,
                fec_inicio_SE=T.fec_inicio_SE,
                eventos_observados=y,
                denominador_valor=dn,
                tasa_observada_x1000=1000 * y / dn,
                tasa_ajustada_x1000=1000 * fit / dn,
                tasa_contrafactual_x1000=np.where(post, 1000 * cf / dn, np.nan),
                contrafactual_ic_inf_x1000=np.where(post, 1000 * lo / dn, np.nan),
                contrafactual_ic_sup_x1000=np.where(post, 1000 * hi / dn, np.nan),
                fuente=fuente,
            )
        )
        ss_.append(x)
SS = pd.concat(ss_, ignore_index=True)
SS.to_csv(AQUI / "series_semanales_tasas.csv", **Wk)

print("outputs written to:", AQUI)
