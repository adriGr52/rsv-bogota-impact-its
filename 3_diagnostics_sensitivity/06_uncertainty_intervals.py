"""Uncertainty of the counterfactual and of the relative reduction: five kinds of 95% interval for model P.

What it does
    For three weekly outcomes in infants under 1 year and the period from the first intervention to the end of the
    series, it computes intervals for the counterfactual total, the averted events and the relative reduction
    (against the observed and against the fitted values):
    I1 coefficient draws with the Newey-West covariance (draws read from the first block);
    I2 coefficient draws with an AR(1)-prewhitened covariance;
    I3 prediction with independent weeks: negative binomial variation added to each draw of I1;
    I4 prediction with dependence between weeks: weekly noise from a Gaussian copula with AR(1) correlation;
    I5 circular moving-block bootstrap of the Pearson residuals (blocks of 8, 4 and 13 weeks), refitting the model.
    It also saves weekly bands for the post-intervention period, the coverage of the bands computed on the fitted
    values, and a formatted table.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit; re-estimated in every bootstrap replicate.
    I2: one AR(1) per score component, clipped to +/-0.97, then Newey-West with 5 lags; N_BOOT = 1000 draws from a
    generator with seed SEED = 20260604 (order hospitalization, intensive care, outpatient).
    I3 and I4: one generator with seed SEED + 1 = 20260605; for each outcome I3, then I4, then the noise used for
    the coverage. The AR(1) correlation of I4 is the lag-1 autocorrelation of the Pearson residuals of model P.
    I5: NREP = 2000 replicates; a new generator with seed SEED for each block length.
    Intervals: percentiles 2.5 and 97.5.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, nv_semanales, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    <out>/1_main_model/02_cumulative_impact/extracciones_{outcome}.csv;
    <out>/3_diagnostics_sensitivity/01_residual_diagnostics/acf_pacf.csv.

Files written (in <out>/3_diagnostics_sensitivity/06_uncertainty_intervals/)
    intervalos_incertidumbre.csv, bandas_semanales.csv, cobertura_bandas.csv, incertidumbre_formateada.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import _get_sandwich_arrays, S_hac_simple, weights_bartlett
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Uncertainty of the counterfactual and of the relative reduction: five kinds of interval."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
BLOCK = Path(ARGS.out) / "3_diagnostics_sensitivity"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
SEED = 20260604
N_BOOT = 1000
NREP = 2000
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
nv = T.nv_semanales.to_numpy(float)
post = (T.pre_post_RSVpreF == 1).to_numpy()
q = lambda v: np.quantile(v, [0.025, 0.975])


def ajustar(y):
    mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    return (
        sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit() if alpha > 0 else None
    ), alpha


def hac_prew(m, L=5):
    xu, hinv = _get_sandwich_arrays(m)
    nn, k = xu.shape
    rho = np.array([np.clip(np.sum(xu[1:, j] * xu[:-1, j]) / np.sum(xu[:-1, j] ** 2), -0.97, 0.97) for j in range(k)])
    e = xu[1:] - xu[:-1] * rho
    Dm = np.diag(1 / (1 - rho))
    return (
        hinv
        @ (Dm @ S_hac_simple(e, nlags=L, weights_func=weights_bartlett) @ Dm * nn / (nn - 1))
        @ hinv
        * nn
        / (nn - k)
    )


def nb_sim(rng, mu, alpha):
    return rng.poisson(rng.gamma(shape=1 / alpha, scale=alpha * mu))


def nb_copula(rng, mu, alpha, rho):
    """Negative binomial counts with AR(1) dependence between weeks through a Gaussian copula (rows = draws)."""
    R_, K_ = mu.shape
    z = np.empty((R_, K_))
    z[:, 0] = rng.standard_normal(R_)
    for t in range(1, K_):
        z[:, t] = rho * z[:, t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(R_)
    return stats.nbinom.ppf(stats.norm.cdf(z), 1 / alpha, 1 / (1 + alpha * mu))


ACF1 = (
    pd.read_csv(BLOCK / "01_residual_diagnostics/acf_pacf.csv", **RT)
    .query("modelo == 'P' and rezago == 1 and periodo.str.startswith('serie')", engine="python")
    .set_index("desenlace")
    .acf
)
rngc = np.random.default_rng(SEED)
rngp = np.random.default_rng(SEED + 1)
FIT = {}
out = []
BW = []
cob = []


def fila(d, cod, nom, cant, v, lo, hi, nota=""):
    out.append(
        dict(
            desenlace=d,
            intervalo=cod,
            descripcion_intervalo=nom,
            cantidad=cant,
            valor=v,
            ic_inf=lo,
            ic_sup=hi,
            ancho=(hi - lo) if pd.notna(lo) else np.nan,
            nota=nota,
        )
    )


NOMI = {
    "I1": "extracciones de coeficientes, Newey-West 5 rezagos",
    "I2": "extracciones de coeficientes, preblanqueo AR(1)",
    "I3": "predicción, semanas independientes",
    "I4": "predicción, dependencia AR(1) entre semanas",
    "I5": "bootstrap por bloques de residuos, 8 semanas",
    "I5-4": "bootstrap por bloques de residuos, 4 semanas",
    "I5-13": "bootstrap por bloques de residuos, 13 semanas",
}
CANT = ["total contrafactual", "eventos evitados", "RRR frente a observado (%)", "RRR modelada (%)"]
for d in DES:
    y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
    m, alpha = ajustar(y)
    beta = np.asarray(m.params)
    fit = np.exp(X @ beta + off)
    cf = np.exp(Xc @ beta + off)
    O, A_, C_ = y[post].sum(), fit[post].sum(), cf[post].sum()
    FIT[d] = (y, m, alpha, beta, fit, cf)
    punto = {
        "total contrafactual": C_,
        "eventos evitados": C_ - O,
        "RRR frente a observado (%)": 100 * (1 - O / C_),
        "RRR modelada (%)": 100 * (1 - A_ / C_),
    }

    def cuatro(cod, Cb, Ab=None, Ob=None, nota=""):
        Ob_ = O if Ob is None else Ob
        v = {
            "total contrafactual": Cb,
            "eventos evitados": Cb - Ob_,
            "RRR frente a observado (%)": 100 * (1 - Ob_ / Cb),
            "RRR modelada (%)": (100 * (1 - Ab / Cb) if Ab is not None else None),
        }
        for c in CANT:
            if v[c] is None:
                fila(d, cod, NOMI[cod], c, punto[c], np.nan, np.nan, "NA: no aplica a este intervalo")
            else:
                lo, hi = q(v[c])
                fila(d, cod, NOMI[cod], c, punto[c], lo, hi, nota)

    # I1: coefficient draws saved by the cumulative-impact script of the first block
    bb = pd.read_csv(MAIN / f"02_cumulative_impact/extracciones_{d}.csv", index_col=0, **RT).to_numpy(float)
    fb = np.exp(X @ bb.T + off[:, None]).T
    cb = np.exp(Xc @ bb.T + off[:, None]).T
    Cb1 = cb[:, post].sum(axis=1)
    cuatro("I1", Cb1, fb[:, post].sum(axis=1), nota="observado fijo; alpha y nacidos vivos fijos")
    # I2: prewhitened covariance
    b2 = rngc.multivariate_normal(beta, hac_prew(m), size=N_BOOT)
    f2 = np.exp(X @ b2.T + off[:, None]).T
    c2 = np.exp(Xc @ b2.T + off[:, None]).T
    Cb2 = c2[:, post].sum(axis=1)
    cuatro(
        "I2",
        Cb2,
        f2[:, post].sum(axis=1),
        nota="observado fijo; covarianza con preblanqueo escalar AR(1) de los scores y Newey-West 5 rezagos",
    )
    # I3 and I4: prediction
    rho = float(ACF1[d])
    mu_post = cb[:, post]
    s3 = nb_sim(rngp, mu_post, alpha)
    s4 = nb_copula(rngp, mu_post, alpha, rho)
    cuatro(
        "I3",
        s3.sum(axis=1).astype(float),
        nota=f"a cada extracción de I1 se le agrega variación binomial negativa independiente por semana (alpha {alpha!r})",
    )
    cuatro(
        "I4",
        s4.sum(axis=1).astype(float),
        nota=f"como I3 con dependencia AR(1) entre semanas por cópula gaussiana, rho = {rho!r} (ACF de rezago 1 de los residuos de Pearson)",
    )
    # weekly bands in the post-intervention period and coverage with the fitted values
    bm = np.quantile(cb[:, post], [0.025, 0.975], axis=0)
    bp = np.quantile(s4, [0.025, 0.975], axis=0)
    bi = np.quantile(s3, [0.025, 0.975], axis=0)
    for j, i in enumerate(np.where(post)[0]):
        BW.append(
            dict(
                desenlace=d,
                anio=int(T.anio[i]),
                semana=int(T.semana[i]),
                fec_inicio_SE=T.fec_inicio_SE[i],
                nv_semanales=nv[i],
                observado=y[i],
                ajustado=fit[i],
                contrafactual=cf[i],
                cf_media_p2_5=bm[0, j],
                cf_media_p97_5=bm[1, j],
                cf_prediccion_p2_5=bp[0, j],
                cf_prediccion_p97_5=bp[1, j],
                cf_prediccion_indep_p2_5=bi[0, j],
                cf_prediccion_indep_p97_5=bi[1, j],
                **{
                    f"{k}_tasa_x1000nv": 1000 * v / nv[i]
                    for k, v in [
                        ("observado", y[i]),
                        ("contrafactual", cf[i]),
                        ("cf_media_p2_5", bm[0, j]),
                        ("cf_media_p97_5", bm[1, j]),
                        ("cf_prediccion_p2_5", bp[0, j]),
                        ("cf_prediccion_p97_5", bp[1, j]),
                    ]
                },
            )
        )
    fm_ = np.quantile(fb, [0.025, 0.975], axis=0)
    sf = nb_copula(rngp, fb, alpha, rho)
    fp_ = np.quantile(sf, [0.025, 0.975], axis=0)
    for per, mk in [
        ("periodo previo (150 semanas)", ~post),
        ("periodo posterior (52 semanas)", post),
        ("serie completa (202 semanas)", np.ones(n, bool)),
    ]:
        cob.append(
            dict(
                desenlace=d,
                periodo=per,
                n_semanas=int(mk.sum()),
                cobertura_banda_media_pct=float(100 * np.mean((y[mk] >= fm_[0, mk]) & (y[mk] <= fm_[1, mk]))),
                cobertura_intervalo_prediccion_pct=float(100 * np.mean((y[mk] >= fp_[0, mk]) & (y[mk] <= fp_[1, mk]))),
                ancho_medio_banda_media_pct=float(100 * np.mean((fm_[1, mk] - fm_[0, mk]) / fit[mk])),
                ancho_medio_prediccion_pct=float(100 * np.mean((fp_[1, mk] - fp_[0, mk]) / fit[mk])),
            )
        )
# ---------- I5: circular moving-block bootstrap of the Pearson residuals
for L, cod in [(8, "I5"), (4, "I5-4"), (13, "I5-13")]:
    rngb = np.random.default_rng(SEED)
    nb_ = int(np.ceil(n / L))
    for d in DES:
        y, m, alpha, beta, fit, cf = FIT[d]
        rp = np.asarray(m.resid_pearson)
        sd = np.sqrt(fit + alpha * fit**2)
        O, A_, C_ = y[post].sum(), fit[post].sum(), cf[post].sum()
        ini = rngb.integers(0, n, size=(NREP, nb_))
        idx = ((ini[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(NREP, nb_ * L)[:, :n]
        ys = np.rint(np.maximum(0, fit[None, :] + rp[idx] * sd[None, :]))
        Cb = np.full(NREP, np.nan)
        Ab = np.full(NREP, np.nan)
        Ob = ys[:, post].sum(axis=1)
        al = np.full(NREP, np.nan)
        for r in range(NREP):
            mr, ar = ajustar(ys[r])
            al[r] = ar
            if mr is None:
                continue
            br = np.asarray(mr.params)
            Cb[r] = np.exp(Xc[post] @ br + off[post]).sum()
            Ab[r] = np.exp(X[post] @ br + off[post]).sum()
        assert not np.isnan(
            Cb
        ).any(), f"{int(np.isnan(Cb).sum())} replicates with non-positive alpha in {d}, blocks of {L}"
        v = {
            "total contrafactual": Cb,
            "eventos evitados": Cb - Ob,
            "RRR frente a observado (%)": 100 * (1 - Ob / Cb),
            "RRR modelada (%)": 100 * (1 - Ab / Cb),
        }
        pun = {
            "total contrafactual": C_,
            "eventos evitados": C_ - O,
            "RRR frente a observado (%)": 100 * (1 - O / C_),
            "RRR modelada (%)": 100 * (1 - A_ / C_),
        }
        fx = q(100 * (1 - O / Cb))
        for c in CANT:
            lo, hi = q(v[c])
            fila(
                d,
                cod,
                NOMI[cod],
                c,
                pun[c],
                lo,
                hi,
                f"{NREP} réplicas; bloques móviles circulares de {L} semanas; modelo reajustado con alpha de Cameron-Trivedi reestimado (mediana {np.median(al)!r}); lo observado también varía entre réplicas; mediana del estadístico {np.median(v[c])!r}"
                + (f"; con lo observado fijo el IC sería {fx[0]!r} a {fx[1]!r}" if c.startswith("RRR frente") else ""),
            )
I = pd.DataFrame(out)
a1 = I[I.intervalo == "I1"].set_index(["desenlace", "cantidad"]).ancho
I["razon_ancho_vs_I1"] = [
    w / a1[(d, c)] if pd.notna(w) else np.nan for d, c, w in zip(I.desenlace, I.cantidad, I.ancho)
]
I["excluye_cero"] = np.where(
    I.cantidad.isin(["eventos evitados", "RRR frente a observado (%)", "RRR modelada (%)"]) & I.ic_inf.notna(),
    I.ic_inf > 0,
    np.nan,
)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
I.to_csv(AQUI / "intervalos_incertidumbre.csv", **Wk)
BW = pd.DataFrame(BW)
COB = pd.DataFrame(cob)
BW.to_csv(AQUI / "bandas_semanales.csv", **Wk)
COB.to_csv(AQUI / "cobertura_bandas.csv", **Wk)
# ---------- formatted table (built from intervalos_incertidumbre.csv)
K = pd.read_csv(AQUI / "intervalos_incertidumbre.csv", **RT)
ENI = {
    "I1": "I1. Coefficient draws, Newey–West covariance, 5 lags",
    "I2": "I2. Coefficient draws, AR(1)-prewhitened covariance",
    "I3": "I3. Prediction interval, independent weeks",
    "I4": "I4. Prediction interval, AR(1) dependence between weeks",
    "I5": "I5. Residual moving-block bootstrap, 8-week blocks",
    "I5-4": "I5. Residual moving-block bootstrap, 4-week blocks",
    "I5-13": "I5. Residual moving-block bootstrap, 13-week blocks",
}
ENC = {
    "RRR frente a observado (%)": "RRR vs. observed, %",
    "RRR modelada (%)": "RRR, fitted vs. counterfactual, %",
    "eventos evitados": "Averted cases",
    "total contrafactual": "Counterfactual cases",
}
M_ = "\u2212"
ts = []
for c, dec in [
    ("RRR frente a observado (%)", 1),
    ("RRR modelada (%)", 1),
    ("eventos evitados", 0),
    ("total contrafactual", 0),
]:
    for cod in NOMI:
        r = {"Quantity": ENC[c], "Interval": ENI[cod]}
        for d in DES:
            z = K[(K.cantidad == c) & (K.intervalo == cod) & (K.desenlace == d)].iloc[0]
            r[EN[d]] = (
                "NA"
                if pd.isna(z.ic_inf)
                else f"{z.valor:,.{dec}f} ({z.ic_inf:,.{dec}f} to {z.ic_sup:,.{dec}f})".replace("-", M_)
            )
        ts.append(r)
TS = pd.DataFrame(ts)
TS.to_csv(AQUI / "incertidumbre_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
