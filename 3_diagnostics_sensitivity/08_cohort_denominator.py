"""Alternative denominator: rolling birth cohort instead of the live births of the week.

What it does
    Builds three weekly denominators from the weekly live births of the table: N (births of the week), C52 (sum of
    the births of the 52 preceding weeks) and C26 (sum of the 26 preceding weeks). The cohorts exist from week
    1/2024. Model P is refitted on the series from week 1/2024 with four offsets (log N, log C52, log C26 and
    none) for three weekly outcomes in infants under 1 year; the table of models adds reference rows read from the
    outputs of earlier scripts. It also computes crude rates and rate ratios for weeks 1 to 45 with N and with C52,
    and the weekly series of the rate per 1,000 infants under 1 year.

Method and parameters
    Design rebuilt from the week index. Dispersion (alpha): moment estimator from a Poisson fit.
    Covariances: Newey-West with 5 lags, and AR(1) prewhitening of the scores followed by Newey-West with 5 lags.
    Counterfactual: the four intervention terms set to zero; impact period from week 47/2025.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; two new generators
    with seed SEED = 20260604 for each offset (one per covariance), order hospitalization, intensive care,
    outpatient.
    Crude rate ratios: moving-block bootstrap paired by calendar week, NREP = 2000 replicates, one generator with
    seed SEED (indices for blocks of 4 weeks first, then for blocks of 8); p = 2 * min(P(R >= 1), P(R <= 1)) with
    the (+1)/(B+1) correction. SE_FIN = 45 is the last week of the crude comparison.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, nv_semanales, log_nv, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    <out>/1_main_model/: 01_model_p_coefficients/coeficientes_modeloP.csv,
    02_cumulative_impact/impacto_acumulado.csv, 02_cumulative_impact/serie_semanal_obs_cf.csv.
    <out>/3_diagnostics_sensitivity/: 04_sensitivity_table/sensibilidad_completa.csv, 06_uncertainty_intervals/intervalos_incertidumbre.csv.

Files written (in <out>/3_diagnostics_sensitivity/08_cohort_denominator/)
    denominadores_semanales.csv, razones_denominadores.csv, modelos_por_denominador.csv,
    tasas_crudas_denominador_cohorte.csv, serie_semanal_tasa_cohorte.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac, _get_sandwich_arrays, S_hac_simple, weights_bartlett
from statsmodels.tsa.stattools import acf
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Alternative denominator: rolling birth cohort instead of the live births of the week."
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
SE_FIN = 45
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
print("table:", f.name, "| rows", len(T))
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
q = lambda v: np.quantile(v, [0.025, 0.975])
CUTS = ((2025, 47), (2026, 9))
# ---------- 1. denominators
nv = T.nv_semanales.to_numpy(float)
assert not np.isnan(nv).any() and (nv > 0).all(), "a weekly live-birth count is missing or not positive"
dif = T.fecha.diff().dt.days.iloc[1:]
assert (dif == 7).all(), "the series is not made of consecutive weeks"
cs = np.concatenate([[0.0], np.cumsum(nv)])
n_all = len(T)
C52 = np.array([cs[i] - cs[i - 52] if i >= 52 else np.nan for i in range(n_all)])
C26 = np.array([cs[i] - cs[i - 26] if i >= 26 else np.nan for i in range(n_all)])
T["N"] = nv
T["C52"] = C52
T["C26"] = C26
i0 = int(np.flatnonzero((T.anio == 2024) & (T.semana == 1))[0])
D = T.iloc[i0:].reset_index(drop=True)
DEN = D[["anio", "semana", "fec_inicio_SE", "N", "C52", "C26"]].copy()
DEN.to_csv(AQUI / "denominadores_semanales.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
W45 = D[D.semana <= SE_FIN]
assert (W45.groupby("anio").size() == SE_FIN).all()
mm = W45.groupby("anio")[["N", "C52", "C26"]].mean()
rz = []
for k, tx in [
    ("N", "suma de nacimientos de la semana, SE 1 a 45"),
    ("C52", "media de la cohorte de 52 semanas, SE 1 a 45"),
    ("C26", "media de la cohorte de 26 semanas, SE 1 a 45"),
]:
    v = {y: (W45.loc[W45.anio == y, k].sum() if k == "N" else mm.loc[y, k]) for y in (2024, 2025, 2026)}
    r = dict(
        denominador=k,
        definicion=tx,
        valor_2024=v[2024],
        valor_2025=v[2025],
        valor_2026=v[2026],
        razon_2026_2025=v[2026] / v[2025],
        razon_2025_2024=v[2025] / v[2024],
        razon_2026_2024=v[2026] / v[2024],
    )
    rz.append(r)
RZ = pd.DataFrame(rz)
RZ.to_csv(AQUI / "razones_denominadores.csv", index=False, float_format="%.17g", encoding="utf-8-sig")


# impact window: epidemiological week 47/2025 to the end of the series
def geq(D, cut):
    a, s = D.anio.to_numpy(), D.semana.to_numpy()
    return (a > cut[0]) | ((a == cut[0]) & (s >= cut[1]))


win = geq(D, (2025, 47))


# ---------- 2. model P with four offsets
def diseno(D, cuts=CUTS):
    n = len(D)
    t = np.arange(n, dtype=float)
    c = {"tiempo_centrado": t}
    x1 = geq(D, cuts[0]).astype(float)
    x2 = geq(D, cuts[1]).astype(float)
    c["pre_post_RSVpreF"] = x1
    c["t_postRSVpreF"] = np.maximum(0, t - t[x1 == 1].min())
    c["pre_post_Nirsevimab"] = x2
    c["t_postNirsevimab"] = np.maximum(0, t - t[x2 == 1].min())
    for k in (1, 2):
        c[f"sin_k{k}"] = np.sin(2 * np.pi * k * t / 52)
        c[f"cos_k{k}"] = np.cos(2 * np.pi * k * t / 52)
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


X, names = diseno(D)
Xc = X.copy()
for z in ZERO:
    Xc[:, names.index(z)] = 0
OFF = {
    "N": ("offset log(N): nacimientos de la semana; serie desde SE 1/2024", np.log(D.N.to_numpy(float))),
    "C52": ("offset log(C52): cohorte móvil de 52 semanas; serie desde SE 1/2024", np.log(D.C52.to_numpy(float))),
    "C26": ("offset log(C26): cohorte móvil de 26 semanas; serie desde SE 1/2024", np.log(D.C26.to_numpy(float))),
    "ninguno": ("sin offset (conteos); serie desde SE 1/2024", np.zeros(len(D))),
}
assert np.allclose(OFF["N"][1], D.log_nv.to_numpy(float), rtol=1e-12)
M = []
SER = {}
for cod, (nom, off) in OFF.items():
    rng = np.random.default_rng(SEED)
    rngp = np.random.default_rng(SEED)
    for d in DES:
        y = D[f"{PRE[d]}_lt1a"].to_numpy(float)
        m, alpha = ajustar(y, X, off)
        beta = np.asarray(m.params)
        vc = np.asarray(cov_hac(m, nlags=5))
        vp = hac(m, 5, prew=True)
        assert np.allclose(hac(m, 5), vc, rtol=1e-8)
        se = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        bp = rngp.multivariate_normal(beta, vp, size=N_BOOT)
        fit = np.exp(X @ beta + off)
        cf = np.exp(Xc @ beta + off)
        O, A_, C_ = y[win].sum(), fit[win].sum(), cf[win].sum()

        def rr(b):
            fb = np.exp(X @ b.T + off[:, None]).T
            cb = np.exp(Xc @ b.T + off[:, None]).T
            return (
                100 * (1 - O / cb[:, win].sum(axis=1)),
                100 * (1 - fb[:, win].sum(axis=1) / cb[:, win].sum(axis=1)),
                cb,
            )

        r1, r2, cb = rr(bb)
        p1, p2, _ = rr(bp)
        j = names.index("tiempo_centrado")
        sep = np.sqrt(np.diag(vp))
        xu = _get_sandwich_arrays(m)[0]
        rho_s = np.array([np.sum(xu[1:, c_] * xu[:-1, c_]) / np.sum(xu[:-1, c_] ** 2) for c_ in range(xu.shape[1])])
        M.append(
            dict(
                denominador=cod,
                especificacion=nom,
                desenlace=d,
                n=len(D),
                alpha=alpha,
                observado=float(O),
                contrafactual=float(C_),
                contrafactual_ic_inf=q(cb[:, win].sum(axis=1))[0],
                contrafactual_ic_sup=q(cb[:, win].sum(axis=1))[1],
                RRR=float(100 * (1 - O / C_)),
                RRR_NW_inf=q(r1)[0],
                RRR_NW_sup=q(r1)[1],
                RRR_prew_inf=q(p1)[0],
                RRR_prew_sup=q(p1)[1],
                RRR_modelada=float(100 * (1 - A_ / C_)),
                RRRm_NW_inf=q(r2)[0],
                RRRm_NW_sup=q(r2)[1],
                RRRm_prew_inf=q(p2)[0],
                RRRm_prew_sup=q(p2)[1],
                tend_previa_pct_semana=float(100 * (np.exp(beta[j]) - 1)),
                tend_previa_ic_inf=float(100 * (np.exp(beta[j] - 1.96 * se[j]) - 1)),
                tend_previa_ic_sup=float(100 * (np.exp(beta[j] + 1.96 * se[j]) - 1)),
                p_tend_previa_NW=float(2 * stats.norm.sf(abs(beta[j] / se[j]))),
                p_tend_previa_prew=float(2 * stats.norm.sf(abs(beta[j] / sep[j]))),
                tend_previa_pct_anual=float(100 * (np.exp(52 * beta[j]) - 1)),
                acf1_pearson=float(acf(np.asarray(m.resid_pearson), nlags=1, fft=False)[1]),
                AIC=float(m.aic),
                rho_max_scores=float(rho_s.max()),
                razon_ee_prew_NW_max=float((sep / se).max()),
            )
        )
        SER[(cod, d)] = dict(
            obs=y, fit=fit, cf=cf, lo=np.quantile(cb, 0.025, axis=0), hi=np.quantile(cb, 0.975, axis=0)
        )
M = pd.DataFrame(M)
# reference rows: model P with the complete series and the specification without 2023, read from the outputs of earlier scripts
S44 = pd.read_csv(BLOCK / "04_sensitivity_table/sensibilidad_completa.csv", **RT)
C1 = S44[S44.codigo == "C1"].set_index("desenlace")
P44 = S44[S44.codigo == "P"].set_index("desenlace")
F11 = S44[S44.codigo == "F11"].set_index("desenlace")
mN = M[M.denominador == "N"].set_index("desenlace")
I22 = (
    pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT)
    .query("ventana == 'a'")
    .set_index("desenlace")
)
I46 = pd.read_csv(BLOCK / "06_uncertainty_intervals/intervalos_incertidumbre.csv", **RT)
I2m = I46[(I46.intervalo == "I2") & I46.cantidad.str.startswith("RRR modelada")].set_index("desenlace")
CO = pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
CO = CO[CO.parametro == "tiempo_centrado"].set_index("desenlace")
REF = []
for d in DES:
    REF.append(
        dict(
            denominador="P (serie completa)",
            especificacion="Modelo P, serie completa desde SE 1/2023 (202 semanas), offset log(N)",
            desenlace=d,
            n=len(T),
            alpha=P44.alpha[d],
            observado=I22.observado[d],
            contrafactual=I22.contrafactual[d],
            contrafactual_ic_inf=I22.contrafactual_ic_inf[d],
            contrafactual_ic_sup=I22.contrafactual_ic_sup[d],
            RRR=I22.RRR[d],
            RRR_NW_inf=I22.RRR_ic_inf[d],
            RRR_NW_sup=I22.RRR_ic_sup[d],
            RRR_prew_inf=F11.RRR_ic_inf[d],
            RRR_prew_sup=F11.RRR_ic_sup[d],
            RRR_modelada=P44.RRR_modelada[d],
            RRRm_NW_inf=P44.RRR_modelada_ic_inf[d],
            RRRm_NW_sup=P44.RRR_modelada_ic_sup[d],
            RRRm_prew_inf=I2m.ic_inf[d],
            RRRm_prew_sup=I2m.ic_sup[d],
            tend_previa_pct_semana=CO.pct_cambio[d],
            tend_previa_ic_inf=CO.pct_ic95_inf[d],
            tend_previa_ic_sup=CO.pct_ic95_sup[d],
            p_tend_previa_NW=CO.p[d],
            p_tend_previa_prew=np.nan,
            tend_previa_pct_anual=float(100 * (np.exp(52 * CO.beta[d]) - 1)),
            acf1_pearson=P44.acf1_pearson[d],
            AIC=P44.AIC[d],
        )
    )
    REF.append(
        dict(
            denominador="C1",
            especificacion="sin 2023 (C1), leída de la tabla de sensibilidad",
            desenlace=d,
            n=int(C1.n[d]),
            alpha=C1.alpha[d],
            observado=C1.observado[d],
            contrafactual=C1.contrafactual[d],
            RRR=C1.RRR[d],
            RRR_NW_inf=C1.RRR_ic_inf[d],
            RRR_NW_sup=C1.RRR_ic_sup[d],
            RRR_modelada=C1.RRR_modelada[d],
            RRRm_NW_inf=C1.RRR_modelada_ic_inf[d],
            RRRm_NW_sup=C1.RRR_modelada_ic_sup[d],
            acf1_pearson=C1.acf1_pearson[d],
            AIC=C1.AIC[d],
        )
    )
MT = pd.concat([M, pd.DataFrame(REF)], ignore_index=True)
bN = mN.RRR.to_dict()
bP = I22.RRR.to_dict()
MT["dif_RRR_vs_N150_pp"] = MT.RRR - MT.desenlace.map(bN)
MT["dif_RRR_vs_P_completa_pp"] = MT.RRR - MT.desenlace.map(bP)
MT["dif_AIC_vs_N150"] = np.where(MT.n == len(D), MT.AIC - MT.desenlace.map(mN.AIC.to_dict()), np.nan)
MT.to_csv(AQUI / "modelos_por_denominador.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- 3. crude rates with the cohort denominator (moving-block bootstrap paired by calendar week)
ANIOS = [2024, 2025, 2026]
OC = {d: f"{PRE[d]}_lt1a" for d in DES}
Y = {
    d: W45.pivot(index="semana", columns="anio", values=c).loc[range(1, SE_FIN + 1), ANIOS].to_numpy(float)
    for d, c in OC.items()
}
PN = W45.pivot(index="semana", columns="anio", values="N").loc[range(1, SE_FIN + 1), ANIOS].to_numpy(float)
PC = W45.pivot(index="semana", columns="anio", values="C52").loc[range(1, SE_FIN + 1), ANIOS].to_numpy(float)
rng = np.random.default_rng(SEED)


def indices(L):
    nb = int(np.ceil(SE_FIN / L))
    ini = rng.integers(0, SE_FIN - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :SE_FIN]


IDX = {4: indices(4), 8: indices(8)}
t1 = []
for d in DES:
    for j, a in enumerate(ANIOS):
        ev = Y[d][:, j].sum()
        pm = PC[:, j].mean()
        t1.append(
            dict(
                desenlace=d,
                fila=f"año {a}",
                eventos=ev,
                nacidos_vivos_SE1_45=PN[:, j].sum(),
                tasa_x1000_nacidos_vivos=1000 * ev / PN[:, j].sum(),
                menores_1a_media_C52=pm,
                tasa_x1000_menores_1a=1000 * ev / pm,
            )
        )
    for jc, comp in ((1, 2025), (0, 2024)):
        y1, y0 = Y[d][:, 2], Y[d][:, jc]
        fila = dict(desenlace=d, fila=f"razón de tasas 2026/{comp}")
        for den, P_, L in (("N", PN, 4), ("C52", PC, 4), ("N", PN, 8), ("C52", PC, 8)):
            R = (y1.sum() / P_[:, 2].sum()) / (y0.sum() / P_[:, jc].sum())
            ix = IDX[L]
            rb = (y1[ix].sum(axis=1) / P_[:, 2][ix].sum(axis=1)) / (y0[ix].sum(axis=1) / P_[:, jc][ix].sum(axis=1))
            lo, hi = q(rb)
            p = min(1.0, 2 * min((np.sum(rb >= 1) + 1) / (NREP + 1), (np.sum(rb <= 1) + 1) / (NREP + 1)))
            sfx = f"{den}_L{L}"
            fila[f"RR_{sfx}"] = R
            fila[f"RR_{sfx}_inf"] = lo
            fila[f"RR_{sfx}_sup"] = hi
            fila[f"p_{sfx}"] = p
        t1.append(fila)
T1 = pd.DataFrame(t1)
T1.to_csv(AQUI / "tasas_crudas_denominador_cohorte.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- 4. weekly series of the rate per 1,000 infants under 1 year
S = D[["anio", "semana", "fec_inicio_SE", "N", "C52"]].copy()
S["post_RSVpreF"] = win.astype(int)
c52 = D.C52.to_numpy(float)
S22 = pd.read_csv(MAIN / "02_cumulative_impact/serie_semanal_obs_cf.csv", **RT).iloc[i0:].reset_index(drop=True)
assert (S22.anio.to_numpy() == S.anio.to_numpy()).all() and (S22.semana.to_numpy() == S.semana.to_numpy()).all()
for d in DES:
    s = SER[("C52", d)]
    assert np.allclose(S22[f"{d}_obs"].to_numpy(float), s["obs"])
    for k, nm in (
        ("obs", "obs"),
        ("fit", "ajustado_C52"),
        ("cf", "cf_C52"),
        ("lo", "cf_C52_p2.5"),
        ("hi", "cf_C52_p97.5"),
    ):
        S[f"{d}_{nm}"] = s[k]
        S[f"{d}_{nm}_x1000_menores1a"] = 1000 * s[k] / c52
    S[f"{d}_cf_modeloP_completo_x1000_menores1a"] = 1000 * S22[f"{d}_cf"].to_numpy(float) / c52
S.to_csv(AQUI / "serie_semanal_tasa_cohorte.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
print("outputs written to:", AQUI)
