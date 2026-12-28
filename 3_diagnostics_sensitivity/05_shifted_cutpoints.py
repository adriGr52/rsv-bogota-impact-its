"""Shifted cut-points: model P refitted changing only the weeks at which the two interventions start.

What it does
    Locates four programme dates in the calendar of the table. Fits four models that differ only in the cut-points:
    P (weeks 47/2025 and 9/2026), R49 (49/2025 and 9/2026), R52 (52/2025 and 9/2026) and R49N8 (49/2025 and
    8/2026), for three weekly outcomes in infants under 1 year and two covariance estimators. For each one: the
    relative reduction against the observed and against the fitted values in two periods (the fixed main period and
    the period from the first cut-point of the model), coefficients and net trends, and a placebo with the
    pre-intervention weeks and the cut-points one year earlier. A comparison table adds four specifications read
    from the sensitivity table.

Method and parameters
    Design rebuilt from the week index (trend, step and slope terms, Fourier terms of 52 and 26 weeks).
    Dispersion (alpha): moment estimator from a Poisson fit. Covariances: Newey-West with 5 lags, and AR(1)
    prewhitening of the scores followed by Newey-West with 5 lags; 95% intervals with 1.96.
    Counterfactual: the four intervention terms set to zero.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; a new generator
    with seed SEED = 20260604 for each model and covariance, order hospitalization, intensive care, outpatient.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, log_nv, pre_post_RSVpreF, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    <out>/3_diagnostics_sensitivity/04_sensitivity_table/sensibilidad_completa.csv.

Files written (in <out>/3_diagnostics_sensitivity/05_shifted_cutpoints/)
    fechas_de_corte.csv, impacto_por_corte.csv, coeficientes_y_tendencias_por_corte.csv, placebo_por_corte.csv,
    comparacion_cortes.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
from datetime import date
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import _get_sandwich_arrays, S_hac_simple, weights_bartlett
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Shifted cut-points: model P refitted changing only the cut-point weeks.")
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
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
print("table:", f.name, "| rows", len(T))
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
q = lambda v: np.quantile(v, [0.025, 0.975])
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
NOMC = {
    "pre_post_RSVpreF": "RSVpreF nivel",
    "t_postRSVpreF": "RSVpreF tendencia (por semana)",
    "pre_post_Nirsevimab": "nirsevimab nivel",
    "t_postNirsevimab": "nirsevimab tendencia (por semana)",
}
# ---------- 1. programme dates located in the calendar of the table
FE = [
    ("primera dosis de RSVpreF", date(2025, 11, 21), (2025, 47)),
    ("primer nacimiento posible con 14 días o más desde la vacunación materna", date(2025, 12, 5), (2025, 49)),
    ("cinco semanas después de la primera dosis de RSVpreF", date(2025, 12, 26), (2025, 52)),
    ("primera dosis de nirsevimab", date(2026, 2, 24), (2026, 8)),
]
fc = []
for nom, d_, esp in FE:
    i = np.where((T.fecha <= pd.Timestamp(d_)) & (pd.Timestamp(d_) <= T.fecha + pd.Timedelta(days=6)))[0]
    assert len(i) == 1, f"the date {d_} does not fall in exactly one week of the table"
    r = T.iloc[i[0]]
    fc.append(
        dict(
            hito=nom,
            fecha=str(d_),
            dia_semana=["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"][d_.weekday()],
            anio_epi=int(r.anio),
            semana_epi=int(r.semana),
            inicio_SE=str(r.fecha.date()),
            fin_SE=str((r.fecha + pd.Timedelta(days=6)).date()),
            semana_esperada=f"SE {esp[1]}/{esp[0]}",
            coincide=bool((int(r.anio), int(r.semana)) == esp),
            indice_tiempo=int(r.tiempo_centrado),
        )
    )
r9 = T[(T.anio == 2026) & (T.semana == 9)].iloc[0]
fc.append(
    dict(
        hito="corte de nirsevimab en el modelo (SE 9/2026)",
        fecha=str(r9.fecha.date()),
        dia_semana="domingo",
        anio_epi=2026,
        semana_epi=9,
        inicio_SE=str(r9.fecha.date()),
        fin_SE=str((r9.fecha + pd.Timedelta(days=6)).date()),
        semana_esperada="SE 9/2026",
        coincide=True,
        indice_tiempo=int(r9.tiempo_centrado),
    )
)
FC = pd.DataFrame(fc)
FC.to_csv(AQUI / "fechas_de_corte.csv", index=False, encoding="utf-8-sig")
assert FC.coincide.all(), "a date does not fall in the expected week"


# ---------- model functions
def geq(D, cut):
    a, s = D.anio.to_numpy(), D.semana.to_numpy()
    return (a > cut[0]) | ((a == cut[0]) & (s >= cut[1]))


def diseno(D, cuts):
    n = len(D)
    t = np.arange(n, dtype=float)
    x1 = geq(D, cuts[0]).astype(float)
    x2 = geq(D, cuts[1]).astype(float)
    c = {
        "tiempo_centrado": t,
        "pre_post_RSVpreF": x1,
        "t_postRSVpreF": np.maximum(0, t - t[x1 == 1].min()),
        "pre_post_Nirsevimab": x2,
        "t_postNirsevimab": np.maximum(0, t - t[x2 == 1].min()),
        "sin_52": np.sin(2 * np.pi * t / 52),
        "cos_52": np.cos(2 * np.pi * t / 52),
        "sin_26": np.sin(2 * np.pi * t / 26),
        "cos_26": np.cos(2 * np.pi * t / 26),
    }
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


COV = {
    "Newey-West 5 rezagos": lambda m: hac(m, 5),
    "preblanqueo AR(1) + Newey-West 5 rezagos": lambda m: hac(m, 5, prew=True),
}
TR = [
    ("antes del corte de RSVpreF: beta1", ["tiempo_centrado"]),
    ("entre los dos cortes: beta1 + beta3", ["tiempo_centrado", "t_postRSVpreF"]),
    ("desde el corte de nirsevimab: beta1 + beta3 + beta5", ["tiempo_centrado", "t_postRSVpreF", "t_postNirsevimab"]),
    ("cambio frente al previo desde el corte de nirsevimab: beta3 + beta5", ["t_postRSVpreF", "t_postNirsevimab"]),
]


def correr(D, cuts, ventanas):
    """One row per outcome, covariance and window; plus coefficients and net trends."""
    D = D.reset_index(drop=True)
    X, names = diseno(D, cuts)
    Xc = X.copy()
    for z in ZERO:
        Xc[:, names.index(z)] = 0
    off = D.log_nv.to_numpy(float)
    imp = []
    coe = []
    for cnom, cfn in COV.items():
        rng = np.random.default_rng(SEED)
        for d in DES:
            y = D[f"{PRE[d]}_lt1a"].to_numpy(float)
            mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
            alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
            assert alpha > 0
            m = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
            beta = np.asarray(m.params)
            vc = cfn(m)
            se = np.sqrt(np.diag(vc))
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            fit = np.exp(X @ beta + off)
            cf = np.exp(Xc @ beta + off)
            fb = np.exp(X @ bb.T + off[:, None]).T
            cb = np.exp(Xc @ bb.T + off[:, None]).T
            for vn, mk in ventanas(D).items():
                O, A_, C_ = y[mk].sum(), fit[mk].sum(), cf[mk].sum()
                r1 = 100 * (1 - O / cb[:, mk].sum(axis=1))
                r2 = 100 * (1 - fb[:, mk].sum(axis=1) / cb[:, mk].sum(axis=1))
                imp.append(
                    dict(
                        desenlace=d,
                        covarianza=cnom,
                        ventana=vn,
                        semanas_ventana=int(mk.sum()),
                        n=len(D),
                        alpha=alpha,
                        observado=float(O),
                        ajustado=float(A_),
                        contrafactual=float(C_),
                        RRR=float(100 * (1 - O / C_)),
                        RRR_ic_inf=q(r1)[0],
                        RRR_ic_sup=q(r1)[1],
                        RRR_modelada=float(100 * (1 - A_ / C_)),
                        RRR_modelada_ic_inf=q(r2)[0],
                        RRR_modelada_ic_sup=q(r2)[1],
                        AIC=float(m.aic),
                    )
                )
            for k in ZERO:
                i = names.index(k)
                b, e = float(beta[i]), float(se[i])
                coe.append(
                    dict(
                        desenlace=d,
                        covarianza=cnom,
                        tipo="coeficiente (%)",
                        termino=NOMC[k],
                        valor=100 * (np.exp(b) - 1),
                        ic_inf=100 * (np.exp(b - 1.96 * e) - 1),
                        ic_sup=100 * (np.exp(b + 1.96 * e) - 1),
                        p=float(2 * stats.norm.sf(abs(b / e))),
                    )
                )
            for nom, comb in TR:
                c = np.array([1.0 if kk in comb else 0.0 for kk in names])
                e_ = float(c @ beta)
                s_ = float(np.sqrt(c @ vc @ c))
                coe.append(
                    dict(
                        desenlace=d,
                        covarianza=cnom,
                        tipo="tendencia neta (% por semana)",
                        termino=nom,
                        valor=100 * (np.exp(e_) - 1),
                        ic_inf=100 * (np.exp(e_ - 1.96 * s_) - 1),
                        ic_sup=100 * (np.exp(e_ + 1.96 * s_) - 1),
                        p=float(2 * stats.norm.sf(abs(e_ / s_))),
                    )
                )
    return pd.DataFrame(imp), pd.DataFrame(coe)


MODS = {
    "P": ((2025, 47), (2026, 9)),
    "R49": ((2025, 49), (2026, 9)),
    "R52": ((2025, 52), (2026, 9)),
    "R49N8": ((2025, 49), (2026, 8)),
}
DESC = {
    "P": "RSVpreF SE 47/2025; nirsevimab SE 9/2026 (Modelo P)",
    "R49": "RSVpreF SE 49/2025; nirsevimab SE 9/2026",
    "R52": "RSVpreF SE 52/2025; nirsevimab SE 9/2026",
    "R49N8": "RSVpreF SE 49/2025; nirsevimab SE 8/2026",
}
IMP = []
COE = []
for mo, cuts in MODS.items():
    vent = lambda D, cuts=cuts: {
        "principal fija: SE 47/2025 a SE 45/2026": geq(D, (2025, 47)),
        "desde el corte de RSVpreF del modelo hasta SE 45/2026": geq(D, cuts[0]),
    }
    i_, c_ = correr(T, cuts, vent)
    IMP.append(i_.assign(modelo=mo, cortes=DESC[mo]))
    COE.append(c_.assign(modelo=mo, cortes=DESC[mo]))
IMP = pd.concat(IMP, ignore_index=True)
COE = pd.concat(COE, ignore_index=True)
S44 = pd.read_csv(BLOCK / "04_sensitivity_table/sensibilidad_completa.csv", **RT)
# ---------- 3. placebo of each model, with its cut-points one year earlier
P150 = T[T.pre_post_RSVpreF == 0]
PLA = []
for mo, cuts in MODS.items():
    cp = ((cuts[0][0] - 1, cuts[0][1]), (cuts[1][0] - 1, cuts[1][1]))
    vent = lambda D, cp=cp: {
        "placebo fija: SE 47/2024 a SE 46/2025": geq(D, (2024, 47)),
        "placebo desde el primer corte ficticio hasta SE 46/2025": geq(D, cp[0]),
    }
    i_, c_ = correr(P150, cp, vent)
    c_ = c_[(c_.tipo == "coeficiente (%)") & (c_.termino == "RSVpreF tendencia (por semana)")][
        ["desenlace", "covarianza", "valor", "p"]
    ].rename(columns={"valor": "tend_ficticia_1er_corte_pct", "p": "p_tend_ficticia"})
    PLA.append(
        i_.merge(c_, on=["desenlace", "covarianza"]).assign(
            modelo=mo, cortes_placebo=f"SE {cp[0][1]}/{cp[0][0]} y SE {cp[1][1]}/{cp[1][0]}"
        )
    )
PLA = pd.concat(PLA, ignore_index=True)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
IMP.to_csv(AQUI / "impacto_por_corte.csv", **Wk)
COE.to_csv(AQUI / "coeficientes_y_tendencias_por_corte.csv", **Wk)
PLA.to_csv(AQUI / "placebo_por_corte.csv", **Wk)
# ---------- 4. comparison of cut-points
cmp = []


def fila(etq, corte_rsv, corte_nir, d, r, pl=None, co=None, pw=None, des=None):
    cmp.append(
        dict(
            modelo=etq,
            corte_RSVpreF=corte_rsv,
            corte_nirsevimab=corte_nir,
            desenlace=d,
            RRR_ventana_fija=r.RRR,
            RRR_ic_inf=r.RRR_ic_inf,
            RRR_ic_sup=r.RRR_ic_sup,
            RRR_modelada=r.RRR_modelada,
            RRR_modelada_ic_inf=r.RRR_modelada_ic_inf,
            RRR_modelada_ic_sup=r.RRR_modelada_ic_sup,
            AIC=r.AIC,
            RRR_preblanqueo_ic_inf=(pw.RRR_ic_inf if pw is not None else np.nan),
            RRR_preblanqueo_ic_sup=(pw.RRR_ic_sup if pw is not None else np.nan),
            RRR_desde_el_corte=(des.RRR if des is not None else np.nan),
            RRR_desde_el_corte_ic_inf=(des.RRR_ic_inf if des is not None else np.nan),
            RRR_desde_el_corte_ic_sup=(des.RRR_ic_sup if des is not None else np.nan),
            semanas_desde_el_corte=(des.semanas_ventana if des is not None else np.nan),
            tend_RSVpreF_pct=co[0],
            p_tend_RSVpreF=co[1],
            nivel_RSVpreF_pct=co[2],
            p_nivel_RSVpreF=co[3],
            RRR_placebo=(pl.RRR if pl is not None else np.nan),
            placebo_ic_inf=(pl.RRR_ic_inf if pl is not None else np.nan),
            placebo_ic_sup=(pl.RRR_ic_sup if pl is not None else np.nan),
        )
    )


sel = lambda df, mo, cov, v: df[
    (df.modelo == mo) & df.covarianza.str.startswith(cov) & df.ventana.str.startswith(v)
].set_index("desenlace")
cv = lambda mo, d, t: COE[
    (COE.modelo == mo)
    & (COE.covarianza == "Newey-West 5 rezagos")
    & (COE.desenlace == d)
    & (COE.termino == t)
    & (COE.tipo == "coeficiente (%)")
].iloc[0]
for mo, cuts in MODS.items():
    for d in DES:
        t_, n_ = cv(mo, d, "RSVpreF tendencia (por semana)"), cv(mo, d, "RSVpreF nivel")
        fila(
            mo,
            f"SE {cuts[0][1]}/2025",
            f"SE {cuts[1][1]}/2026",
            d,
            sel(IMP, mo, "Newey", "principal").loc[d],
            sel(PLA, mo, "Newey", "placebo fija").loc[d],
            (t_.valor, t_.p, n_.valor, n_.p),
            sel(IMP, mo, "preblanqueo", "principal").loc[d],
            sel(IMP, mo, "Newey", "desde").loc[d],
        )
for cod, w in [("D1", 45), ("D2", 46), ("D3", 48), ("D4", 49)]:
    for _, r in S44[S44.codigo == cod].iterrows():
        fila(
            cod,
            f"SE {w}/2025",
            "SE 9/2026",
            r.desenlace,
            r,
            co=(r.tend_RSVpreF_pct, r.p_tend_RSVpreF, r.nivel_RSVpreF_pct, r.p_nivel_RSVpreF),
        )
CMP = pd.DataFrame(cmp)
CMP.to_csv(AQUI / "comparacion_cortes.csv", **Wk)
print("outputs written to:", AQUI)
