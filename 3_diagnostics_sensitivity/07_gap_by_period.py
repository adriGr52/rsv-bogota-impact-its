"""Gap between observed and counterfactual by calendar month and by stretch of the post-intervention period.

What it does
    Splits the 52 post-intervention weeks into calendar months (each week goes to the month of its Wednesday) and
    into four stretches. For each period and each of three outcomes in infants under 1 year it computes, for model
    P: observed, counterfactual, averted events and gap with two intervals (coefficient draws read from the first
    block; moving-block bootstrap of the residuals, regenerated here and saved); the share of all averted events;
    the observed-to-fitted ratio in the same period of the pre-intervention years and the gap calibrated by it; the
    gap of a placebo model (pre-intervention weeks, cut-points one year earlier, refitted here) and the error of
    the out-of-sample forecast in the same period one year earlier; and the same quantities for model P with a
    year-end indicator (weeks 51 to 2).

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Counterfactual: the four intervention terms set to
    zero. Bootstrap: circular moving blocks of 8 weeks of the Pearson residuals, NREP = 2000 replicates, model
    refitted in each one, generator with seed SEED = 20260604 (order hospitalization, intensive care, outpatient).
    Year-end model: Newey-West covariance with 5 lags and N_BOOT = 1000 multivariate normal draws from a second
    generator with seed SEED. Intervals: percentiles 2.5 and 97.5.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a.

Files read
    <out>/1_main_model/02_cumulative_impact/: serie_semanal_obs_cf.csv, extracciones_{outcome}.csv.
    <out>/2_controls_placebo_forecast/05_out_of_sample_forecast/serie_semanal_pronostico_2025.csv.

Files written (in <out>/3_diagnostics_sensitivity/07_gap_by_period/)
    replicas_bootstrap_bloques8_{outcome}.csv, brecha_por_periodo.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Gap between observed and counterfactual by calendar month and by stretch."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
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
NREP = 2000
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
n = len(T)
T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
mie = T.fecha + pd.Timedelta(days=3)
T["mes"] = mie.dt.month
T["anio_mes"] = mie.dt.year
print("table:", f.name, "| rows", n)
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
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
X = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
Xc = X.copy()
for z in ZERO:
    Xc[:, names.index(z)] = 0
off = T.log_nv.to_numpy(float)
a, s, mes, am = T.anio.to_numpy(), T.semana.to_numpy(), T.mes.to_numpy(), T.anio_mes.to_numpy()
post = (T.pre_post_RSVpreF == 1).to_numpy()
pre = ~post
q = lambda v: np.quantile(v, [0.025, 0.975])
MES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
MES_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
se_rango = lambda y, i, j: (a == y) & (s >= i) & (s <= j)
# ---------- periods: target (main window), references (earlier years, pre-intervention weeks only) and the same period one year earlier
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


def ajustar(y, Xm=X):
    mu = sm.GLM(y, Xm, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0
    return sm.GLM(y, Xm, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(), alpha


# ---------- saved inputs
S22 = pd.read_csv(MAIN / "02_cumulative_impact/serie_semanal_obs_cf.csv", **RT)
P35 = pd.read_csv(CTRL / "05_out_of_sample_forecast/serie_semanal_pronostico_2025.csv", **RT).query("serie == 'P'")
# placebo model (P): the pre-intervention weeks with cut-points at weeks 47/2024 and 9/2025, refitted only to obtain its weekly counterfactual
Tp = T[pre].reset_index(drop=True)
tp = np.arange(float(len(Tp)))
gq = lambda c: ((Tp.anio > c[0]) | ((Tp.anio == c[0]) & (Tp.semana >= c[1]))).to_numpy()
x1, x2 = gq((2024, 47)).astype(float), gq((2025, 9)).astype(float)
XP = np.column_stack(
    [
        np.ones(len(Tp)),
        tp,
        x1,
        np.maximum(0, tp - tp[x1 == 1].min()),
        x2,
        np.maximum(0, tp - tp[x2 == 1].min()),
        np.sin(2 * np.pi * tp / 52),
        np.cos(2 * np.pi * tp / 52),
        np.sin(2 * np.pi * tp / 26),
        np.cos(2 * np.pi * tp / 26),
    ]
)
XPc = XP.copy()
XPc[:, 2:6] = 0
offp = Tp.log_nv.to_numpy(float)
# ---------- model P with a year-end indicator
fin = ((s >= 51) | (s <= 2)).astype(float)
XF = np.column_stack([X, fin])
XFc = np.column_stack([Xc, fin])
filas = []
rngb = np.random.default_rng(SEED)
rngf = np.random.default_rng(SEED)
L = 8
nb_ = int(np.ceil(n / L))
for d in DES:
    y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
    cf = S22[f"{d}_cf"].to_numpy(float)
    fit = S22[f"{d}_ajustado"].to_numpy(float)
    assert (S22[f"{d}_obs"].to_numpy(float) == y).all()
    bb = pd.read_csv(MAIN / f"02_cumulative_impact/extracciones_{d}.csv", index_col=0, **RT).to_numpy(float)
    cb = np.exp(Xc @ bb.T + off[:, None]).T  # I1
    # circular moving-block bootstrap of the Pearson residuals (blocks of 8 weeks)
    m, alpha = ajustar(y)
    rp = np.asarray(m.resid_pearson)
    mu = np.asarray(m.fittedvalues)
    sd = np.sqrt(mu + alpha * mu**2)
    ini = rngb.integers(0, n, size=(NREP, nb_))
    idx = ((ini[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(NREP, nb_ * L)[:, :n]
    ys = np.rint(np.maximum(0, mu[None, :] + rp[idx] * sd[None, :]))
    BB = np.empty((NREP, len(names)))
    for r in range(NREP):
        BB[r] = np.asarray(ajustar(ys[r])[0].params)
    pd.DataFrame(BB, columns=names).rename_axis("replica").to_csv(
        AQUI / f"replicas_bootstrap_bloques8_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
    )
    cbb = np.exp(Xc @ BB.T + off[:, None]).T
    # model with the year-end indicator
    mF = ajustar(y, XF)[0]
    bF = np.asarray(mF.params)
    cfF = np.exp(XFc @ bF + off)
    bbF = rngf.multivariate_normal(bF, np.asarray(cov_hac(mF, nlags=5)), size=N_BOOT)
    cbF = np.exp(XFc @ bbF.T + off[:, None]).T
    # placebo model and out-of-sample forecast
    yp = y[pre]
    mup = sm.GLM(yp, XP, family=sm.families.Poisson(), offset=offp).fit().mu
    alp = np.sum((yp - mup) ** 2 - yp) / np.sum(mup**2)
    bp = np.asarray(sm.GLM(yp, XP, family=sm.families.NegativeBinomial(alpha=alp), offset=offp).fit().params)
    cfp = np.full(n, np.nan)
    cfp[pre] = np.exp(XPc @ bp + offp)
    p35 = P35[P35.desenlace == d].merge(T[["anio", "semana"]].reset_index(), on=["anio", "semana"])
    pr = np.full(n, np.nan)
    pr[p35["index"].to_numpy()] = p35.pronosticado.to_numpy(float)
    assert (p35.observado.to_numpy(float) == y[p35["index"].to_numpy()]).all()
    Etot, EtotF = cf[post].sum() - y[post].sum(), cfF[post].sum() - y[post].sum()
    for p in PER:
        mk = p["obj"]
        O, C_ = y[mk].sum(), cf[mk].sum()
        e1 = cb[:, mk].sum(axis=1) - O
        g1 = 100 * (1 - O / cb[:, mk].sum(axis=1))
        Ob = ys[:, mk].sum(axis=1)
        Cb = cbb[:, mk].sum(axis=1)
        e5 = Cb - Ob
        g5 = 100 * (1 - Ob / Cb)
        ra = {k: float(y[m_].sum() / fit[m_].sum()) for k, m_ in p["refs"].items() if m_.sum()}
        rv = np.array(list(ra.values()))
        r26 = O / C_
        pm = p["pla"]
        CF_ = cfF[mk].sum()
        eF = cbF[:, mk].sum(axis=1) - O
        gF = 100 * (1 - O / cbF[:, mk].sum(axis=1))
        fila = dict(
            desenlace=d,
            periodo=p["clave"],
            tipo=p["tipo"],
            periodo_es=p["es"],
            periodo_en=p["en"],
            parcial=p["parcial"],
            n_semanas=int(mk.sum()),
            observado=float(O),
            contrafactual=float(C_),
            evitados=float(C_ - O),
            evitados_I1_inf=q(e1)[0],
            evitados_I1_sup=q(e1)[1],
            evitados_boot_inf=q(e5)[0],
            evitados_boot_sup=q(e5)[1],
            brecha_pct=float(100 * (1 - r26)),
            brecha_I1_inf=q(g1)[0],
            brecha_I1_sup=q(g1)[1],
            brecha_boot_inf=q(g5)[0],
            brecha_boot_sup=q(g5)[1],
            evitados_boot_obsfijo_inf=q(Cb - O)[0],
            evitados_boot_obsfijo_sup=q(Cb - O)[1],
            brecha_boot_obsfijo_inf=q(100 * (1 - O / Cb))[0],
            brecha_boot_obsfijo_sup=q(100 * (1 - O / Cb))[1],
            brecha_ajustado_vs_cf_pct=float(100 * (1 - fit[mk].sum() / C_)),
            proporcion_del_total_evitado_pct=float(100 * (C_ - O) / Etot),
            razon_obs_cf_2026=float(r26),
            ref_razon_obs_ajustado_min=float(rv.min()),
            ref_razon_obs_ajustado_max=float(rv.max()),
            ref_razon_obs_ajustado_media=float(rv.mean()),
            ref_n_anios=len(rv),
            ref_detalle="; ".join(f"{k}: {v:.3f}" for k, v in ra.items()),
            ref_semanas="; ".join(f"{k}: {int(m_.sum())}" for k, m_ in p["refs"].items()),
            razon_2026_fuera_del_rango=bool(r26 < rv.min() or r26 > rv.max()),
            brecha_calibrada_pct=float(100 * (1 - r26 / rv.mean())),
            brecha_minima_frente_al_peor_anio_pct=float(100 * (1 - r26 / rv.min())),
            placebo_brecha_pct=float(100 * (1 - y[pm].sum() / cfp[pm].sum())),
            pronostico_error_pct=float(100 * (y[pm].sum() / pr[pm].sum() - 1)),
            placebo_semanas=int(pm.sum()),
            finanio_contrafactual=float(CF_),
            finanio_evitados=float(CF_ - O),
            finanio_evitados_inf=q(eF)[0],
            finanio_evitados_sup=q(eF)[1],
            finanio_brecha_pct=float(100 * (1 - O / CF_)),
            finanio_brecha_inf=q(gF)[0],
            finanio_brecha_sup=q(gF)[1],
            finanio_proporcion_del_total_pct=float(100 * (CF_ - O) / EtotF),
            finanio_cambio_brecha_pp=float(100 * (1 - O / CF_) - 100 * (1 - r26)),
        )
        assert not np.isnan(fila["placebo_brecha_pct"]) and not np.isnan(fila["pronostico_error_pct"])
        filas.append(fila)
F = pd.DataFrame(filas)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
F.to_csv(AQUI / "brecha_por_periodo.csv", **Wk)
print("outputs written to:", AQUI)
