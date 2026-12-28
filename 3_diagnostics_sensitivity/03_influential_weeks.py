"""Influential weeks: influence measures, leave-one-week-out refits and exclusion of blocks of weeks.

What it does
    For model P (offset log of live births) and model Kc (no offset, log of the 2-to-4-year count as a covariate),
    three weekly outcomes in infants under 1 year: (1) Cook's distance, leverage and DFBETAS of the four
    intervention terms for every week, and the ten weeks with the largest Cook's distance; (2) the model refitted
    without each week in turn (alpha re-estimated in every refit), with the cumulative relative reduction and the
    intervention coefficients; (3) the model refitted without each of five blocks of weeks, with the relative
    reduction and its interval. For two of the blocks the excluded weeks are also left out of the impact period.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC), NLAGS = 5 lags, which
    treats as contiguous the weeks on both sides of an excluded week or block; 95% intervals with 1.96.
    Counterfactual: the four intervention terms set to zero.
    Simulation intervals (blocks): percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; a new
    generator with seed SEED = 20260604 for each model and block, order hospitalization, intensive care, outpatient.
    Threshold for Cook's distance: 4 / n.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read
    Only the analysis table.

Files written (in <out>/3_diagnostics_sensitivity/03_influential_weeks/)
    influencia_semanal.csv, top10_cook.csv, excluir_una_semana.csv, excluir_una_semana_resumen.csv,
    excluir_bloques.csv.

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
        description="Influential weeks: influence measures, leave-one-week-out refits and exclusion of blocks."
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
NOMC = {
    "pre_post_RSVpreF": "RSVpreF nivel",
    "t_postRSVpreF": "RSVpreF tendencia",
    "pre_post_Nirsevimab": "nirsevimab nivel",
    "t_postNirsevimab": "nirsevimab tendencia",
}
X0 = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
a, s = T.anio.to_numpy(), T.semana.to_numpy()
post = (T.pre_post_RSVpreF == 1).to_numpy()
SE_ = [f"SE {int(w)}/{int(y)}" for w, y in zip(s, a)]
MOD = {"P": "Modelo P (offset nacidos vivos)", "Kc": "Modelo Kc (2 a 4 años como covariable)"}
q = lambda v: np.quantile(v, [0.025, 0.975])


def comp(mo, d):
    y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
    if mo == "P":
        return y, X0, T.log_nv.to_numpy(float)
    return y, np.column_stack([X0, np.log(T[f"{PRE[d]}_2a4a"].to_numpy(float))]), np.zeros(n)


def cf_de(X):
    Xc = X.copy()
    for z in ZERO:
        Xc[:, names.index(z)] = 0
    return Xc


def ajustar(y, X, off, mk):
    mu = sm.GLM(y[mk], X[mk], family=sm.families.Poisson(), offset=off[mk]).fit().mu
    alpha = np.sum((y[mk] - mu) ** 2 - y[mk]) / np.sum(mu**2)
    assert alpha > 0
    return sm.GLM(y[mk], X[mk], family=sm.families.NegativeBinomial(alpha=alpha), offset=off[mk]).fit(), alpha


todo = np.ones(n, bool)
INF = []
TOP = []
L1 = []
BASE = {}
# ---------- 1 and 2: influence measures and leave-one-week-out refits
for mo in MOD:
    for d in DES:
        y, X, off = comp(mo, d)
        Xc = cf_de(X)
        m, alpha = ajustar(y, X, off, todo)
        beta = np.asarray(m.params)
        infl = m.get_influence()
        cook = np.asarray(infl.cooks_distance[0])
        h = np.asarray(infl.hat_matrix_diag)
        dfb = np.asarray(infl.dfbetas)
        rrr0 = 100 * (1 - y[post].sum() / np.exp(Xc @ beta + off)[post].sum())
        BASE[(mo, d)] = dict(RRR=rrr0, alpha=alpha, **{k: 100 * (np.exp(beta[names.index(k)]) - 1) for k in ZERO})
        umb = 4 / n
        for i in range(n):
            INF.append(
                dict(
                    modelo=mo,
                    desenlace=d,
                    anio=int(a[i]),
                    semana=int(s[i]),
                    fec_inicio_SE=T.fec_inicio_SE[i],
                    periodo="posterior" if post[i] else "previo",
                    observado=y[i],
                    ajustado=float(m.fittedvalues[i]),
                    residuo_pearson=float(m.resid_pearson[i]),
                    cook=cook[i],
                    apalancamiento=h[i],
                    supera_4_sobre_n=bool(cook[i] > umb),
                    **{f"dfbetas|{k}": dfb[i, names.index(k)] for k in ZERO},
                )
            )
        for r_, i in enumerate(np.argsort(-cook)[:10], 1):
            TOP.append(
                dict(
                    modelo=mo,
                    desenlace=d,
                    orden=r_,
                    semana=SE_[i],
                    periodo="posterior" if post[i] else "previo",
                    cook=cook[i],
                    apalancamiento=h[i],
                    residuo_pearson=float(m.resid_pearson[i]),
                    observado=y[i],
                    ajustado=float(m.fittedvalues[i]),
                    **{f"dfbetas {NOMC[k]}": dfb[i, names.index(k)] for k in ZERO},
                )
            )
        for i in range(n):
            mk = todo.copy()
            mk[i] = False
            mi, ai = ajustar(y, X, off, mk)
            bi = np.asarray(mi.params)
            L1.append(
                dict(
                    modelo=mo,
                    desenlace=d,
                    anio=int(a[i]),
                    semana=int(s[i]),
                    etiqueta=SE_[i],
                    fec_inicio_SE=T.fec_inicio_SE[i],
                    periodo="posterior" if post[i] else "previo",
                    alpha=ai,
                    RRR=100 * (1 - y[post].sum() / np.exp(Xc @ bi + off)[post].sum()),
                    **{f"pct|{k}": 100 * (np.exp(bi[names.index(k)]) - 1) for k in ZERO},
                )
            )
INF = pd.DataFrame(INF)
TOP = pd.DataFrame(TOP)
L1 = pd.DataFrame(L1)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
INF.to_csv(AQUI / "influencia_semanal.csv", **Wk)
TOP.to_csv(AQUI / "top10_cook.csv", **Wk)
L1.to_csv(AQUI / "excluir_una_semana.csv", **Wk)
rs = []
for (mo, d), g in L1.groupby(["modelo", "desenlace"], sort=False):
    b = BASE[(mo, d)]
    fila = dict(
        modelo=mo,
        desenlace=d,
        RRR_base=b["RRR"],
        RRR_min=g.RRR.min(),
        semana_RRR_min=g.etiqueta[g.RRR.idxmin()],
        RRR_max=g.RRR.max(),
        semana_RRR_max=g.etiqueta[g.RRR.idxmax()],
        rango_RRR_pp=g.RRR.max() - g.RRR.min(),
    )
    top5 = g.assign(dif=(g.RRR - b["RRR"])).reindex((g.RRR - b["RRR"]).abs().sort_values(ascending=False).index).head(5)
    fila["5 semanas que más mueven la RRR"] = "; ".join(f"{e} ({v:+.2f})" for e, v in zip(top5.etiqueta, top5.dif))
    for k in ZERO:
        c = f"pct|{k}"
        fila[f"{NOMC[k]}: base"] = b[k]
        fila[f"{NOMC[k]}: mín"] = g[c].min()
        fila[f"{NOMC[k]}: máx"] = g[c].max()
        fila[f"{NOMC[k]}: semana mín"] = g.etiqueta[g[c].idxmin()]
        fila[f"{NOMC[k]}: semana máx"] = g.etiqueta[g[c].idxmax()]
    rs.append(fila)
RS = pd.DataFrame(rs)
RS.to_csv(AQUI / "excluir_una_semana_resumen.csv", **Wk)
# ---------- 3: exclusion of blocks of weeks
fin = (s >= 51) | (s <= 2)
BLQ = [
    ("a", "SE 48 a 50 de 2023", (a == 2023) & (s >= 48) & (s <= 50), False),
    ("b", "SE 51 a SE 2 de todos los años", fin, False),
    ("c", "SE 7 y 8 de 2026", (a == 2026) & ((s == 7) | (s == 8)), False),
    ("d", "SE 1 a 8 de 2026 (fuera del ajuste y de la ventana)", (a == 2026) & (s <= 8), True),
    ("e", "SE 41 a 45 de 2026 (fuera del ajuste y de la ventana)", (a == 2026) & (s >= 41), True),
]
B = []
for mo in MOD:
    for cod, nom, ex, fuera in [("0", "sin exclusión", np.zeros(n, bool), False)] + BLQ:
        rng = np.random.default_rng(SEED)
        mk = ~ex
        win = post & ~ex if fuera else post
        for d in DES:
            y, X, off = comp(mo, d)
            Xc = cf_de(X)
            m, alpha = ajustar(y, X, off, mk)
            beta = np.asarray(m.params)
            vc = np.asarray(cov_hac(m, nlags=NLAGS))
            se = np.sqrt(np.diag(vc))
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            C_ = np.exp(Xc @ beta + off)[win].sum()
            Cb = np.exp(Xc @ bb.T + off[:, None]).T[:, win].sum(axis=1)
            O = y[win].sum()
            rr = 100 * (1 - O / Cb)
            r = dict(
                modelo=mo,
                bloque=cod,
                exclusion=nom,
                desenlace=d,
                n_ajuste=int(mk.sum()),
                semanas_excluidas=int(ex.sum()),
                semanas_ventana=int(win.sum()),
                alpha=alpha,
                observado=float(O),
                contrafactual=float(C_),
                RRR=100 * (1 - O / C_),
                RRR_ic_inf=q(rr)[0],
                RRR_ic_sup=q(rr)[1],
            )
            for k in ZERO:
                i = names.index(k)
                r[f"pct|{k}"] = 100 * (np.exp(beta[i]) - 1)
                r[f"lo|{k}"] = 100 * (np.exp(beta[i] - 1.96 * se[i]) - 1)
                r[f"hi|{k}"] = 100 * (np.exp(beta[i] + 1.96 * se[i]) - 1)
                r[f"p|{k}"] = float(2 * stats.norm.sf(abs(beta[i] / se[i])))
            B.append(r)
B = pd.DataFrame(B)
b0 = B[B.bloque == "0"].set_index(["modelo", "desenlace"]).RRR
B["dif_RRR_vs_sin_exclusion_pp"] = B.RRR - [b0[(m_, d_)] for m_, d_ in zip(B.modelo, B.desenlace)]
B.to_csv(AQUI / "excluir_bloques.csv", **Wk)
print("outputs written to:", AQUI)
