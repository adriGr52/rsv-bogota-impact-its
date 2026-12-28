"""Crude events, rates and rate ratios by year, epidemiological weeks 1 to 45 of 2023 to 2026, infants under 1 year.

What it does
    No new model is fitted. (1) Events, live births and rate per 1,000 live births by year for three outcomes.
    (2) Rate ratio of 2026 versus 2025, 2024, 2023 and 2023-2025 pooled, with three intervals. (3) Crude reduction
    next to the model-based relative reduction for weeks 1 to 45 of 2026 saved by script 02. (4) Counts of deaths by
    year. (5) Totals of 2025. (6) Counts by year in two other age groups (1 year, 2 to 4 years), without inference.

Method and parameters
    Interval (a): Poisson log-Wald, standard error sqrt(1/E1 + 1/E0).
    Interval (b): negative binomial variance, Var(Y_t) = mu_t + alpha * mu_t^2 with mu_t the observed weekly count
    and alpha the dispersion of Model P saved by script 01; weeks treated as independent.
    Interval (c): moving-block bootstrap paired by calendar week (the same resampled weeks for both years), NREP =
    2000 replicates, seed SEED = 20260604, block length 4 weeks and, as a sensitivity analysis, 8 weeks; one generator,
    first the indices for blocks of 4 and then for blocks of 8, the same indices for all outcomes and comparisons;
    percentiles 2.5 and 97.5; p = 2 * min(P(RR >= 1), P(RR <= 1)) with the (+1)/(B+1) correction.
    All intervals use 1.96 where a normal quantile is needed.

Columns of the analysis table that are used
    anio, semana, nv_semanales, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a, muertes_591_lt1a, hosp_general_1a,
    uci_1a, consulta_ext_1a, hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read from <out>/1_main_model/
    01_model_p_coefficients/coeficientes_modeloP.csv (dispersion), 02_cumulative_impact/impacto_acumulado.csv.

Files written (in <out>/1_main_model/07_crude_rates/)
    tasas_crudas_completa.csv, conciliacion_crudo_modelo.csv, muertes_591_SE1_45.csv, totales_2025.csv,
    auxiliar_otros_grupos_SE1_45.csv, tasas_crudas_formateada.csv (formatted table).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Crude events, rates and rate ratios by year, weeks 1 to 45.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
SEED = 20260604
NREP = 2000
SE_FIN = 45
f = Path(ARGS.data)
T = pd.read_csv(f, **RT)
print("table:", f.name, "| rows", len(T))
OC = {"hospitalizacion": "hosp_general_lt1a", "uci": "uci_lt1a", "consulta": "consulta_ext_lt1a"}
ANIOS = [2023, 2024, 2025, 2026]
W = T[T.semana <= SE_FIN]
assert (W.groupby("anio").size() == SE_FIN).all()
Y = {
    d: W.pivot(index="semana", columns="anio", values=c).loc[range(1, SE_FIN + 1), ANIOS].to_numpy(float)
    for d, c in OC.items()
}
NV = W.pivot(index="semana", columns="anio", values="nv_semanales").loc[range(1, SE_FIN + 1), ANIOS].to_numpy(float)
ALPHA = (
    pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
    .drop_duplicates("desenlace")
    .set_index("desenlace")
    .alpha.to_dict()
)
# ---------- 1. events, live births and rates
t1 = []
for d in OC:
    for j, y in enumerate(ANIOS):
        ev = Y[d][:, j].sum()
        nv = NV[:, j].sum()
        t1.append(dict(desenlace=d, anio=y, eventos=ev, nacidos_vivos=nv, tasa_x1000nv=1000 * ev / nv))
T1 = pd.DataFrame(t1)
# ---------- 2. rate ratios with three intervals
rng = np.random.default_rng(SEED)


def indices(L):
    """Moving blocks: starts 0..45-L are drawn with replacement and blocks of L consecutive weeks are concatenated until 45 weeks are completed."""
    nb = int(np.ceil(SE_FIN / L))
    ini = rng.integers(0, SE_FIN - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :SE_FIN]


# one generator: first blocks of 4, then blocks of 8; the same indices for all outcomes and comparisons
IDX = {4: indices(4), 8: indices(8)}
COMP = [("2025", [2]), ("2024", [1]), ("2023", [0]), ("2023-2025 agrupados", [0, 1, 2])]
rr = []
for d in OC:
    y = Y[d]
    a = ALPHA[d]
    for nom, cols in COMP:
        y1, n1 = y[:, 3], NV[:, 3]
        y0, n0 = y[:, cols], NV[:, cols]
        E1, N1, E0, N0 = y1.sum(), n1.sum(), y0.sum(), n0.sum()
        R = (E1 / N1) / (E0 / N0)
        lr = np.log(R)
        base = dict(
            desenlace=d,
            comparacion=f"2026 frente a {nom}",
            eventos_2026=E1,
            nv_2026=N1,
            eventos_comparador=E0,
            nv_comparador=N0,
            tasa_2026=1000 * E1 / N1,
            tasa_comparador=1000 * E0 / N0,
            razon_tasas=R,
            reduccion_cruda_pct=100 * (1 - R),
        )

        def fila(met, lo, hi, p, se=np.nan, extra=""):
            rr.append({**base, "metodo": met, "ic_inf": lo, "ic_sup": hi, "p": p, "ee_log": se, "nota": extra})

        sa = np.sqrt(1 / E1 + 1 / E0)
        fila(
            "a) Poisson log-Wald",
            np.exp(lr - 1.96 * sa),
            np.exp(lr + 1.96 * sa),
            float(2 * stats.norm.sf(abs(lr / sa))),
            sa,
        )
        v1 = (y1 + a * y1**2).sum()
        v0 = (y0 + a * y0**2).sum()
        sb = np.sqrt(v1 / E1**2 + v0 / E0**2)
        fila(
            "b) varianza binomial negativa",
            np.exp(lr - 1.96 * sb),
            np.exp(lr + 1.96 * sb),
            float(2 * stats.norm.sf(abs(lr / sb))),
            sb,
            f"Var(Y_t) = mu_t + alpha·mu_t² con mu_t = conteo observado de la semana; alpha {a!r} (Modelo P); semanas independientes",
        )
        for L in (4, 8):
            ix = IDX[L]
            b1 = y1[ix].sum(axis=1) / n1[ix].sum(axis=1)
            b0 = y0[ix].sum(axis=(1, 2)) / n0[ix].sum(axis=(1, 2))
            rb = b1 / b0
            lo, hi = np.quantile(rb, [0.025, 0.975])
            p = min(1.0, 2 * min((np.sum(rb >= 1) + 1) / (NREP + 1), (np.sum(rb <= 1) + 1) / (NREP + 1)))
            fila(
                f"c) bootstrap por bloques móviles pareado, bloques de {L} semanas"
                + ("" if L == 4 else " (sensibilidad)"),
                lo,
                hi,
                p,
                float(np.std(np.log(rb), ddof=1)),
                f"{NREP} réplicas; semilla {SEED}; percentiles 2.5 y 97.5; p = 2·min(P*(RR>=1), P*(RR<=1)) con corrección (+1)/(B+1); mínimo posible {2 / (NREP + 1):.5f}; réplicas con RR >= 1: {int(np.sum(rb >= 1))}",
            )
RR = pd.DataFrame(rr)
pd.concat([T1.assign(bloque="1 tasas por año"), RR.assign(bloque="2 razones de tasas")]).to_csv(
    AQUI / "tasas_crudas_completa.csv", index=False, float_format="%.17g", encoding="utf-8-sig"
)
# ---------- 3. crude reduction next to the model-based reduction (weeks 1 to 45 of 2026, period b of script 02)
I22 = pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT)
I22 = I22[I22.ventana == "b"].set_index("desenlace")
con = []
for d in OC:
    r = RR[
        (RR.desenlace == d) & (RR.comparacion == "2026 frente a 2025") & RR.metodo.str.contains("bloques de 4")
    ].iloc[0]
    rp = RR[
        (RR.desenlace == d)
        & (RR.comparacion == "2026 frente a 2023-2025 agrupados")
        & RR.metodo.str.contains("bloques de 4")
    ].iloc[0]
    b = I22.loc[d]
    con.append(
        dict(
            desenlace=d,
            reduccion_cruda_2026_vs_2025_pct=r.reduccion_cruda_pct,
            cruda_ic_inf=100 * (1 - r.ic_sup),
            cruda_ic_sup=100 * (1 - r.ic_inf),
            comparador_cruda="tasa observada de 2025, SE 1 a 45 (por 1000 nacidos vivos)",
            reduccion_cruda_2026_vs_2023_2025_pct=rp.reduccion_cruda_pct,
            cruda_agrupada_ic_inf=100 * (1 - rp.ic_sup),
            cruda_agrupada_ic_sup=100 * (1 - rp.ic_inf),
            RRR_modelo_ventana_b_pct=b.RRR,
            RRR_ic_inf=b.RRR_ic_inf,
            RRR_ic_sup=b.RRR_ic_sup,
            comparador_modelo="contrafactual del Modelo P para SE 1 a 45 de 2026 (tendencia y estacionalidad de toda la serie, nacidos vivos de 2026)",
            diferencia_cruda_menos_modelo_pp=r.reduccion_cruda_pct - b.RRR,
            eventos_2026=r.eventos_2026,
            esperados_con_tasa_2025=r.tasa_comparador / 1000 * r.nv_2026,
            contrafactual_modelo=b.contrafactual,
        )
    )
CON = pd.DataFrame(con)
CON.to_csv(AQUI / "conciliacion_crudo_modelo.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- 4. deaths (counts only)
M = (
    W.groupby("anio")
    .agg(muertes_591_lt1a=("muertes_591_lt1a", "sum"), nacidos_vivos=("nv_semanales", "sum"))
    .reset_index()
)
M["comparable"] = np.where(M.anio == 2023, "no comparable", "sí")
M.to_csv(AQUI / "muertes_591_SE1_45.csv", index=False, encoding="utf-8-sig")
# ---------- 5. totals of 2025
x = T[T.anio == 2025]
intro = [
    dict(desenlace=d, anio_completo_53_semanas=int(x[c].sum()), SE_1_a_45=int(x[x.semana <= 45][c].sum()))
    for d, c in OC.items()
    if d != "consulta"
]
INTRO = pd.DataFrame(intro)
INTRO.to_csv(AQUI / "totales_2025.csv", index=False, encoding="utf-8-sig")
# ---------- 6. auxiliary: other age groups, counts only
aux = []
for s, g in [("1a", "1 año"), ("2a4a", "2-4 años")]:
    for d, c in [("hospitalizacion", "hosp_general"), ("uci", "uci"), ("consulta", "consulta_ext")]:
        v = W.groupby("anio")[f"{c}_{s}"].sum()
        aux.append(dict(grupo_edad=g, desenlace=d, **{str(k): int(v[k]) for k in ANIOS}))
AUX = pd.DataFrame(aux)
AUX.to_csv(AQUI / "auxiliar_otros_grupos_SE1_45.csv", index=False, encoding="utf-8-sig")
# ---------- formatted table (everything comes from tasas_crudas_completa.csv and muertes_591_SE1_45.csv)
K = pd.read_csv(AQUI / "tasas_crudas_completa.csv", **RT)
k1 = K[K.bloque.str.startswith("1")]
k2 = K[
    K.bloque.str.startswith("2")
    & (K.comparacion == "2026 frente a 2025")
    & K.metodo.fillna("").str.contains("bloques de 4")
].set_index("desenlace")
MU = pd.read_csv(AQUI / "muertes_591_SE1_45.csv").set_index("anio")
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
fp = lambda p: "<0.001" if p < 0.001 else (">0.99" if p > 0.99 else f"{p:.3f}")
filas = []
for d, en in EN.items():
    r = {"Outcome": en}
    for y in ANIOS:
        z = k1[(k1.desenlace == d) & (k1.anio == y)].iloc[0]
        r[str(y)] = f"{z.tasa_x1000nv:,.1f} ({z.eventos:,.0f})"
    q = k2.loc[d]
    r["RR 2026/2025 (95% CI)ᵃ"] = f"{q.razon_tasas:.2f} ({q.ic_inf:.2f}–{q.ic_sup:.2f})"
    r["p-value"] = fp(q.p)
    filas.append(r)
r = {"Outcome": "Mortalityᶜ"}
for y in ANIOS:
    r[str(y)] = (
        f"{1000 * MU.muertes_591_lt1a[y] / MU.nacidos_vivos[y]:.1f} ({int(MU.muertes_591_lt1a[y])})"
        if y != 2023
        else f"not comparable ({int(MU.muertes_591_lt1a[y])})"
    )
r["RR 2026/2025 (95% CI)ᵃ"] = "—"
r["p-value"] = "—"
filas.append(r)
TM = pd.DataFrame(filas)
TM.to_csv(AQUI / "tasas_crudas_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
