"""Model-based contrast under Model P: fitted series (with intervention terms) versus counterfactual series.

What it does
    Without refitting the model, compares the total fitted by the model with the counterfactual total (the four
    intervention terms set to zero) in three periods, next to the contrast of counterfactual versus observed saved by
    02_cumulative_impact.py, and computes the weekly ratio of fitted to counterfactual over period (a).

Method and parameters
    Intervals by simulation: percentiles 2.5 and 97.5 over the 1000 coefficient draws saved by
    02_cumulative_impact.py (generated there with seed 20260604); the fitted and the counterfactual totals use the
    same draw. Delta-method interval on log(fitted / counterfactual) with the Newey-West covariance matrix (1.96).
    Periods: (a) epidemiological week 47/2025 to 45/2026, (b) weeks 1 to 45 of 2026, (c) week 47/2025 to 31/2026.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, tiempo_centrado, log_nv, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26.

Files read from <out>/1_main_model/
    01_model_p_coefficients/coeficientes_modeloP.csv, 01_model_p_coefficients/covarianza_modeloP_*.csv,
    02_cumulative_impact/extracciones_*.csv, 02_cumulative_impact/impacto_acumulado.csv.

Files written (in <out>/1_main_model/03_fitted_vs_counterfactual/)
    contraste_modelado.csv, razon_modelada_semanal.csv, contraste_modelado_formateada.csv (formatted table, period a).

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Model-based contrast under Model P: fitted versus counterfactual series.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
AQUI = MAIN / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
S01 = MAIN / "01_model_p_coefficients"
S02 = MAIN / "02_cumulative_impact"
f = Path(ARGS.data)
T = pd.read_csv(f)
print("table:", f.name, "| rows", len(T))
OUTCOMES = ["hosp_general_lt1a", "uci_lt1a", "consulta_ext_lt1a"]
NOM = {"hosp_general_lt1a": "hospitalizacion", "uci_lt1a": "uci", "consulta_ext_lt1a": "consulta"}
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
ZERO_CF = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
X = np.column_stack([np.ones(len(T)), T[COLS].to_numpy(float)])
off = T.log_nv.to_numpy(float)
Xc = X.copy()
for z in ZERO_CF:
    Xc[:, names.index(z)] = 0
a, s = T.anio.to_numpy(), T.semana.to_numpy()
VENT = [
    ("a", "SE 47/2025 a SE 45/2026 (principal)", ((a == 2025) & (s >= 47)) | (a == 2026)),
    ("b", "SE 1 a SE 45 de 2026", a == 2026),
    ("c", "SE 47/2025 a SE 31/2026", ((a == 2025) & (s >= 47)) | ((a == 2026) & (s <= 31))),
]
CO = pd.read_csv(S01 / "coeficientes_modeloP.csv")
I22 = pd.read_csv(S02 / "impacto_acumulado.csv").set_index(["desenlace", "ventana"])
q = lambda v: np.quantile(v, [0.025, 0.975])
out = []
sem = []
for oc in OUTCOMES:
    dn = NOM[oc]
    c = CO[CO.desenlace == dn].set_index("parametro").loc[names]
    beta = c.beta.to_numpy(float)
    V = pd.read_csv(S01 / f"covarianza_modeloP_{dn}.csv", index_col=0).loc[names, names].to_numpy(float)
    E = pd.read_csv(S02 / f"extracciones_{dn}.csv", index_col=0)
    assert list(E.columns) == names and len(E) == 1000
    bb = E.to_numpy(float)
    y = T[oc].to_numpy(float)
    fit = np.exp(X @ beta + off)
    cf = np.exp(Xc @ beta + off)
    fb = np.exp(X @ bb.T + off[:, None]).T
    cb = np.exp(Xc @ bb.T + off[:, None]).T
    for cod, vn, m in VENT:
        A, C, O = float(fit[m].sum()), float(cf[m].sum()), float(y[m].sum())
        Ab, Cb = fb[:, m].sum(axis=1), cb[:, m].sum(axis=1)  # both totals with the SAME draw
        ev, rrr = C - A, 100 * (1 - A / C)
        evb, rrb = Cb - Ab, 100 * (1 - Ab / Cb)
        # delta method on log(fitted/counterfactual)
        g = (fit[m] @ X[m]) / A - (cf[m] @ Xc[m]) / C
        se = float(np.sqrt(g @ V @ g))
        lr = np.log(A / C)
        d_lo, d_hi = 100 * (1 - np.exp(lr + 1.96 * se)), 100 * (1 - np.exp(lr - 1.96 * se))
        b = I22.loc[(dn, cod)]
        r = dict(
            desenlace=dn,
            ventana=cod,
            ventana_desc=vn,
            n_semanas=int(m.sum()),
            observado=O,
            ajustado=A,
            ajustado_ic_inf=q(Ab)[0],
            ajustado_ic_sup=q(Ab)[1],
            contrafactual=C,
            contrafactual_ic_inf=q(Cb)[0],
            contrafactual_ic_sup=q(Cb)[1],
            evitados_modelado=ev,
            evitados_modelado_ic_inf=q(evb)[0],
            evitados_modelado_ic_sup=q(evb)[1],
            RRR_modelado=rrr,
            RRR_modelado_ic_inf=q(rrb)[0],
            RRR_modelado_ic_sup=q(rrb)[1],
            RRR_modelado_delta_ic_inf=d_lo,
            RRR_modelado_delta_ic_sup=d_hi,
            se_log_razon_delta=se,
            dif_delta_vs_extracciones_ic_inf=d_lo - q(rrb)[0],
            dif_delta_vs_extracciones_ic_sup=d_hi - q(rrb)[1],
            evitados_vs_observado=b.evitados,
            evitados_vs_observado_ic_inf=b.evitados_ic_inf,
            evitados_vs_observado_ic_sup=b.evitados_ic_sup,
            RRR_vs_observado=b.RRR,
            RRR_vs_observado_ic_inf=b.RRR_ic_inf,
            RRR_vs_observado_ic_sup=b.RRR_ic_sup,
            dif_evitados_modelado_menos_observado=ev - b.evitados,
            dif_RRR_modelado_menos_observado_pp=rrr - b.RRR,
            suma_residuos_obs_menos_ajustado=O - A,
            residuos_pct_del_contrafactual=100 * (O - A) / C,
        )
        out.append(r)
    # weekly ratio over the weeks of period (a)
    m = VENT[0][2]
    rz = fit[m] / cf[m]
    rzb = fb[:, m] / cb[:, m]
    lo, hi = np.quantile(rzb, [0.025, 0.975], axis=0)
    for i, t in enumerate(np.where(m)[0]):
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
O_ = pd.DataFrame(out)
O_.to_csv(AQUI / "contraste_modelado.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
S = pd.DataFrame(sem)
S.to_csv(AQUI / "razon_modelada_semanal.csv", index=False, float_format="%.17g", encoding="utf-8-sig")
# ---------- formatted table (everything comes from contraste_modelado.csv)
K = pd.read_csv(AQUI / "contraste_modelado.csv")
K = K[K.ventana == "a"].set_index("desenlace")
EN = {"hospitalizacion": "General hospitalization", "uci": "PICU admissions", "consulta": "Outpatient visits"}
M = "−"
d1 = lambda x: f"{x:.1f}".replace("-", M)
mil = lambda x: f"{x:,.0f}".replace("-", M)
TS = pd.DataFrame(
    [
        {
            "Outcome": EN[d],
            "Observed cases": mil(r.observado),
            "Fitted cases (model with intervention terms)": mil(r.ajustado),
            "Counterfactual cases": mil(r.contrafactual),
            "RRR, counterfactual vs. observed, % (95% CI)": f"{d1(r.RRR_vs_observado)} ({d1(r.RRR_vs_observado_ic_inf)} to {d1(r.RRR_vs_observado_ic_sup)})",
            "RRR, counterfactual vs. fitted, % (95% CI)": f"{d1(r.RRR_modelado)} ({d1(r.RRR_modelado_ic_inf)} to {d1(r.RRR_modelado_ic_sup)})",
            "RRR, counterfactual vs. fitted, delta-method 95% CI": f"{d1(r.RRR_modelado_delta_ic_inf)} to {d1(r.RRR_modelado_delta_ic_sup)}",
        }
        for d, r in K.loc[list(EN)].iterrows()
    ]
)
TS.to_csv(AQUI / "contraste_modelado_formateada.csv", index=False, encoding="utf-8-sig")
print("outputs written to:", AQUI)
