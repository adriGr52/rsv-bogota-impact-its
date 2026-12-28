"""Out-of-sample forecast with the pre-intervention weeks and the model without intervention terms.

What it does
    Keeps only the weeks before the first real intervention (rows with pre_post_RSVpreF equal to 0) and uses a
    forecasting model with a constant, a linear trend and Fourier terms of 52 and 26 weeks. Series: P (infants
    under 1 year, offset log of live births), L (infants, no offset), Kc (infants, log of the 2-to-4-year count as
    a covariate) and C (children aged 2 to 4 years, no offset).
    A. Forecast of the 2025 season: fit with the weeks before epidemiological week 47/2024 and projection of the
       following weeks; error of the total by period and sub-period, weekly MAPE and coverage of the band of the
       mean and of the prediction interval.
    B. Leave one year out (2023, 2024, 2025): error of the total of the excluded year.
    C. Summary of the errors next to the real gap of 2026 read from the outputs of the earlier scripts.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC), NLAGS = 5 lags.
    Error of the total: 100 * (observed / forecast - 1), with percentiles 2.5 and 97.5 over N_BOOT = 1000
    multivariate normal draws of the coefficients; a new generator with seed SEED = 20260604 for each series in
    part A and for each series and excluded year in part B, order hospitalization, intensive care, outpatient.
    The draws of part A are saved.
    Prediction interval: negative binomial variation added as a gamma-Poisson mixture with a second generator,
    seed SEED + 1 = 20260605, created for each series.

Columns of the analysis table that are used
    anio, semana, log_nv, pre_post_RSVpreF, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a, hosp_general_2a4a,
    uci_2a4a, consulta_ext_2a4a.

Files read
    <out>/1_main_model/02_cumulative_impact/impacto_acumulado.csv;
    <out>/2_controls_placebo_forecast/01_control_group_models/impacto_C_L.csv;
    <out>/2_controls_placebo_forecast/03_controlled_series/sensibilidad_K.csv.

Files written (in <out>/2_controls_placebo_forecast/05_out_of_sample_forecast/)
    extracciones_A_{P,L,Kc,C}_{outcome}.csv, errores_detalle.csv, cobertura_y_MAPE_pronostico_2025.csv,
    serie_semanal_pronostico_2025.csv, errores_fuera_de_muestra.csv.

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
        description="Out-of-sample forecast with the pre-intervention weeks and the model without intervention terms."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
MAIN = Path(ARGS.out) / "1_main_model"
BLOCK = Path(ARGS.out) / "2_controls_placebo_forecast"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
SEED = 20260604
N_BOOT = 1000
NLAGS = 5
f = Path(ARGS.data)
T0 = pd.read_csv(f, **RT)
T = T0[T0.pre_post_RSVpreF == 0].reset_index(drop=True)
n = len(T)
print("table:", f.name, "| weeks used:", n)
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
a, s = T.anio.to_numpy(), T.semana.to_numpy()
t = np.arange(n, dtype=float)
XB = np.column_stack(
    [
        np.ones(n),
        t,
        np.sin(2 * np.pi * t / 52),
        np.cos(2 * np.pi * t / 52),
        np.sin(2 * np.pi * t / 26),
        np.cos(2 * np.pi * t / 26),
    ]
)
SER = {
    "P": ("menores de 1 año", "pronóstico, offset nacidos vivos"),
    "L": ("menores de 1 año", "pronóstico, sin offset"),
    "Kc": ("menores de 1 año", "pronóstico, 2 a 4 años como covariable"),
    "C": ("2 a 4 años", "pronóstico, sin offset"),
}


def comp(serie, d):
    y1 = T[f"{PRE[d]}_lt1a"].to_numpy(float)
    c = T[f"{PRE[d]}_2a4a"].to_numpy(float)
    if serie == "P":
        return y1, XB, T.log_nv.to_numpy(float)
    if serie == "L":
        return y1, XB, np.zeros(n)
    if serie == "Kc":
        return y1, np.column_stack([XB, np.log(c)]), np.zeros(n)
    if serie == "C":
        return c, XB, np.zeros(n)


q = lambda v: np.quantile(v, [0.025, 0.975])
geq = lambda cut: ((a > cut[0]) | ((a == cut[0]) & (s >= cut[1])))


def ajustar(y, X, off, tr):
    mu = sm.GLM(y[tr], X[tr], family=sm.families.Poisson(), offset=off[tr]).fit().mu
    alpha = np.sum((y[tr] - mu) ** 2 - y[tr]) / np.sum(mu**2)
    assert alpha > 0, "non-positive moment estimate of alpha"
    m = sm.GLM(y[tr], X[tr], family=sm.families.NegativeBinomial(alpha=alpha), offset=off[tr]).fit()
    return np.asarray(m.params), np.asarray(cov_hac(m, nlags=NLAGS)), alpha


filas = []


def error_total(serie, d, ejercicio, tipo, vn, y, pred, pb, mk, extra=None):
    O, Pr = float(y[mk].sum()), float(pred[mk].sum())
    eb = 100 * (O / pb[:, mk].sum(axis=1) - 1)
    e = 100 * (O / Pr - 1)
    r = dict(
        serie=serie,
        grupo=SER[serie][0],
        desenlace=d,
        ejercicio=ejercicio,
        tipo=tipo,
        ventana=vn,
        n_semanas=int(mk.sum()),
        observado=O,
        pronosticado=Pr,
        pronosticado_ic_inf=q(pb[:, mk].sum(axis=1))[0],
        pronosticado_ic_sup=q(pb[:, mk].sum(axis=1))[1],
        error_pct=e,
        error_ic_inf=q(eb)[0],
        error_ic_sup=q(eb)[1],
        brecha_equivalente_pct=-e,
        ic_excluye_cero=bool(q(eb)[0] > 0 or q(eb)[1] < 0),
        **(extra or {}),
    )
    filas.append(r)
    return r


# ---------- A. forecast of the 2025 season
tr = ~geq((2024, 47))
te = geq((2024, 47))
VA = [
    ("a", "SE 47/2024 a SE 46/2025", te),
    ("b", "SE 1 a SE 45 de 2025", (a == 2025) & (s <= 45)),
    ("c", "SE 47/2024 a SE 31/2025", te & ~((a == 2025) & (s > 31))),
]
SA = [("SE 47-52/2024", (a == 2024) & (s >= 47))] + [
    (f"SE {i}-{j}/2025", (a == 2025) & (s >= i) & (s <= j))
    for i, j in [(1, 4), (5, 8), (9, 13), (14, 17), (18, 22), (23, 26), (27, 31), (32, 35), (36, 40), (41, 45)]
]
sem = []
cob = []
for serie in SER:
    rng = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED + 1)
    for d in DES:
        y, X, off = comp(serie, d)
        beta, vc, alpha = ajustar(y, X, off, tr)
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        pred = np.exp(X @ beta + off)
        pb = np.exp(X @ bb.T + off[:, None]).T
        pd.DataFrame(bb).rename_axis("extraccion").to_csv(
            AQUI / f"extracciones_A_{serie}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
        )
        for cod, vn, mk in VA:
            error_total(serie, d, "pronóstico 2025", "ventana", vn, y, pred, pb, mk, dict(clave=cod, alpha=alpha))
        for j, (vn, mk) in enumerate(SA, 1):
            error_total(
                serie,
                d,
                "pronóstico 2025",
                "subperiodo",
                vn,
                y,
                pred,
                pb,
                mk,
                dict(clave=f"subperiodo {j:02d}", alpha=alpha),
            )
        lo, hi = np.quantile(pb[:, te], [0.025, 0.975], axis=0)
        mu_b = pb[:, te]
        lam = rng2.gamma(shape=1 / alpha, scale=alpha * mu_b)
        ysim = rng2.poisson(lam)
        plo, phi = np.quantile(ysim, [0.025, 0.975], axis=0)
        yo = y[te]
        pr = pred[te]
        mape = float(np.mean(np.abs(yo - pr) / pr) * 100)
        c1 = float(np.mean((yo >= lo) & (yo <= hi)) * 100)
        c2 = float(np.mean((yo >= plo) & (yo <= phi)) * 100)
        cob.append(
            dict(
                serie=serie,
                grupo=SER[serie][0],
                desenlace=d,
                alpha=alpha,
                n_ajuste=int(tr.sum()),
                n_pronostico=int(te.sum()),
                MAPE_semanal_pct=mape,
                sesgo_semanal_medio_pct=float(np.mean((yo - pr) / pr) * 100),
                cobertura_banda_media_95_pct=c1,
                cobertura_intervalo_prediccion_95_pct=c2,
                semanas_por_encima_prediccion=int((yo > phi).sum()),
                semanas_por_debajo_prediccion=int((yo < plo).sum()),
                ancho_medio_banda_media_pct=float(np.mean((hi - lo) / pr) * 100),
                ancho_medio_prediccion_pct=float(np.mean((phi - plo) / pr) * 100),
            )
        )
        for i in np.where(te)[0]:
            sem.append(
                dict(serie=serie, desenlace=d, anio=int(a[i]), semana=int(s[i]), observado=y[i], pronosticado=pred[i])
            )
# ---------- B. leave one year out
for serie in SER:
    for an in (2023, 2024, 2025):
        rng = np.random.default_rng(SEED)
        te_ = a == an
        tr_ = ~te_
        for d in DES:
            y, X, off = comp(serie, d)
            beta, vc, alpha = ajustar(y, X, off, tr_)
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            pred = np.exp(X @ beta + off)
            pb = np.exp(X @ bb.T + off[:, None]).T
            error_total(
                serie,
                d,
                f"año excluido {an}",
                "año",
                f"año {an} completo" + (" (hasta SE 46)" if an == 2025 else ""),
                y,
                pred,
                pb,
                te_,
                dict(clave="año", alpha=alpha, n_ajuste=int(tr_.sum())),
            )
            error_total(
                serie,
                d,
                f"año excluido {an}",
                "SE 1-45",
                f"SE 1 a SE 45 de {an}",
                y,
                pred,
                pb,
                te_ & (s <= 45),
                dict(clave="SE 1-45", alpha=alpha, n_ajuste=int(tr_.sum())),
            )
F = pd.DataFrame(filas)
COB = pd.DataFrame(cob)
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
F.to_csv(AQUI / "errores_detalle.csv", **Wk)
COB.to_csv(AQUI / "cobertura_y_MAPE_pronostico_2025.csv", **Wk)
pd.DataFrame(sem).to_csv(AQUI / "serie_semanal_pronostico_2025.csv", **Wk)
# ---------- C. summary next to the real gap of 2026
i22 = pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT).set_index(["desenlace", "ventana"])
i31 = pd.read_csv(BLOCK / "01_control_group_models/impacto_C_L.csv", **RT).set_index(["modelo", "desenlace", "ventana"])
kc = (
    pd.read_csv(BLOCK / "03_controlled_series/sensibilidad_K.csv", **RT)
    .query("sensibilidad == 'K-cov'")
    .set_index("desenlace")
)


def real(serie, d, cod):
    if serie == "P":
        r = i22.loc[(d, cod)]
        return r.RRR, r.RRR_ic_inf, r.RRR_ic_sup
    if serie in ("L", "C"):
        r = i31.loc[(serie, d, cod)]
        return r.RRR_vs_observado, r.RRR_vs_observado_ic_inf, r.RRR_vs_observado_ic_sup
    if serie == "Kc":
        return (
            (kc.RRR_vs_observado[d], kc.RRR_vs_observado_ic_inf[d], kc.RRR_vs_observado_ic_sup[d])
            if cod == "a"
            else (np.nan, np.nan, np.nan)
        )


out = []
for serie in SER:
    for d in DES:
        x = F[(F.serie == serie) & (F.desenlace == d)]
        A_ = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "ventana")].set_index("clave")
        B_ = x[x.ejercicio.str.startswith("año excluido")]
        ra, rb, rc = real(serie, d, "a"), real(serie, d, "b"), real(serie, d, "c")
        todos = list(A_.error_pct) + list(B_.error_pct)
        mx = float(np.max(np.abs(todos)))
        fila = dict(
            serie=serie,
            grupo=SER[serie][0],
            desenlace=d,
            A_error_52_semanas=A_.error_pct["a"],
            A_52_ic_inf=A_.error_ic_inf["a"],
            A_52_ic_sup=A_.error_ic_sup["a"],
            A_error_SE1_45=A_.error_pct["b"],
            A_SE1_45_ic_inf=A_.error_ic_inf["b"],
            A_SE1_45_ic_sup=A_.error_ic_sup["b"],
            A_error_hasta_SE31=A_.error_pct["c"],
            A_SE31_ic_inf=A_.error_ic_inf["c"],
            A_SE31_ic_sup=A_.error_ic_sup["c"],
        )
        for an in (2023, 2024, 2025):
            for k, et in [("año", "anio"), ("SE 1-45", "SE1_45")]:
                r = B_[(B_.ejercicio == f"año excluido {an}") & (B_.clave == k)].iloc[0]
                fila[f"B_error_{an}_{et}"] = r.error_pct
                fila[f"B_{an}_{et}_ic_inf"] = r.error_ic_inf
                fila[f"B_{an}_{et}_ic_sup"] = r.error_ic_sup
        sub = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "subperiodo")]
        fila.update(
            maximo_error_absoluto_totales_pct=mx,
            maximo_error_absoluto_subperiodos_pct=float(sub.error_pct.abs().max()),
            brecha_real_2026_ventana_principal_pct=ra[0],
            real_principal_ic_inf=ra[1],
            real_principal_ic_sup=ra[2],
            brecha_real_2026_SE1_45_pct=rb[0],
            real_SE1_45_ic_inf=rb[1],
            real_SE1_45_ic_sup=rb[2],
            brecha_real_2026_hasta_SE31_pct=rc[0],
            brecha_real_principal_sobre_max_error=(ra[0] / mx if pd.notna(ra[0]) else np.nan),
            brecha_real_supera_max_error=(bool(abs(ra[0]) > mx) if pd.notna(ra[0]) else "NA"),
        )
        out.append(fila)
OUT = pd.DataFrame(out)
OUT.to_csv(AQUI / "errores_fuera_de_muestra.csv", **Wk)
print("outputs written to:", AQUI)
