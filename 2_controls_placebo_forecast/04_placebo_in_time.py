"""Placebo in time: fictitious cut-points one year before the real ones, using only the pre-intervention weeks.

What it does
    Keeps only the weeks before the first real intervention (rows with pre_post_RSVpreF equal to 0) and rebuilds
    the time index, the two step indicators, the two post-cut time terms and the Fourier terms for that series.
    Main placebo: cut-points at epidemiological weeks 47/2024 and 9/2025, for four models: P (offset log of live
    births), L (no offset), K (offset log of the 2-to-4-year count) and Kc (log of the 2-to-4-year count as a
    covariate). Second placebo: cut-points at weeks 27/2024 and 42/2024, for P and K. For each one: coefficients,
    net trends, joint Wald test, relative reduction in each period with two contrasts and gap by sub-period. It
    then pairs each placebo quantity with its real value (read from the outputs of the earlier scripts) and
    computes a crude placebo (ratios of counts and ratios of ratios for weeks 1 to 45, 2025/2024 and 2024/2023).

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit. Covariance: Newey-West (HAC), NLAGS = 5 lags; 1.96;
    delta method for log(fitted / counterfactual). Counterfactual: the four fictitious terms set to zero.
    Simulation intervals: percentiles 2.5 and 97.5 of N_BOOT = 1000 multivariate normal draws; a new generator
    with seed SEED = 20260604 for each model of each placebo, order hospitalization, intensive care, outpatient.
    The draws are saved.
    Crude placebo: moving-block bootstrap paired by calendar week, NREP = 2000 replicates, one generator with seed
    SEED (blocks of 4 weeks first, then of 8).

Columns of the analysis table that are used
    anio, semana, log_nv, pre_post_RSVpreF, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a, hosp_general_1a,
    uci_1a, consulta_ext_1a, hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read
    <out>/1_main_model/: 01_model_p_coefficients/coeficientes_modeloP.csv,
    01_model_p_coefficients/tendencias_netas.csv, 05_joint_tests/pruebas_conjuntas.csv,
    02_cumulative_impact/impacto_acumulado.csv, 03_fitted_vs_counterfactual/contraste_modelado.csv.
    <out>/2_controls_placebo_forecast/: 01_control_group_models/{coeficientes_C_L, tendencias_netas_C_L,
    prueba_conjunta_C_L, impacto_C_L}.csv; 03_controlled_series/{coeficientes_controlado,
    tendencias_netas_controlado, prueba_conjunta_controlado, impacto_controlado, sensibilidad_K,
    brecha_por_subperiodo}.csv.

Files written (in <out>/2_controls_placebo_forecast/04_placebo_in_time/)
    extracciones_placebo1_{P,L,K,Kc}_{outcome}.csv, extracciones_placebo2_{P,K}_{outcome}.csv,
    placebo_principal.csv, placebo_segundo.csv, placebo_vs_real.csv, placebo_crudo.csv.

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
        description="Placebo in time with fictitious cut-points, using only the pre-intervention weeks."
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
NREP = 2000
f = Path(ARGS.data)
T0 = pd.read_csv(f, **RT)
T = T0[T0.pre_post_RSVpreF == 0].reset_index(drop=True)
n = len(T)
print("table:", f.name, "| weeks used:", n)
DES = ["hospitalizacion", "uci", "consulta"]
PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
a, s = T.anio.to_numpy(), T.semana.to_numpy()
t = np.arange(n, dtype=float)
ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
NOMC = {
    "tiempo_centrado": "tendencia previa (beta1)",
    "pre_post_RSVpreF": "nivel 1er corte (beta2)",
    "t_postRSVpreF": "tendencia 1er corte (beta3)",
    "pre_post_Nirsevimab": "nivel 2º corte (beta4)",
    "t_postNirsevimab": "tendencia 2º corte (beta5)",
}
TR = [
    ("tramo 1: antes del primer corte (beta1)", ["tiempo_centrado"]),
    ("tramo 2: entre los dos cortes (beta1 + beta3)", ["tiempo_centrado", "t_postRSVpreF"]),
    (
        "tramo 3: desde el segundo corte (beta1 + beta3 + beta5)",
        ["tiempo_centrado", "t_postRSVpreF", "t_postNirsevimab"],
    ),
    ("cambio frente al previo desde el segundo corte (beta3 + beta5)", ["t_postRSVpreF", "t_postNirsevimab"]),
]
q = lambda v: np.quantile(v, [0.025, 0.975])
geq = lambda cut: ((a > cut[0]) | ((a == cut[0]) & (s >= cut[1])))


def diseno(c1, c2):
    x1 = geq(c1).astype(float)
    x2 = geq(c2).astype(float)
    t1 = t[x1 == 1].min()
    t2 = t[x2 == 1].min()
    cols = {
        "tiempo_centrado": t,
        "pre_post_RSVpreF": x1,
        "t_postRSVpreF": np.maximum(0, t - t1),
        "pre_post_Nirsevimab": x2,
        "t_postNirsevimab": np.maximum(0, t - t2),
        "sin_52": np.sin(2 * np.pi * t / 52),
        "cos_52": np.cos(2 * np.pi * t / 52),
        "sin_26": np.sin(2 * np.pi * t / 26),
        "cos_26": np.cos(2 * np.pi * t / 26),
    }
    return np.column_stack([np.ones(n)] + list(cols.values())), ["Intercept"] + list(cols), int(t1), int(t2)


def ajustar(y, Xm, off):
    mu = sm.GLM(y, Xm, family=sm.families.Poisson(), offset=off).fit().mu
    alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
    assert alpha > 0, "non-positive moment estimate of alpha"
    m = sm.GLM(y, Xm, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
    return m, np.asarray(cov_hac(m, nlags=NLAGS)), np.asarray(m.params), alpha


def impacto(y, fit, cf, fb, cb, Xm, Xmc, vc, mk):
    O, A_, C_ = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
    Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
    r1b, r2b = 100 * (Cb - O) / Cb, 100 * (1 - Ab / Cb)
    g = (fit[mk] @ Xm[mk]) / A_ - (cf[mk] @ Xmc[mk]) / C_
    sd = float(np.sqrt(g @ vc @ g))
    lr = np.log(A_ / C_)
    return dict(
        n_semanas=int(mk.sum()),
        observado=O,
        ajustado=A_,
        contrafactual=C_,
        RRR_vs_observado=100 * (C_ - O) / C_,
        RRR_vs_observado_ic_inf=q(r1b)[0],
        RRR_vs_observado_ic_sup=q(r1b)[1],
        RRR_modelado=100 * (1 - A_ / C_),
        RRR_modelado_ic_inf=q(r2b)[0],
        RRR_modelado_ic_sup=q(r2b)[1],
        p_log_razon=float(2 * stats.norm.sf(abs(lr / sd))),
    )


def componentes(modelo, d, X):
    y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
    c2 = T[f"{PRE[d]}_2a4a"].to_numpy(float)
    assert (c2 > 0).all()
    if modelo == "P":
        return y, X, T.log_nv.to_numpy(float), []
    if modelo == "L":
        return y, X, np.zeros(n), []
    if modelo == "K":
        return y, X, np.log(c2), []
    if modelo == "Kc":
        return y, np.column_stack([X, np.log(c2)]), np.zeros(n), ["log_control"]


def correr(placebo, c1, c2, modelos, ventanas, subs, guardar):
    X, names = diseno(c1, c2)[:2]
    L = []
    for mo in modelos:
        rng = np.random.default_rng(SEED)
        for d in DES:
            y, Xm, off, extra = componentes(mo, d, X)
            nm = names + extra
            Xmc = Xm.copy()
            for z in ZERO:
                Xmc[:, nm.index(z)] = 0
            _, vc, beta, alpha = ajustar(y, Xm, off)
            se = np.sqrt(np.diag(vc))
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            if guardar:
                pd.DataFrame(bb, columns=nm).rename_axis("extraccion").to_csv(
                    AQUI / f"extracciones_{guardar}_{mo}_{d}.csv", float_format="%.17g", encoding="utf-8-sig"
                )
            base = dict(placebo=placebo, modelo=mo, desenlace=d, alpha=alpha)
            for k in NOMC:
                i = nm.index(k)
                b, e = float(beta[i]), float(se[i])
                p = float(2 * stats.norm.sf(abs(b / e)))
                v, lo, hi = 100 * (np.exp(b) - 1), 100 * (np.exp(b - 1.96 * e) - 1), 100 * (np.exp(b + 1.96 * e) - 1)
                L.append(
                    {
                        **base,
                        "tipo": "coeficiente (%)",
                        "clave": NOMC[k],
                        "valor": v,
                        "ic_inf": lo,
                        "ic_sup": hi,
                        "p": p,
                    }
                )
            for nom, comb in TR:
                c = np.array([1.0 if kk in comb else 0.0 for kk in nm])
                e_ = float(c @ beta)
                s_ = float(np.sqrt(c @ vc @ c))
                p = float(2 * stats.norm.sf(abs(e_ / s_)))
                v, lo, hi = (
                    100 * (np.exp(e_) - 1),
                    100 * (np.exp(e_ - 1.96 * s_) - 1),
                    100 * (np.exp(e_ + 1.96 * s_) - 1),
                )
                L.append(
                    {
                        **base,
                        "tipo": "tendencia neta (% por semana)",
                        "clave": nom,
                        "valor": v,
                        "ic_inf": lo,
                        "ic_sup": hi,
                        "p": p,
                    }
                )
            ix = [nm.index(z) for z in ZERO]
            W = float(beta[ix] @ np.linalg.solve(vc[np.ix_(ix, ix)], beta[ix]))
            pW = float(stats.chi2.sf(W, 4))
            pF = float(stats.f.sf(W / 4, 4, n - len(nm)))
            L.append(
                {
                    **base,
                    "tipo": "prueba conjunta",
                    "clave": "Wald ji cuadrado (4 gl), los cuatro términos = 0",
                    "valor": W,
                    "ic_inf": np.nan,
                    "ic_sup": np.nan,
                    "p": pW,
                    "p_F": pF,
                }
            )
            if extra:
                i = nm.index("log_control")
                L.append(
                    {
                        **base,
                        "tipo": "coeficiente del control",
                        "clave": "coeficiente del log del conteo de 2 a 4 años",
                        "valor": float(beta[i]),
                        "ic_inf": float(beta[i] - 1.96 * se[i]),
                        "ic_sup": float(beta[i] + 1.96 * se[i]),
                        "p": float(2 * stats.norm.sf(abs((beta[i] - 1) / se[i]))),
                    }
                )
            fit = np.exp(Xm @ beta + off)
            cf = np.exp(Xmc @ beta + off)
            fb = np.exp(Xm @ bb.T + off[:, None]).T
            cb = np.exp(Xmc @ bb.T + off[:, None]).T
            for cod, vn, mk in ventanas:
                r = impacto(y, fit, cf, fb, cb, Xm, Xmc, vc, mk)
                L.append(
                    {
                        **base,
                        "tipo": "RRR frente a observado (%)",
                        "clave": cod,
                        "ventana": vn,
                        "valor": r["RRR_vs_observado"],
                        "ic_inf": r["RRR_vs_observado_ic_inf"],
                        "ic_sup": r["RRR_vs_observado_ic_sup"],
                        "p": np.nan,
                        "observado": r["observado"],
                        "ajustado": r["ajustado"],
                        "contrafactual": r["contrafactual"],
                        "n_semanas": r["n_semanas"],
                    }
                )
                L.append(
                    {
                        **base,
                        "tipo": "RRR modelado contra modelado (%)",
                        "clave": cod,
                        "ventana": vn,
                        "valor": r["RRR_modelado"],
                        "ic_inf": r["RRR_modelado_ic_inf"],
                        "ic_sup": r["RRR_modelado_ic_sup"],
                        "p": r["p_log_razon"],
                        "observado": r["observado"],
                        "ajustado": r["ajustado"],
                        "contrafactual": r["contrafactual"],
                        "n_semanas": r["n_semanas"],
                    }
                )
            if mo in ("P", "K"):
                for j, (nom, mk) in enumerate(subs, 1):
                    O = y[mk].sum()
                    gb = 100 * (1 - O / cb[:, mk].sum(axis=1))
                    v = 100 * (1 - O / cf[mk].sum())
                    L.append(
                        {
                            **base,
                            "tipo": "brecha por subperiodo (%)",
                            "clave": f"subperiodo {j:02d}",
                            "ventana": nom,
                            "valor": v,
                            "ic_inf": q(gb)[0],
                            "ic_sup": q(gb)[1],
                            "p": np.nan,
                            "n_semanas": int(mk.sum()),
                        }
                    )
    return pd.DataFrame(L)


# ---------- main placebo
V1 = [
    ("a", "SE 47/2024 a SE 46/2025", geq((2024, 47))),
    ("b", "SE 1 a SE 45 de 2025", (a == 2025) & (s <= 45)),
    ("c", "SE 47/2024 a SE 31/2025", geq((2024, 47)) & ~((a == 2025) & (s > 31))),
]
S1 = [("SE 47-52/2024", (a == 2024) & (s >= 47))] + [
    (f"SE {i}-{j}/2025", (a == 2025) & (s >= i) & (s <= j))
    for i, j in [(1, 4), (5, 8), (9, 13), (14, 17), (18, 22), (23, 26), (27, 31), (32, 35), (36, 40), (41, 45)]
]
PL = correr("placebo SE 47/2024", (2024, 47), (2025, 9), ["P", "L", "K", "Kc"], V1, S1, "placebo1")
# ---------- second placebo (P and K)
V2 = [("a", "SE 27/2024 a SE 26/2025", geq((2024, 27)) & ~((a == 2025) & (s > 26)))]
PL2 = correr("placebo SE 27/2024", (2024, 27), (2024, 42), ["P", "K"], V2, [], "placebo2")
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
PL.to_csv(AQUI / "placebo_principal.csv", **Wk)
PL2.to_csv(AQUI / "placebo_segundo.csv", **Wk)
# ---------- placebo versus real
real = []


def R(mo, d, tipo, clave, v, lo=np.nan, hi=np.nan, p=np.nan):
    real.append(
        dict(
            modelo=mo,
            desenlace=d,
            tipo=tipo,
            clave=clave,
            valor_real=float(v),
            real_ic_inf=float(lo),
            real_ic_sup=float(hi),
            p_real=float(p),
        )
    )


tr_keys = [k for k, _ in TR]


def coefs(df, mo):
    for _, r in df[df.parametro.isin(NOMC)].iterrows():
        R(mo, r.desenlace, "coeficiente (%)", NOMC[r.parametro], r.pct_cambio, r.pct_ic95_inf, r.pct_ic95_sup, r.p)


def tends(df, mo):
    for d in DES:
        x = df[df.desenlace == d].reset_index(drop=True)
        assert len(x) == 4
        for i in range(4):
            R(
                mo,
                d,
                "tendencia neta (% por semana)",
                tr_keys[i],
                x.pct_por_semana[i],
                x.pct_ic95_inf[i],
                x.pct_ic95_sup[i],
                x.p[i],
            )


cP = pd.read_csv(MAIN / "01_model_p_coefficients/coeficientes_modeloP.csv", **RT)
coefs(cP, "P")
tends(pd.read_csv(MAIN / "01_model_p_coefficients/tendencias_netas.csv", **RT), "P")
w = pd.read_csv(MAIN / "05_joint_tests/pruebas_conjuntas.csv", **RT)
w = w[w.hipotesis == "a"]
for _, r in w.iterrows():
    R(
        "P",
        r.desenlace,
        "prueba conjunta",
        "Wald ji cuadrado (4 gl), los cuatro términos = 0",
        r.estadistico_chi2,
        p=r.p_chi2,
    )
i22 = pd.read_csv(MAIN / "02_cumulative_impact/impacto_acumulado.csv", **RT)
k23 = pd.read_csv(MAIN / "03_fitted_vs_counterfactual/contraste_modelado.csv", **RT)
for _, r in i22.iterrows():
    R("P", r.desenlace, "RRR frente a observado (%)", r.ventana, r.RRR, r.RRR_ic_inf, r.RRR_ic_sup)
for _, r in k23.iterrows():
    R(
        "P",
        r.desenlace,
        "RRR modelado contra modelado (%)",
        r.ventana,
        r.RRR_modelado,
        r.RRR_modelado_ic_inf,
        r.RRR_modelado_ic_sup,
    )
c31 = pd.read_csv(BLOCK / "01_control_group_models/coeficientes_C_L.csv", **RT)
coefs(c31[c31.modelo == "L"], "L")
t31 = pd.read_csv(BLOCK / "01_control_group_models/tendencias_netas_C_L.csv", **RT)
tends(t31[t31.modelo == "L"], "L")
for _, r in (
    pd.read_csv(BLOCK / "01_control_group_models/prueba_conjunta_C_L.csv", **RT).query("modelo == 'L'").iterrows()
):
    R(
        "L",
        r.desenlace,
        "prueba conjunta",
        "Wald ji cuadrado (4 gl), los cuatro términos = 0",
        r.estadistico_chi2,
        p=r.p_chi2,
    )
c33 = pd.read_csv(BLOCK / "03_controlled_series/coeficientes_controlado.csv", **RT)
coefs(c33[c33.modelo == "K"], "K")
t33 = pd.read_csv(BLOCK / "03_controlled_series/tendencias_netas_controlado.csv", **RT)
tends(t33[t33.modelo == "K"], "K")
for _, r in (
    pd.read_csv(BLOCK / "03_controlled_series/prueba_conjunta_controlado.csv", **RT).query("modelo == 'K'").iterrows()
):
    R(
        "K",
        r.desenlace,
        "prueba conjunta",
        "Wald ji cuadrado (4 gl), los cuatro términos = 0",
        r.estadistico_chi2,
        p=r.p_chi2,
    )
for mo, df in [
    ("L", pd.read_csv(BLOCK / "01_control_group_models/impacto_C_L.csv", **RT).query("modelo == 'L'")),
    ("K", pd.read_csv(BLOCK / "03_controlled_series/impacto_controlado.csv", **RT).query("modelo == 'K'")),
]:
    for _, r in df.iterrows():
        R(
            mo,
            r.desenlace,
            "RRR frente a observado (%)",
            r.ventana,
            r.RRR_vs_observado,
            r.RRR_vs_observado_ic_inf,
            r.RRR_vs_observado_ic_sup,
        )
        R(
            mo,
            r.desenlace,
            "RRR modelado contra modelado (%)",
            r.ventana,
            r.RRR_modelado,
            r.RRR_modelado_ic_inf,
            r.RRR_modelado_ic_sup,
            r.p_log_razon,
        )
for _, r in (
    pd.read_csv(BLOCK / "03_controlled_series/sensibilidad_K.csv", **RT).query("sensibilidad == 'K-cov'").iterrows()
):
    R(
        "Kc",
        r.desenlace,
        "RRR frente a observado (%)",
        "a",
        r.RRR_vs_observado,
        r.RRR_vs_observado_ic_inf,
        r.RRR_vs_observado_ic_sup,
    )
    R(
        "Kc",
        r.desenlace,
        "RRR modelado contra modelado (%)",
        "a",
        r.RRR_modelado,
        r.RRR_modelado_ic_inf,
        r.RRR_modelado_ic_sup,
        r.p_log_razon,
    )
    R(
        "Kc",
        r.desenlace,
        "prueba conjunta",
        "Wald ji cuadrado (4 gl), los cuatro términos = 0",
        r.chi2_conjunta,
        p=r.p_conjunta,
    )
    R(
        "Kc",
        r.desenlace,
        "coeficiente del control",
        "coeficiente del log del conteo de 2 a 4 años",
        r.coef_log_control,
        r.coef_log_control_ic_inf,
        r.coef_log_control_ic_sup,
        r.p_coef_igual_1,
    )
sb = pd.read_csv(BLOCK / "03_controlled_series/brecha_por_subperiodo.csv", **RT).query("modelo == 'K'")
orden = list(dict.fromkeys(sb.subperiodo))
for _, r in sb.iterrows():
    j = orden.index(r.subperiodo) + 1
    R(
        "K",
        r.desenlace,
        "brecha por subperiodo (%)",
        f"subperiodo {j:02d}",
        r.brecha_pct,
        r.brecha_ic_inf,
        r.brecha_ic_sup,
    )
    R(
        "P",
        r.desenlace,
        "brecha por subperiodo (%)",
        f"subperiodo {j:02d}",
        r.brecha_sin_control_pct,
        r.sin_control_ic_inf,
        r.sin_control_ic_sup,
    )
RE = pd.DataFrame(real)
assert not RE.duplicated(["modelo", "desenlace", "tipo", "clave"]).any()
PV = PL.rename(
    columns={
        "valor": "valor_placebo",
        "ic_inf": "placebo_ic_inf",
        "ic_sup": "placebo_ic_sup",
        "p": "p_placebo",
        "ventana": "ventana_placebo",
    }
).merge(RE, on=["modelo", "desenlace", "tipo", "clave"], how="left", validate="1:1")
PV["placebo_excluye_cero"] = np.where(
    PV.tipo.isin(["prueba conjunta", "coeficiente del control"]),
    PV.p_placebo < 0.05,
    (PV.placebo_ic_inf > 0) | (PV.placebo_ic_sup < 0),
)
PV["real_menos_placebo"] = PV.valor_real - PV.valor_placebo
PV = PV[
    [
        "placebo",
        "modelo",
        "desenlace",
        "tipo",
        "clave",
        "ventana_placebo",
        "valor_placebo",
        "placebo_ic_inf",
        "placebo_ic_sup",
        "p_placebo",
        "placebo_excluye_cero",
        "valor_real",
        "real_ic_inf",
        "real_ic_sup",
        "p_real",
        "real_menos_placebo",
        "alpha",
        "observado",
        "ajustado",
        "contrafactual",
        "n_semanas",
    ]
]
PV.to_csv(AQUI / "placebo_vs_real.csv", **Wk)
# ---------- crude placebo, weeks 1 to 45
W45 = T[T.semana <= 45]
AN = [2023, 2024, 2025]


def mat(g, d):
    v = {
        "lt1a": W45[f"{PRE[d]}_lt1a"],
        "1a": W45[f"{PRE[d]}_1a"],
        "2a4a": W45[f"{PRE[d]}_2a4a"],
        "1a4a": W45[f"{PRE[d]}_1a"] + W45[f"{PRE[d]}_2a4a"],
    }[g]
    return (
        pd.DataFrame({"semana": W45.semana, "anio": W45.anio, "y": v})
        .pivot(index="semana", columns="anio", values="y")
        .loc[range(1, 46), AN]
        .to_numpy(float)
    )


rngb = np.random.default_rng(SEED)


def indices(L):
    nb = int(np.ceil(45 / L))
    ini = rngb.integers(0, 45 - L + 1, size=(NREP, nb))
    return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :45]


IDX = {4: indices(4), 8: indices(8)}
GN = {"lt1a": "menores de 1 año", "1a": "1 año", "2a4a": "2 a 4 años", "1a4a": "1 a 4 años"}
cr = []
pv = lambda v: min(1.0, 2 * min((np.sum(v >= 1) + 1) / (NREP + 1), (np.sum(v <= 1) + 1) / (NREP + 1)))
for d in DES:
    for nom, (jn, jd) in [("2025/2024", (2, 1)), ("2024/2023", (1, 0))]:
        for L_ in (4, 8):
            ix = IDX[L_]
            rz = {g: mat(g, d)[:, jn].sum() / mat(g, d)[:, jd].sum() for g in GN}
            bz = {g: mat(g, d)[ix, jn].sum(axis=1) / mat(g, d)[ix, jd].sum(axis=1) for g in GN}
            for g in GN:
                fila = dict(
                    desenlace=d,
                    comparacion=nom,
                    bloque_semanas=L_,
                    grupo=GN[g],
                    razon_conteos=rz[g],
                    razon_ic_inf=q(bz[g])[0],
                    razon_ic_sup=q(bz[g])[1],
                    p_razon=pv(bz[g]),
                )
                if g != "lt1a":
                    rr = bz["lt1a"] / bz[g]
                    fila.update(
                        razon_de_razones_lt1a_sobre_grupo=rz["lt1a"] / rz[g],
                        rr_ic_inf=q(rr)[0],
                        rr_ic_sup=q(rr)[1],
                        p_razon_de_razones=pv(rr),
                    )
                cr.append(fila)
CR = pd.DataFrame(cr)
CR.to_csv(AQUI / "placebo_crudo.csv", **Wk)
print("outputs written to:", AQUI)
