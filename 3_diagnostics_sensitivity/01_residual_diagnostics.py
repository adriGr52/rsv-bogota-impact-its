"""Residual diagnostics of the main model (P) and of the model with the 2-to-4-year series as a covariate (Kc).

What it does
    Refits, for three weekly outcomes in infants under 1 year (general hospitalization, intensive care admission,
    outpatient visit), model P (negative binomial, offset log of live births) and model Kc (no offset, log of the
    weekly count of children aged 2 to 4 years as a covariate), only to obtain their residuals. It saves the weekly
    Pearson and deviance residuals, the autocorrelation and partial autocorrelation of the Pearson residuals (whole
    series and pre-intervention weeks), Ljung-Box tests, the observed-to-fitted ratio by calendar month of the
    pre-intervention weeks and by year, and a summary of the shape of the residuals.

Method and parameters
    Dispersion (alpha): moment estimator from a Poisson fit, sum((y - mu)^2 - y) / sum(mu^2).
    Autocorrelation: lags 1 to 26 and 52 (ACF without FFT; PACF with method "ywm"); 95% limits under independence,
    1.96 / sqrt(n). Ljung-Box test with 5, 10 and 20 lags.
    Shape: skewness, excess kurtosis and Shapiro-Wilk test of the deviance residuals; weeks with an absolute
    Pearson residual above 2 and above 3. No random numbers are used.

Columns of the analysis table that are used
    anio, semana, fec_inicio_SE, log_nv, tiempo_centrado, pre_post_RSVpreF, t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab,
    sin_52, cos_52, sin_26, cos_26, hosp_general_lt1a, uci_lt1a, consulta_ext_lt1a,
    hosp_general_2a4a, uci_2a4a, consulta_ext_2a4a.

Files read
    Only the analysis table.

Files written (in <out>/3_diagnostics_sensitivity/01_residual_diagnostics/)
    residuos_semanales.csv, acf_pacf.csv, ljung_box.csv, residuos_por_mes_periodo_previo.csv,
    residuos_por_anio.csv, forma_residuos.csv.

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import argparse
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Residual diagnostics of the main model and of the model with a control series as covariate."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
BLOCK = Path(ARGS.out) / "3_diagnostics_sensitivity"
AQUI = BLOCK / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
RT = dict(float_precision="round_trip")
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
X = np.column_stack([np.ones(n), T[COLS].to_numpy(float)])
pre = (T.pre_post_RSVpreF == 0).to_numpy()
fecha = pd.to_datetime(T.fec_inicio_SE)
mes = fecha.dt.month.to_numpy()
anio = T.anio.to_numpy()
MOD = {"P": "Modelo P (offset nacidos vivos)", "Kc": "Modelo Kc (2 a 4 años como covariable)"}
LAGS = list(range(1, 27)) + [52]
R = []
AC = []
LB = []
MES = []
AN = []
FO = []
for mo in MOD:
    for d in DES:
        y = T[f"{PRE[d]}_lt1a"].to_numpy(float)
        if mo == "P":
            Xm, off = X, T.log_nv.to_numpy(float)
        else:
            Xm, off = np.column_stack([X, np.log(T[f"{PRE[d]}_2a4a"].to_numpy(float))]), np.zeros(n)
        mu = sm.GLM(y, Xm, family=sm.families.Poisson(), offset=off).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        m = sm.GLM(y, Xm, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
        rp, rd, fit = np.asarray(m.resid_pearson), np.asarray(m.resid_deviance), np.asarray(m.fittedvalues)
        for i in range(n):
            R.append(
                dict(
                    modelo=mo,
                    desenlace=d,
                    anio=int(anio[i]),
                    semana=int(T.semana[i]),
                    fec_inicio_SE=T.fec_inicio_SE[i],
                    periodo="previo" if pre[i] else "posterior",
                    observado=y[i],
                    ajustado=fit[i],
                    residuo_pearson=rp[i],
                    residuo_desviacion=rd[i],
                )
            )
        for per, mk in [("serie completa (202 semanas)", np.ones(n, bool)), ("periodo previo (150 semanas)", pre)]:
            r = rp[mk]
            nn = len(r)
            a_ = acf(r, nlags=52, fft=False)
            p_ = pacf(r, nlags=52, method="ywm")
            lim = 1.96 / np.sqrt(nn)
            lb = acorr_ljungbox(r, lags=[5, 10, 20], return_df=True)
            for L in LAGS:
                AC.append(
                    dict(
                        modelo=mo,
                        desenlace=d,
                        periodo=per,
                        n=nn,
                        rezago=L,
                        acf=float(a_[L]),
                        pacf=float(p_[L]),
                        limite_95=lim,
                        acf_fuera=bool(abs(a_[L]) > lim),
                        pacf_fuera=bool(abs(p_[L]) > lim),
                    )
                )
            for L in (5, 10, 20):
                LB.append(
                    dict(
                        modelo=mo,
                        desenlace=d,
                        periodo=per,
                        n=nn,
                        rezagos=L,
                        Q=float(lb.lb_stat[L]),
                        p=float(lb.lb_pvalue[L]),
                    )
                )
        for k in range(1, 13):
            mk = pre & (mes == k)
            MES.append(
                dict(
                    modelo=mo,
                    desenlace=d,
                    mes=k,
                    n_semanas=int(mk.sum()),
                    media_residuo_pearson=float(rp[mk].mean()),
                    observado=float(y[mk].sum()),
                    ajustado=float(fit[mk].sum()),
                    razon_obs_ajustado=float(y[mk].sum() / fit[mk].sum()),
                )
            )
        for an in (2023, 2024, 2025, 2026):
            for per, mk in [("previo", pre & (anio == an)), ("posterior", ~pre & (anio == an))]:
                if mk.sum():
                    AN.append(
                        dict(
                            modelo=mo,
                            desenlace=d,
                            anio=an,
                            periodo=per,
                            n_semanas=int(mk.sum()),
                            media_residuo_pearson=float(rp[mk].mean()),
                            razon_obs_ajustado=float(y[mk].sum() / fit[mk].sum()),
                        )
                    )
        g2 = np.where(np.abs(rp) > 2)[0]
        g3 = np.where(np.abs(rp) > 3)[0]
        sem = lambda ix: "; ".join(f"SE {int(T.semana[i])}/{int(anio[i])} ({rp[i]:+.1f})" for i in ix)
        FO.append(
            dict(
                modelo=mo,
                desenlace=d,
                alpha=alpha,
                dispersion_pearson_chi2_gl=float(m.pearson_chi2 / m.df_resid),
                asimetria_residuos_desviacion=float(stats.skew(rd)),
                exceso_curtosis_residuos_desviacion=float(stats.kurtosis(rd)),
                shapiro_p=float(stats.shapiro(rd).pvalue),
                n_abs_pearson_mayor_2=len(g2),
                pct_mayor_2=100 * len(g2) / n,
                n_abs_pearson_mayor_3=len(g3),
                semanas_mayor_3=sem(g3),
                semanas_mayor_2=sem(g2),
                n_mayor_2_previo=int(pre[g2].sum()),
                n_mayor_2_posterior=int((~pre[g2]).sum()),
            )
        )
Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
R = pd.DataFrame(R)
AC = pd.DataFrame(AC)
LB = pd.DataFrame(LB)
MES = pd.DataFrame(MES)
AN = pd.DataFrame(AN)
FO = pd.DataFrame(FO)
R.to_csv(AQUI / "residuos_semanales.csv", **Wk)
AC.to_csv(AQUI / "acf_pacf.csv", **Wk)
LB.to_csv(AQUI / "ljung_box.csv", **Wk)
MES.to_csv(AQUI / "residuos_por_mes_periodo_previo.csv", **Wk)
AN.to_csv(AQUI / "residuos_por_anio.csv", **Wk)
FO.to_csv(AQUI / "forma_residuos.csv", **Wk)
print("outputs written to:", AQUI)
