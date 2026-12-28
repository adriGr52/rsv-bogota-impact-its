"""Model of infants under 1 year with a non-eligible age group as a covariate: block bootstrap, placebo in time,
gap by stretch and out-of-sample forecast.

What it does
    Fits nine models per weekly outcome (hospitalization, intensive care, outpatient visits) for infants under 1 year:
    - Kc+C, Kc+C1, Kc+C14: counts without offset, with the log of the weekly count of the group (2 to 4 years, 12 to
      23 months, 1 to 4 years) as a regressor with a free coefficient;
    - LN+C1, LN+C, LN+C14 and L52+C1, L52+C, L52+C14: rate models (LN: offset log of the live births of the week;
      L52: offset log of the 52-week birth cohort) with the log of the weekly rate of the group (events of the group /
      its cohort) as a regressor.
    The covariate is contemporaneous, not centred and not lagged; the counterfactual sets the four intervention terms
    to zero and leaves the covariate at its observed values; in the bootstrap the covariate stays fixed.
    For every model: coefficient of the covariate, RRR of the main window with intervals from coefficient draws and
    from the residual block bootstrap, the two placebos in time (150 weeks before the first intervention), the gap by
    stretch (hospitalization; real and placebo), the out-of-sample forecast, and a table of real against placebo
    next to the model without covariate and the direct comparison between groups.

Method and parameters
    Negative binomial GLM, log link, moment estimate of alpha from a Poisson fit, two Fourier pairs, Newey-West
    covariance with 5 lags; 1,000 multivariate normal draws of the coefficients (seed 20260604, one generator per
    model). Residual block bootstrap: Pearson residuals in circular blocks of 8 weeks (4 and 13 as sensitivity in
    hospitalization), 2,000 replicates, model and alpha refitted in every replicate. Forecast: linear trend, two
    Fourier pairs and the observed covariate; prediction interval simulated from the negative binomial (seed
    20260605). Intervals: 2.5th and 97.5th percentiles. The refits are distributed over min(10, CPU count - 2) worker
    processes (at least 1), each with one numerical thread; the results do not depend on the number of processes.

Columns used
    Analysis table: anio, semana, fec_inicio_SE, nv_semanales, log_nv, tiempo_centrado, pre_post_RSVpreF,
    t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, and the weekly counts
    hosp_general_*, uci_* and consulta_ext_* with suffixes lt1a, 1a and 2a4a.
    Cohort denominators: anio, semana, nv_semana, den_menores_1a, den_12a23m, den_2a4a, den_1a4a.

Reads
    --data          weekly analysis table (CSV)
    <out>/0_cohort_denominators/01_cohort_denominators/denominadores_cohorte_semanales.csv
    <out>/4_rates_and_bootstrap/02_block_bootstrap_five_series/rrr_bootstrap.csv, diferencia_entre_grupos.csv and
        brecha_por_tramo.csv
    <out>/4_rates_and_bootstrap/03_placebo_and_forecast_rates/placebo_tasas.csv,
        placebo_diferencia_entre_grupos.csv and placebo_por_tramo.csv

Writes, in <out>/4_rates_and_bootstrap/04_non_eligible_group_as_covariate/
    covariable_coeficientes.csv, covariable_impacto.csv, covariable_placebo.csv, covariable_por_tramo.csv,
    covariable_pronostico.csv, covariable_vs_real.csv

The analysis table has one row per epidemiological week (aggregated counts) and is not distributed with the code.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys, io
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.tsa.stattools import acf
from scipy import stats


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Model of infants under 1 year with a non-eligible age group as a covariate."
    )
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


def _trabajo(arg):
    """Refits the same specification in every replicate (X and off are those of the series). State: 0 fitted; 1 non-positive alpha; 2 the negative binomial does not converge; 3 numerical error (its type is kept)."""
    clave, Xm, o, ys = arg
    X, off = Xm, o

    def ajustar(y):
        mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        return (
            sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit() if alpha > 0 else None
        ), alpha

    aj = ajustar
    R = ys.shape[0]
    BB = np.full((R, Xm.shape[1]), np.nan)
    al = np.full(R, np.nan)
    est = np.zeros(R, dtype=np.int8)
    exc = []
    for r in range(R):
        try:
            mr, ar = aj(ys[r])
        except (ValueError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            est[r] = 3
            exc.append(type(e).__name__)
            continue
        al[r] = ar
        if mr is None:
            est[r] = 1
            continue
        if not mr.converged:
            est[r] = 2
            continue
        BB[r] = np.asarray(mr.params)
    return clave, BB, al, est, exc


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    a_ = read_args()
    procesos = max(1, min(10, (os.cpu_count() or 2) - 2))
    RT = dict(float_precision="round_trip")
    U8 = dict(encoding="utf-8-sig")
    SEED = 20260604
    N_BOOT = 1000
    NLAGS = 5
    NREP = 2000
    NR = NREP
    Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")

    def sale(nombre):
        p = AQUI / nombre
        return p

    def guardar(df, nombre):
        df.to_csv(sale(nombre), **Wk)

    DES = ["hospitalizacion", "uci", "consulta"]
    CONT = ["C1", "C", "C14"]
    HOSP = "hospitalizacion"
    MODS = [("Kc", "C"), ("Kc", "C1"), ("Kc", "C14")] + [(gl, gc) for gl in ("LN", "L52") for gc in CONT]
    MN = lambda mo: f"{mo[0]}+{mo[1]}"
    SC = {"Kc": "LN", "LN": "LN", "L52": "L52"}
    BLOCK = Path(a_.out) / "4_rates_and_bootstrap"
    AQUI = BLOCK / Path(__file__).stem
    AQUI.mkdir(parents=True, exist_ok=True)
    B38 = BLOCK / "02_block_bootstrap_five_series"
    B39 = BLOCK / "03_placebo_and_forecast_rates"
    fT = Path(a_.data)
    fD = Path(a_.out) / "0_cohort_denominators" / "01_cohort_denominators" / "denominadores_cohorte_semanales.csv"
    fRB = B38 / "rrr_bootstrap.csv"
    fDG = B38 / "diferencia_entre_grupos.csv"
    fBT = B38 / "brecha_por_tramo.csv"
    fPT9 = B39 / "placebo_tasas.csv"
    fPD9 = B39 / "placebo_diferencia_entre_grupos.csv"
    fPR9 = B39 / "placebo_por_tramo.csv"

    def rd(p, **kw):
        return pd.read_csv(p, **{**RT, **U8, **kw})

    # ---------- common data
    TF = rd(fT)
    nF = len(TF)
    TF["fecha"] = pd.to_datetime(TF.fec_inicio_SE)
    DEN = rd(fD)
    assert (
        (DEN.anio.to_numpy() == TF.anio.to_numpy()).all()
        and (DEN.semana.to_numpy() == TF.semana.to_numpy()).all()
        and (DEN.nv_semana.to_numpy() == TF.nv_semanales.to_numpy()).all()
    ), "the cohort denominators are not aligned with the analysis table"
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
    XF = np.column_stack([np.ones(nF), TF[COLS].to_numpy(float)])
    aF, sF = TF.anio.to_numpy(), TF.semana.to_numpy()
    postF = ((aF == 2025) & (sF >= 47)) | (aF == 2026)
    preF = ~postF
    assert (postF == (TF.pre_post_RSVpreF == 1).to_numpy()).all()
    YSF = {
        "L": {d: TF[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES},
        "C1": {d: TF[f"{PRE[d]}_1a"].to_numpy(float) for d in DES},
        "C": {d: TF[f"{PRE[d]}_2a4a"].to_numpy(float) for d in DES},
    }
    YSF["C14"] = {d: YSF["C1"][d] + YSF["C"][d] for d in DES}
    DVF = {
        "L52": DEN.den_menores_1a.to_numpy(float),
        "C1": DEN.den_12a23m.to_numpy(float),
        "C": DEN.den_2a4a.to_numpy(float),
        "C14": DEN.den_1a4a.to_numpy(float),
        "LN": TF.nv_semanales.to_numpy(float),
    }
    OFFF = {"L52": np.log(DVF["L52"]), "LN": TF.log_nv.to_numpy(float), "Kc": np.zeros(nF)}
    NOMG = {"C1": "12 a 23 meses", "C": "2 a 4 años", "C14": "1 a 4 años"}
    DNOM = {
        "L52": "cohorte de 52 semanas (t-52 a t-1)",
        "LN": "NV de la semana (Modelo P)",
        "Kc": "sin offset (conteos)",
    }

    def descr(mo):
        return (
            f"Kc: conteo de menores de 1 año, sin offset, con log(conteo de {NOMG[mo[1]]}) como covariable"
            if mo[0] == "Kc"
            else f"tasa de menores de 1 año, offset log({DNOM[mo[0]]}), con log(tasa de {NOMG[mo[1]]}) como covariable"
        )

    def covar(mo, d, full=True):
        """Kc: log of the weekly count of the group. Rate models: log(events of the group / its cohort). Not centred, not lagged."""
        c = YSF[mo[1]][d]
        v = np.log(c) if mo[0] == "Kc" else np.log(c / DVF[mo[1]])
        return v if full else v[: int(preF.sum())]

    # weeks in which the covariate could not be computed (zero events of the group)
    CEROS = {(g, d): int((YSF[g][d] == 0).sum()) for g in CONT for d in DES}
    if sum(CEROS.values()) > 0:
        sys.exit("there are weeks with zero events of a group: the covariate cannot be computed")
    # the 150 weeks before the first intervention, used for the placebo and for the forecast
    T = TF[TF.pre_post_RSVpreF == 0].reset_index(drop=True)
    n = len(T)
    a, s = T.anio.to_numpy(), T.semana.to_numpy()
    t = np.arange(n, dtype=float)
    YL = {d: YSF["L"][d][:n] for d in DES}
    OFF = {k: v[:n] for k, v in OFFF.items()}
    # ---------- model functions: 202-week fit and impact; placebo design, fit and impact; forecast fit; fit without covariate
    q = lambda v: np.quantile(v, [0.025, 0.975])

    def ajustar(y, Xm, off):
        mu = sm.GLM(y, Xm, family=sm.families.Poisson(), offset=off).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        assert alpha > 0, "non-positive moment estimate of alpha"
        m = sm.GLM(y, Xm, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
        return m, np.asarray(cov_hac(m, nlags=NLAGS)), np.asarray(m.params), alpha

    def impacto(y, fit, cf, fb, cb, Xm, Xmc, vc, mk):
        O, A_, C_ = float(y[mk].sum()), float(fit[mk].sum()), float(cf[mk].sum())
        Ab, Cb = fb[:, mk].sum(axis=1), cb[:, mk].sum(axis=1)
        e1b, r1b, e2b, r2b = Cb - O, 100 * (Cb - O) / Cb, Cb - Ab, 100 * (1 - Ab / Cb)
        g = (fit[mk] @ Xm[mk]) / A_ - (cf[mk] @ Xmc[mk]) / C_
        sd = float(np.sqrt(g @ vc @ g))
        lr = np.log(A_ / C_)
        return dict(
            n_semanas=int(mk.sum()),
            observado=O,
            ajustado=A_,
            contrafactual=C_,
            contrafactual_ic_inf=q(Cb)[0],
            contrafactual_ic_sup=q(Cb)[1],
            diferencia_vs_observado=C_ - O,
            diferencia_vs_observado_ic_inf=q(e1b)[0],
            diferencia_vs_observado_ic_sup=q(e1b)[1],
            RRR_vs_observado=100 * (C_ - O) / C_,
            RRR_vs_observado_ic_inf=q(r1b)[0],
            RRR_vs_observado_ic_sup=q(r1b)[1],
            diferencia_modelado=C_ - A_,
            diferencia_modelado_ic_inf=q(e2b)[0],
            diferencia_modelado_ic_sup=q(e2b)[1],
            RRR_modelado=100 * (1 - A_ / C_),
            RRR_modelado_ic_inf=q(r2b)[0],
            RRR_modelado_ic_sup=q(r2b)[1],
            RRR_modelado_delta_ic_inf=100 * (1 - np.exp(lr + 1.96 * sd)),
            RRR_modelado_delta_ic_sup=100 * (1 - np.exp(lr - 1.96 * sd)),
            z_log_razon=lr / sd,
            p_log_razon=float(2 * stats.norm.sf(abs(lr / sd))),
        )

    ajustar33, impacto33 = ajustar, impacto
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

    diseno34, ajustar34, impacto34 = diseno, ajustar, impacto

    def ajustar(y, X, off, tr):
        mu = sm.GLM(y[tr], X[tr], family=sm.families.Poisson(), offset=off[tr]).fit().mu
        alpha = np.sum((y[tr] - mu) ** 2 - y[tr]) / np.sum(mu**2)
        assert alpha > 0, "non-positive moment estimate of alpha"
        m = sm.GLM(y[tr], X[tr], family=sm.families.NegativeBinomial(alpha=alpha), offset=off[tr]).fit()
        return np.asarray(m.params), np.asarray(cov_hac(m, nlags=NLAGS)), alpha

    ajustar35 = ajustar

    def ajustar(y, X, off):
        mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        assert alpha > 0, "non-positive moment estimate of alpha"
        return sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(), alpha

    ajustar44 = ajustar
    # calendar periods and stretches over the 202 weeks (the names a, s and n of this function are those of the full series)
    mieF = TF.fecha + pd.Timedelta(days=3)

    def periodos(a, s, mes, am, n, post, pre):
        MES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
        MES_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        se_rango = lambda y, i, j: (a == y) & (s >= i) & (s <= j)
        PER = []
        for Y, M in [(2025, 11), (2025, 12)] + [(2026, m_) for m_ in range(1, 12)]:
            obj = post & (am == Y) & (mes == M)
            extra = (s >= 47) if (Y, M) == (2025, 11) else (s <= 45) if (Y, M) == (2026, 11) else np.ones(n, bool)
            parcial = (Y, M) in ((2025, 11), (2026, 11))
            refs = {
                str(y): pre & (am == y) & (mes == M) & extra
                for y in ((2023, 2024) if Y == 2025 else (2023, 2024, 2025))
            }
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
        return PER, se_rango

    PER47, se_rango = periodos(aF, sF, mieF.dt.month.to_numpy(), mieF.dt.year.to_numpy(), nF, postF, preF)
    PER = {p["clave"]: p for p in PER47}
    TRR = [("T1a", "SE 47 a 53 de 2025", se_rango(2025, 47, 53)), ("T1b", "SE 1 a 8 de 2026", se_rango(2026, 1, 8))] + [
        (k, PER[k]["es"], PER[k]["obj"]) for k in ("T2", "T3", "T4")
    ]
    assert (
        np.sum([m_ for _, _, m_ in TRR], axis=0) == postF
    ).all(), "the real stretches do not add up to the main window"
    se = lambda y_, i, j: (a == y_) & (s >= i) & (s <= j)
    TRP = [
        ("P1a", "T1a", "SE 47 a 52 de 2024", se(2024, 47, 53)),
        ("P1b", "T1b", "SE 1 a 8 de 2025", se(2025, 1, 8)),
        ("P2", "T2", "SE 9 a 17 de 2025", se(2025, 9, 17)),
        ("P3", "T3", "SE 18 a 35 de 2025", se(2025, 18, 35)),
        ("P4", "T4", "SE 36 a 46 de 2025", se(2025, 36, 46)),
    ]
    V1 = [
        ("a", "SE 47/2024 a SE 46/2025", geq((2024, 47))),
        ("b", "SE 1 a SE 45 de 2025", (a == 2025) & (s <= 45)),
        ("c", "SE 47/2024 a SE 31/2025", geq((2024, 47)) & ~((a == 2025) & (s > 31))),
    ]
    VP1 = V1[0][2]
    V2 = [("a", "SE 27/2024 a SE 26/2025", geq((2024, 27)) & ~((a == 2025) & (s > 26)))]
    VP2 = V2[0][2]
    assert (
        np.sum([m_ for _, _, _, m_ in TRP], axis=0) == VP1
    ).all(), "the placebo stretches do not add up to the placebo window"
    VENT = "SE 47/2025 a SE 45/2026 (principal)"

    def cero4(Xm, nm):
        Xc = Xm.copy()
        for z in ZERO:
            Xc[:, nm.index(z)] = 0
        return Xc

    def indices_bloques(n_, LL=(8,)):
        """Indices of the circular blocks: one generator with the seed per block length; one matrix per outcome (hospitalization, intensive care, outpatient)."""
        out = {}
        for L in LL:
            rngb = np.random.default_rng(SEED)
            nb_ = int(np.ceil(n_ / L))
            for d in DES:
                ini = rngb.integers(0, n_, size=(NREP, nb_))
                idx = ((ini[:, :, None] + np.arange(L)[None, None, :]) % n_).reshape(NREP, nb_ * L)[:, :n_]
                out[(d, L)] = idx[:NR]
        return out

    def bootstrap(FITS, MASKS, pool):
        """Series of every replicate, refit in the worker processes and sums by mask. Every entry of FITS brings its index matrix; X (with the covariate) does not change."""
        keys = list(FITS)
        rep = lambda k: np.rint(
            np.maximum(0, FITS[k]["fit"][None, :] + FITS[k]["rp"][FITS[k]["idx"]] * FITS[k]["sd"][None, :])
        )
        gen = ((k, FITS[k]["X"], FITS[k]["off"], rep(k)) for k in keys)
        RAW = {}
        for clave, BB, al, est, exc in pool.imap_unordered(_trabajo, gen):
            RAW[clave] = (BB, al, est, exc)
        out = {}
        for k in keys:
            A = FITS[k]
            ys = rep(k)
            BB, al, est, exc = RAW[k]
            ok = est == 0
            cbb = np.exp(A["Xc"] @ BB.T + A["off"][:, None]).T
            out[k] = dict(
                ok=ok,
                est=est,
                al=al,
                exc=exc,
                Ob={m_: ys[:, mk].sum(axis=1) for m_, mk in MASKS.items()},
                Cb={m_: cbb[:, mk].sum(axis=1) for m_, mk in MASKS.items()},
                O={m_: float(A["y"][mk].sum()) for m_, mk in MASKS.items()},
                C={m_: float(A["cf"][mk].sum()) for m_, mk in MASKS.items()},
            )
        return out

    def pv(v, nulo):
        B_ = len(v)
        return float(min(1.0, 2 * min((np.sum(v >= nulo) + 1) / (B_ + 1), (np.sum(v <= nulo) + 1) / (B_ + 1))))

    dentro = lambda lo, c, hi: bool(lo <= c <= hi)
    cero = lambda lo, hi: bool(lo <= 0 <= hi)

    def est_rrr(B, m_="VP"):
        """RRR of the window m_ with its bootstrap intervals (observed varying and observed fixed), p-values and count of replicates."""
        ok = B["ok"]
        O, C_ = B["O"][m_], B["C"][m_]
        Ob, Cb = B["Ob"][m_][ok], B["Cb"][m_][ok]
        rr = 100 * (C_ - O) / C_
        var = 100 * (1 - Ob / Cb)
        fij = 100 * (1 - O / Cb)
        est = B["est"]
        return dict(
            observado=O,
            contrafactual=C_,
            evitados=C_ - O,
            RRR=rr,
            boot_obsvariable_inf=q(var)[0],
            boot_obsvariable_sup=q(var)[1],
            boot_obsfijo_inf=q(fij)[0],
            boot_obsfijo_sup=q(fij)[1],
            mediana_replicas_obsvariable=float(np.median(var)),
            mediana_replicas_obsfijo=float(np.median(fij)),
            p_obsvariable=pv(var, 0),
            p_obsfijo=pv(fij, 0),
            replicas=len(ok),
            replicas_validas=int(ok.sum()),
            replicas_sin_ajuste=int((~ok).sum()),
            sin_ajuste_alpha_no_positivo=int((est == 1).sum()),
            sin_ajuste_no_converge=int((est == 2).sum()),
            sin_ajuste_error_numerico=int((est == 3).sum()),
            mas_de_20_sin_ajuste=bool((~ok).sum() > 20),
        )

    NOMC = {
        "tiempo_centrado": "tendencia_previa",
        "pre_post_RSVpreF": "nivel_corte1",
        "t_postRSVpreF": "tendencia_corte1",
        "pre_post_Nirsevimab": "nivel_corte2",
        "t_postNirsevimab": "tendencia_corte2",
    }
    NOM34 = {
        "tiempo_centrado": "tendencia previa (beta1)",
        "pre_post_RSVpreF": "nivel 1er corte (beta2)",
        "t_postRSVpreF": "tendencia 1er corte (beta3)",
        "pre_post_Nirsevimab": "nivel 2º corte (beta4)",
        "t_postNirsevimab": "tendencia 2º corte (beta5)",
    }

    def armar(y, Xm, nm, off, ajustar_, rng):
        """One fit with covariate: coefficients, joint Wald test of the four intervention terms, fitted and counterfactual series and coefficient draws (from the generator of the model)."""
        Xc = cero4(Xm, nm)
        m, vc, beta, alpha = ajustar_(y, Xm, off)
        sd_ = np.sqrt(np.diag(vc))
        bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
        fit = np.exp(Xm @ beta + off)
        cf = np.exp(Xc @ beta + off)
        fb = np.exp(Xm @ bb.T + off[:, None]).T
        cb = np.exp(Xc @ bb.T + off[:, None]).T
        co = {}
        for k in NOM34:
            i = nm.index(k)
            b, e_ = float(beta[i]), float(sd_[i])
            co[k] = (
                100 * (np.exp(b) - 1),
                100 * (np.exp(b - 1.96 * e_) - 1),
                100 * (np.exp(b + 1.96 * e_) - 1),
                float(2 * stats.norm.sf(abs(b / e_))),
            )
        ix = [nm.index(z) for z in ZERO]
        W = float(beta[ix] @ np.linalg.solve(vc[np.ix_(ix, ix)], beta[ix]))
        pW = float(stats.chi2.sf(W, 4))
        j = nm.index("log_control")
        bj, sj = float(beta[j]), float(sd_[j])
        cc = dict(
            coef=bj,
            se=sj,
            ic_inf=bj - 1.96 * sj,
            ic_sup=bj + 1.96 * sj,
            p_igual_0=float(2 * stats.norm.sf(abs(bj / sj))),
            p_igual_1=float(2 * stats.norm.sf(abs((bj - 1) / sj))),
        )
        rp = np.asarray(m.resid_pearson)
        sdr = np.sqrt(fit + alpha * fit**2)
        return dict(
            y=y,
            X=Xm,
            Xc=Xc,
            names=nm,
            off=off,
            m=m,
            alpha=float(alpha),
            beta=beta,
            vc=vc,
            fit=fit,
            cf=cf,
            fb=fb,
            cb=cb,
            rp=rp,
            sd=sdr,
            coef=co,
            cov=cc,
            W=W,
            pW=pW,
            aic=float(m.aic),
            acf1=float(acf(rp, nlags=8, fft=False)[1]),
            converge=bool(m.converged),
            sin_na=bool(not (np.isnan(beta).any() or np.isnan(vc).any() or np.isnan(bb).any())),
        )

    # ---------- fits with the 202 weeks, and models without covariate of LN and L52
    FR = {}
    for mo in MODS:
        rng = np.random.default_rng(SEED)
        for d in DES:
            FR[(mo, d)] = armar(
                YSF["L"][d], np.column_stack([XF, covar(mo, d)]), names + ["log_control"], OFFF[mo[0]], ajustar33, rng
            )
    F0 = {}
    for g in ("LN", "L52"):
        for d in DES:
            y = YSF["L"][d]
            o = OFFF[g]
            Xc = cero4(XF, names)
            m, alpha = ajustar44(y, XF, o)
            beta = np.asarray(m.params)
            fit = np.exp(XF @ beta + o)
            cf = np.exp(Xc @ beta + o)
            rp = np.asarray(m.resid_pearson)
            sdr = np.sqrt(fit + alpha * fit**2)
            F0[(g, d)] = dict(
                y=y,
                X=XF,
                Xc=Xc,
                names=names,
                off=o,
                alpha=float(alpha),
                beta=beta,
                fit=fit,
                cf=cf,
                rp=rp,
                sd=sdr,
                aic=float(m.aic),
            )
    IDXF = indices_bloques(nF, (8, 4, 13))
    IDX150 = indices_bloques(n)
    impR = lambda A: impacto33(A["y"], A["fit"], A["cf"], A["fb"], A["cb"], A["X"], A["Xc"], A["vc"], postF)

    # ---------- placebo fits (150 weeks)
    def placebo_fits(c1, c2):
        Xp, nmp = diseno34(c1, c2)[:2]
        F = {}
        for mo in MODS:
            rng = np.random.default_rng(SEED)
            for d in DES:
                F[(mo, d)] = armar(
                    YL[d], np.column_stack([Xp, covar(mo, d, False)]), nmp + ["log_control"], OFF[mo[0]], ajustar34, rng
                )
        return F

    FP1 = placebo_fits((2024, 47), (2025, 9))
    FP2 = placebo_fits((2024, 27), (2024, 42))
    impP = lambda A, mk: impacto34(A["y"], A["fit"], A["cf"], A["fb"], A["cb"], A["X"], A["Xc"], A["vc"], mk)
    # ---------- out-of-sample forecast: (A) fit up to week 46/2024; (B) each year left out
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
    trA = ~geq((2024, 47))
    teA = geq((2024, 47))
    VA = [
        ("a", "SE 47/2024 a SE 46/2025", teA),
        ("b", "SE 1 a SE 45 de 2025", (a == 2025) & (s <= 45)),
        ("c", "SE 47/2024 a SE 31/2025", teA & ~((a == 2025) & (s > 31))),
    ]
    SA = [("SE 47-52/2024", (a == 2024) & (s >= 47))] + [
        (f"SE {i}-{j}/2025", (a == 2025) & (s >= i) & (s <= j))
        for i, j in [(1, 4), (5, 8), (9, 13), (14, 17), (18, 22), (23, 26), (27, 31), (32, 35), (36, 40), (41, 45)]
    ]
    pf = []
    pcob = []

    def error_total(mo, d, ejercicio, tipo, vn, y, pred, pb, mk, extra):
        """Error of the forecast total over the weeks in mk, with its interval from the coefficient draws."""
        O, Pr = float(y[mk].sum()), float(pred[mk].sum())
        eb = 100 * (O / pb[:, mk].sum(axis=1) - 1)
        e = 100 * (O / Pr - 1)
        pf.append(
            dict(
                modelo=MN(mo),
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
                **extra,
            )
        )

    for mo in MODS:
        rng = np.random.default_rng(SEED)
        rng2 = np.random.default_rng(SEED + 1)
        for d in DES:
            y = YL[d]
            off = OFF[mo[0]]
            X = np.column_stack([XB, covar(mo, d, False)])
            beta, vc, alpha = ajustar35(y, X, off, trA)
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            pred = np.exp(X @ beta + off)
            pb = np.exp(X @ bb.T + off[:, None]).T
            for cod, vn, mk in VA:
                error_total(
                    mo,
                    d,
                    "pronóstico 2025",
                    "ventana",
                    vn,
                    y,
                    pred,
                    pb,
                    mk,
                    dict(clave=cod, alpha=alpha, n_ajuste=int(trA.sum()), coef_covariable=float(beta[-1])),
                )
            for j, (vn, mk) in enumerate(SA, 1):
                error_total(
                    mo,
                    d,
                    "pronóstico 2025",
                    "subperiodo",
                    vn,
                    y,
                    pred,
                    pb,
                    mk,
                    dict(
                        clave=f"subperiodo {j:02d}",
                        alpha=alpha,
                        n_ajuste=int(trA.sum()),
                        coef_covariable=float(beta[-1]),
                    ),
                )
            lo, hi = np.quantile(pb[:, teA], [0.025, 0.975], axis=0)
            mu_b = pb[:, teA]
            lam = rng2.gamma(shape=1 / alpha, scale=alpha * mu_b)
            ysim = rng2.poisson(lam)
            plo, phi = np.quantile(ysim, [0.025, 0.975], axis=0)
            yo = y[teA]
            pr = pred[teA]
            mape = float(np.mean(np.abs(yo - pr) / pr) * 100)
            c1 = float(np.mean((yo >= lo) & (yo <= hi)) * 100)
            c2 = float(np.mean((yo >= plo) & (yo <= phi)) * 100)
            pcob.append(
                dict(
                    modelo=MN(mo),
                    desenlace=d,
                    alpha=alpha,
                    n_ajuste=int(trA.sum()),
                    n_pronostico=int(teA.sum()),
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
        for an in (2023, 2024, 2025):
            rng = np.random.default_rng(SEED)
            te_ = a == an
            tr_ = ~te_
            for d in DES:
                y = YL[d]
                off = OFF[mo[0]]
                X = np.column_stack([XB, covar(mo, d, False)])
                beta, vc, alpha = ajustar35(y, X, off, tr_)
                bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
                pred = np.exp(X @ beta + off)
                pb = np.exp(X @ bb.T + off[:, None]).T
                error_total(
                    mo,
                    d,
                    f"año excluido {an}",
                    "año",
                    f"año {an} completo" + (" (hasta SE 46)" if an == 2025 else ""),
                    y,
                    pred,
                    pb,
                    te_,
                    dict(clave="año", alpha=alpha, n_ajuste=int(tr_.sum()), coef_covariable=float(beta[-1])),
                )
                error_total(
                    mo,
                    d,
                    f"año excluido {an}",
                    "SE 1-45",
                    f"SE 1 a SE 45 de {an}",
                    y,
                    pred,
                    pb,
                    te_ & (s <= 45),
                    dict(clave="SE 1-45", alpha=alpha, n_ajuste=int(tr_.sum()), coef_covariable=float(beta[-1])),
                )
    PF = pd.DataFrame(pf)
    PCOB = pd.DataFrame(pcob)
    po = []
    for mo in MODS:
        for d in DES:
            x = PF[(PF.modelo == MN(mo)) & (PF.desenlace == d)]
            A1 = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "ventana")].set_index("clave")
            B_ = x[x.ejercicio.str.startswith("año excluido")]
            todos = list(A1.error_pct) + list(B_.error_pct)
            mx = float(np.max(np.abs(todos)))
            sub = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "subperiodo")]
            cb_ = PCOB[(PCOB.modelo == MN(mo)) & (PCOB.desenlace == d)].iloc[0]
            f_ = dict(
                modelo=MN(mo),
                menores_1a=mo[0],
                grupo=mo[1],
                descripcion=descr(mo),
                desenlace=d,
                A_error_52_semanas=A1.error_pct["a"],
                A_52_ic_inf=A1.error_ic_inf["a"],
                A_52_ic_sup=A1.error_ic_sup["a"],
                A_error_SE1_45=A1.error_pct["b"],
                A_SE1_45_ic_inf=A1.error_ic_inf["b"],
                A_SE1_45_ic_sup=A1.error_ic_sup["b"],
                A_error_hasta_SE31=A1.error_pct["c"],
                A_SE31_ic_inf=A1.error_ic_inf["c"],
                A_SE31_ic_sup=A1.error_ic_sup["c"],
            )
            for an in (2023, 2024, 2025):
                for k, et in [("año", "anio"), ("SE 1-45", "SE1_45")]:
                    r = B_[(B_.ejercicio == f"año excluido {an}") & (B_.clave == k)].iloc[0]
                    f_[f"B_error_{an}_{et}"] = r.error_pct
                    f_[f"B_{an}_{et}_ic_inf"] = r.error_ic_inf
                    f_[f"B_{an}_{et}_ic_sup"] = r.error_ic_sup
            f_.update(
                MAPE_semanal_pct=cb_.MAPE_semanal_pct,
                sesgo_semanal_medio_pct=cb_.sesgo_semanal_medio_pct,
                cobertura_banda_media_95_pct=cb_.cobertura_banda_media_95_pct,
                cobertura_intervalo_prediccion_95_pct=cb_.cobertura_intervalo_prediccion_95_pct,
                semanas_por_encima_prediccion=cb_.semanas_por_encima_prediccion,
                semanas_por_debajo_prediccion=cb_.semanas_por_debajo_prediccion,
                alpha_A=cb_.alpha,
                coef_covariable_A=A1.coef_covariable["a"],
                maximo_error_absoluto_totales_pct=mx,
                maximo_error_absoluto_subperiodos_pct=float(sub.error_pct.abs().max()),
            )
            po.append(f_)
    PO = pd.DataFrame(po)
    # ---------- block bootstrap of the models with covariate (202 weeks)
    pool = mp.Pool(procesos)
    MKR = {"VP": postF}
    MKR.update({k: m_ for k, _, m_ in TRR})
    KR = [(mo, d, 8) for mo in MODS for d in DES] + [(mo, HOSP, L) for mo in MODS for L in (4, 13)]
    FB = {k: dict(**FR[(k[0], k[1])], idx=IDXF[(k[1], k[2])]) for k in KR}
    BR = bootstrap(FB, MKR, pool)
    RB38 = rd(fRB)
    RBi = RB38.set_index(["serie", "especificacion", "desenlace", "bloque_semanas"])
    DGi = rd(fDG).set_index(["menores_1a", "grupo", "especificacion", "desenlace", "bloque_semanas"])

    # ---------- models with covariate, 202 weeks
    co = []
    for mo in MODS:
        for d in DES:
            A = FR[(mo, d)]
            f_ = dict(
                modelo=MN(mo),
                menores_1a=mo[0],
                grupo=mo[1],
                descripcion=descr(mo),
                covariable=(
                    "log del conteo semanal del grupo"
                    if mo[0] == "Kc"
                    else "log de la tasa semanal del grupo (eventos / cohorte)"
                ),
                desenlace=d,
                n=nF,
                coef_covariable=A["cov"]["coef"],
                coef_se_NW=A["cov"]["se"],
                coef_ic_inf=A["cov"]["ic_inf"],
                coef_ic_sup=A["cov"]["ic_sup"],
                p_coef_igual_0=A["cov"]["p_igual_0"],
                p_coef_igual_1=A["cov"]["p_igual_1"],
            )
            for k, nk in NOMC.items():
                v = A["coef"][k]
                f_.update({f"{nk}_pct": v[0], f"{nk}_ic_inf": v[1], f"{nk}_ic_sup": v[2], f"{nk}_p": v[3]})
            a0 = F0[(mo[0], d)]["aic"] if mo[0] != "Kc" else np.nan
            f_.update(
                alpha=A["alpha"],
                AIC=A["aic"],
                AIC_sin_covariable=a0,
                cambio_AIC=A["aic"] - a0,
                alpha_sin_covariable=(F0[(mo[0], d)]["alpha"] if mo[0] != "Kc" else np.nan),
                fuente_AIC_sin_covariable=(
                    "NA: no se ajustó el modelo de conteos sin offset y sin covariable"
                    if mo[0] == "Kc"
                    else "reajuste aquí del modelo completo sin covariable; alpha distinto en cada modelo"
                ),
                wald_chi2=A["W"],
                wald_p=A["pW"],
                acf1_pearson=A["acf1"],
                converge=A["converge"],
                sin_na=A["sin_na"],
            )
            co.append(f_)
    CO = pd.DataFrame(co)
    guardar(CO, "covariable_coeficientes.csv")
    im = []
    for k in KR:
        mo, d, L = k
        A = FR[(mo, d)]
        r = impR(A)
        b_ = est_rrr(BR[k])
        assert b_["observado"] == r["observado"] and abs(b_["contrafactual"] - r["contrafactual"]) < 1e-6
        sc = RBi.loc[(SC[mo[0]], "completo", d, L)]
        dg = DGi.loc[(SC[mo[0]], mo[1], "completo", d, L)]
        f_ = dict(
            modelo=MN(mo),
            menores_1a=mo[0],
            grupo=mo[1],
            descripcion=descr(mo),
            desenlace=d,
            ventana=VENT,
            bloque_semanas=L,
            alpha=A["alpha"],
            observado=r["observado"],
            ajustado=r["ajustado"],
            contrafactual=r["contrafactual"],
            evitados=r["contrafactual"] - r["observado"],
            RRR=r["RRR_vs_observado"],
            ic_extracciones_inf=r["RRR_vs_observado_ic_inf"],
            ic_extracciones_sup=r["RRR_vs_observado_ic_sup"],
            RRR_modelado=r["RRR_modelado"],
            RRR_modelado_ic_inf=r["RRR_modelado_ic_inf"],
            RRR_modelado_ic_sup=r["RRR_modelado_ic_sup"],
            p_log_razon=r["p_log_razon"],
            **{kk: v for kk, v in b_.items() if kk not in ("observado", "contrafactual", "evitados", "RRR")},
            serie_sin_covariable=SC[mo[0]]
            + (" (Modelo P; no se ajustó el modelo de conteos sin offset y sin covariable)" if mo[0] == "Kc" else ""),
            RRR_sin_covariable=sc.RRR,
            sin_covariable_boot_obsvariable_inf=sc.boot_obsvariable_inf,
            sin_covariable_boot_obsvariable_sup=sc.boot_obsvariable_sup,
            comparacion_directa=f"{SC[mo[0]]} frente a {mo[1]}",
            reduccion_relativa_directa=dg.reduccion_relativa_pct,
            directa_obsvariable_inf=dg.reduccion_obsvariable_inf,
            directa_obsvariable_sup=dg.reduccion_obsvariable_sup,
        )
        f_.update(
            obsvariable_contiene_central=dentro(f_["boot_obsvariable_inf"], f_["RRR"], f_["boot_obsvariable_sup"]),
            obsfijo_contiene_central=dentro(f_["boot_obsfijo_inf"], f_["RRR"], f_["boot_obsfijo_sup"]),
            ic_incluye_cero_extracciones=cero(f_["ic_extracciones_inf"], f_["ic_extracciones_sup"]),
            ic_incluye_cero_obsvariable=cero(f_["boot_obsvariable_inf"], f_["boot_obsvariable_sup"]),
            ic_incluye_cero_obsfijo=cero(f_["boot_obsfijo_inf"], f_["boot_obsfijo_sup"]),
        )
        im.append(f_)
    IM = pd.DataFrame(im)
    guardar(IM, "covariable_impacto.csv")
    IMi = IM.set_index(["modelo", "desenlace", "bloque_semanas"])

    # ---------- placebo (150 weeks; main: cut-points at weeks 47/2024 and 9/2025; second: weeks 27/2024 and 42/2024)
    PT9 = rd(fPT9)
    PT9i = PT9[PT9.especificacion == "completo"].set_index(["serie", "desenlace"])
    PD9 = rd(fPD9)
    PD9i = PD9[PD9.especificacion == "completo"].set_index(["menores_1a", "grupo", "desenlace"])
    MK1 = {"VP": VP1}
    MK1.update({k: m_ for k, _, _, m_ in TRP})
    BP1 = bootstrap({k: dict(**v, idx=IDX150[(k[1], 8)]) for k, v in FP1.items()}, MK1, pool)
    BP2 = bootstrap({k: dict(**v, idx=IDX150[(k[1], 8)]) for k, v in FP2.items()}, {"VP": VP2}, pool)
    pl = []
    for etq, cortes, FX, BX, VP_, vn in (
        ("placebo principal", "SE 47/2024 y SE 9/2025", FP1, BP1, VP1, V1[0][1]),
        ("segundo placebo", "SE 27/2024 y SE 42/2024", FP2, BP2, VP2, V2[0][1]),
    ):
        for mo in MODS:
            for d in DES:
                A = FX[(mo, d)]
                i = impP(A, VP_)
                b_ = est_rrr(BX[(mo, d)])
                assert b_["observado"] == i["observado"] and abs(b_["contrafactual"] - i["contrafactual"]) < 1e-6
                f_ = dict(
                    placebo=etq,
                    modelo=MN(mo),
                    menores_1a=mo[0],
                    grupo=mo[1],
                    descripcion=descr(mo),
                    desenlace=d,
                    cortes_ficticios=cortes,
                    ventana=vn,
                    n_ajuste=n,
                    n_ventana=int(VP_.sum()),
                    bloque_semanas=8,
                    alpha=A["alpha"],
                    converge=A["converge"],
                    sin_na=A["sin_na"],
                    coef_covariable=A["cov"]["coef"],
                    coef_ic_inf=A["cov"]["ic_inf"],
                    coef_ic_sup=A["cov"]["ic_sup"],
                )
                for k, nk in NOMC.items():
                    v = A["coef"][k]
                    f_.update({f"{nk}_pct": v[0], f"{nk}_ic_inf": v[1], f"{nk}_ic_sup": v[2], f"{nk}_p": v[3]})
                f_.update(
                    wald_chi2=A["W"],
                    wald_p=A["pW"],
                    observado=i["observado"],
                    ajustado=i["ajustado"],
                    contrafactual=i["contrafactual"],
                    evitados=i["contrafactual"] - i["observado"],
                    RRR=i["RRR_vs_observado"],
                    ic_extracciones_inf=i["RRR_vs_observado_ic_inf"],
                    ic_extracciones_sup=i["RRR_vs_observado_ic_sup"],
                    RRR_modelado=i["RRR_modelado"],
                    RRR_modelado_ic_inf=i["RRR_modelado_ic_inf"],
                    RRR_modelado_ic_sup=i["RRR_modelado_ic_sup"],
                    p_log_razon=i["p_log_razon"],
                    **{kk: v for kk, v in b_.items() if kk not in ("observado", "contrafactual", "evitados", "RRR")},
                )
                f_.update(
                    obsvariable_contiene_central=dentro(
                        f_["boot_obsvariable_inf"], f_["RRR"], f_["boot_obsvariable_sup"]
                    ),
                    obsfijo_contiene_central=dentro(f_["boot_obsfijo_inf"], f_["RRR"], f_["boot_obsfijo_sup"]),
                    ic_incluye_cero_extracciones=cero(f_["ic_extracciones_inf"], f_["ic_extracciones_sup"]),
                    ic_incluye_cero_obsvariable=cero(f_["boot_obsvariable_inf"], f_["boot_obsvariable_sup"]),
                    ic_incluye_cero_obsfijo=cero(f_["boot_obsfijo_inf"], f_["boot_obsfijo_sup"]),
                )
                pl.append(f_)
    PLA = pd.DataFrame(pl)
    guardar(PLA, "covariable_placebo.csv")
    pool.close()
    pool.join()

    # ---------- gap by stretch (hospitalization, blocks of 8 weeks)
    BT38 = rd(fBT)
    BT38i = BT38[(BT38.especificacion == "completo") & (BT38.desenlace == HOSP)].set_index(["serie", "tramo"])
    PR9 = rd(fPR9)
    PR9i = PR9[PR9.desenlace == HOSP].set_index(["serie", "tramo"])
    tr_ = []
    marca = lambda pares_: "; ".join(nm_ for nm_, c_ in pares_ if c_ is False)

    def filas_tramo(periodo, FX, BX, key, tramos, ref):
        for mo in MODS:
            A = FX[(mo, HOSP)]
            B = BX[key(mo)]
            ok = B["ok"]
            for k, kr, es, mk in tramos:
                O, C_ = B["O"][k], B["C"][k]
                Ob, Cb = B["Ob"][k][ok], B["Cb"][k][ok]
                br = 100 * (1 - O / C_)
                var = 100 * (1 - Ob / Cb)
                fij = 100 * (1 - O / Cb)
                ge = q(100 * (1 - O / A["cb"][:, mk].sum(axis=1)))
                sc = ref.loc[(SC[mo[0]], k)]
                f_ = dict(
                    periodo=periodo,
                    modelo=MN(mo),
                    menores_1a=mo[0],
                    grupo=mo[1],
                    desenlace=HOSP,
                    tramo=k,
                    tramo_equivalente=kr,
                    tramo_es=es,
                    n_semanas=int(mk.sum()),
                    observado=O,
                    contrafactual=C_,
                    brecha_pct=br,
                    boot_obsfijo_inf=q(fij)[0],
                    boot_obsfijo_sup=q(fij)[1],
                    boot_obsvariable_inf=q(var)[0],
                    boot_obsvariable_sup=q(var)[1],
                    p_obsfijo=pv(fij, 0),
                    p_obsvariable=pv(var, 0),
                    mediana_replicas_obsvariable=float(np.median(var)),
                    ic_extracciones_inf=ge[0],
                    ic_extracciones_sup=ge[1],
                    replicas_validas=int(ok.sum()),
                    serie_sin_covariable=SC[mo[0]],
                    brecha_sin_covariable=sc.brecha_pct,
                    sin_covariable_obsfijo_inf=sc.boot_obsfijo_inf,
                    sin_covariable_obsfijo_sup=sc.boot_obsfijo_sup,
                    fuente_sin_covariable=("brecha_por_tramo.csv" if periodo == "real" else "placebo_por_tramo.csv"),
                )
                f_.update(
                    obsfijo_contiene_central=dentro(f_["boot_obsfijo_inf"], br, f_["boot_obsfijo_sup"]),
                    obsvariable_contiene_central=dentro(f_["boot_obsvariable_inf"], br, f_["boot_obsvariable_sup"]),
                    extracciones_contiene_central=dentro(ge[0], br, ge[1]),
                )
                f_["marca"] = marca(
                    (
                        ("el IC con lo observado fijo no contiene el valor central", f_["obsfijo_contiene_central"]),
                        (
                            "el IC con lo observado variable no contiene el valor central",
                            f_["obsvariable_contiene_central"],
                        ),
                        ("el IC de extracciones no contiene el valor central", f_["extracciones_contiene_central"]),
                    )
                )
                tr_.append(f_)

    filas_tramo(
        "real",
        FR,
        BR,
        lambda mo: (mo, HOSP, 8),
        [(k, k, es, mk) for k, es, mk in TRR] + [("VP", "VP", VENT, postF)],
        BT38i,
    )
    filas_tramo(
        "placebo principal",
        FP1,
        BP1,
        lambda mo: (mo, HOSP),
        TRP + [("VP", "VP", V1[0][1] + " (ventana del placebo)", VP1)],
        PR9i,
    )
    TRM = pd.DataFrame(tr_)
    guardar(TRM, "covariable_por_tramo.csv")

    # ---------- out-of-sample forecast next to the real gap of every model
    r8 = IMi.xs(8, level="bloque_semanas")
    PO["brecha_real_2026_ventana_principal_pct"] = [r8.loc[(m_, d)].RRR for m_, d in zip(PO.modelo, PO.desenlace)]
    PO["real_ic_bootstrap_inf"] = [r8.loc[(m_, d)].boot_obsvariable_inf for m_, d in zip(PO.modelo, PO.desenlace)]
    PO["real_ic_bootstrap_sup"] = [r8.loc[(m_, d)].boot_obsvariable_sup for m_, d in zip(PO.modelo, PO.desenlace)]
    PO["brecha_real_principal_sobre_max_error"] = (
        PO.brecha_real_2026_ventana_principal_pct / PO.maximo_error_absoluto_totales_pct
    )
    PO["brecha_real_supera_max_error"] = (
        PO.brecha_real_2026_ventana_principal_pct.abs() > PO.maximo_error_absoluto_totales_pct
    )
    guardar(PO, "covariable_pronostico.csv")

    # ---------- real against placebo (no new figures: built from tables written before)
    NA = np.nan
    v6 = []
    PLi = PLA.set_index(["placebo", "modelo", "desenlace"])
    POi = PO.set_index(["modelo", "desenlace"])
    for mo in MODS:
        for d in DES:
            r = IMi.loc[(MN(mo), d, 8)]
            p1 = PLi.loc[("placebo principal", MN(mo), d)]
            p2 = PLi.loc[("segundo placebo", MN(mo), d)]
            fo = POi.loc[(MN(mo), d)]
            g0 = SC[mo[0]]
            s9 = PT9i.loc[(g0, d)]
            d9 = PD9i.loc[(g0, mo[1], d)]
            g = lambda o, c_: (o[c_] if o is not None else NA)
            f_ = dict(
                modelo=MN(mo),
                menores_1a=mo[0],
                grupo=mo[1],
                descripcion=descr(mo),
                desenlace=d,
                RRR_real=r.RRR,
                real_ic_inf=r.boot_obsvariable_inf,
                real_ic_sup=r.boot_obsvariable_sup,
                real_obsfijo_inf=r.boot_obsfijo_inf,
                real_obsfijo_sup=r.boot_obsfijo_sup,
                real_ic_extracciones_inf=r.ic_extracciones_inf,
                real_ic_extracciones_sup=r.ic_extracciones_sup,
                p_real=r.p_obsvariable,
                RRR_placebo=g(p1, "RRR"),
                placebo_ic_inf=g(p1, "boot_obsvariable_inf"),
                placebo_ic_sup=g(p1, "boot_obsvariable_sup"),
                placebo_obsfijo_inf=g(p1, "boot_obsfijo_inf"),
                placebo_obsfijo_sup=g(p1, "boot_obsfijo_sup"),
                p_placebo=g(p1, "p_obsvariable"),
                RRR_segundo_placebo=g(p2, "RRR"),
                segundo_placebo_ic_inf=g(p2, "boot_obsvariable_inf"),
                segundo_placebo_ic_sup=g(p2, "boot_obsvariable_sup"),
                p_segundo_placebo=g(p2, "p_obsvariable"),
                error_pronostico_A_52_semanas=g(fo, "A_error_52_semanas"),
                error_A_ic_inf=g(fo, "A_52_ic_inf"),
                error_A_ic_sup=g(fo, "A_52_ic_sup"),
                maximo_error_absoluto_totales_pct=g(fo, "maximo_error_absoluto_totales_pct"),
                serie_sin_covariable=g0,
                sin_covariable_RRR_real=r.RRR_sin_covariable,
                sin_covariable_real_ic_inf=r.sin_covariable_boot_obsvariable_inf,
                sin_covariable_real_ic_sup=r.sin_covariable_boot_obsvariable_sup,
                sin_covariable_RRR_placebo=s9.RRR,
                sin_covariable_placebo_ic_inf=s9.boot_obsvariable_inf,
                sin_covariable_placebo_ic_sup=s9.boot_obsvariable_sup,
                comparacion_directa=f"{g0} frente a {mo[1]}",
                directa_reduccion_real=r.reduccion_relativa_directa,
                directa_real_ic_inf=r.directa_obsvariable_inf,
                directa_real_ic_sup=r.directa_obsvariable_sup,
                directa_reduccion_placebo=d9.reduccion_relativa_pct,
                directa_placebo_ic_inf=d9.reduccion_obsvariable_inf,
                directa_placebo_ic_sup=d9.reduccion_obsvariable_sup,
                ic="bootstrap por bloques de 8 semanas, observado variable; las columnas _obsfijo traen el de lo observado fijo; el error del pronóstico trae el IC de extracciones de coeficientes",
            )
            f_.update(
                placebo_ic_incluye_cero=(cero(f_["placebo_ic_inf"], f_["placebo_ic_sup"])),
                real_fuera_del_ic_placebo=(
                    bool(not dentro(f_["placebo_ic_inf"], f_["RRR_real"], f_["placebo_ic_sup"]))
                ),
                sin_covariable_placebo_incluye_cero=cero(s9.boot_obsvariable_inf, s9.boot_obsvariable_sup),
                directa_placebo_incluye_cero=cero(d9.reduccion_obsvariable_inf, d9.reduccion_obsvariable_sup),
                directa_real_fuera_del_ic_placebo=bool(
                    not dentro(d9.reduccion_obsvariable_inf, r.reduccion_relativa_directa, d9.reduccion_obsvariable_sup)
                ),
            )
            v6.append(f_)
    V6 = pd.DataFrame(v6)
    guardar(V6, "covariable_vs_real.csv")
    print("outputs written to:", AQUI)


if __name__ == "__main__":
    main()
