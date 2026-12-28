"""Placebo in time and out-of-sample forecast of the rate models in five series, with the comparison between infants
under 1 year and each non-eligible age group, and a table that puts the real results next to the placebo ones.

What it does
    Uses only the 150 weeks before the first intervention. For three weekly outcomes and five series (infants under
    1 year with the live births of the week as offset, LN; infants under 1 year with the 52-week birth cohort, L52;
    12 to 23 months, C1; 2 to 4 years, C; 1 to 4 years, C14):
    - main placebo: the model is fitted with fictitious cut-points one year earlier (weeks 47/2024 and 9/2025),
      complete and without the pre-intervention trend, with coefficient draws and a residual block bootstrap; the
      comparison between groups and the gap by stretch are repeated in the placebo year;
    - second placebo: fictitious cut-points at weeks 27/2024 and 42/2024, complete specification;
    - crude placebo: rate ratios 2025/2024 and 2024/2023 over weeks 1 to 45 and ratios of ratios, and crude rates by
      calendar month of 2025 against the mean of 2023 and 2024;
    - out-of-sample forecast: (A) fit up to week 46/2024 and forecast of the next 52 weeks; (B) each year left out;
    - real against placebo: a table built from files written by the two previous scripts of this block.

Method and parameters
    Model: negative binomial GLM, log link, offset = log of the denominator of the series, moment estimate of alpha
    from a Poisson fit, two Fourier pairs, Newey-West covariance with 5 lags; counterfactual with the four
    intervention terms at zero; 1,000 multivariate normal draws of the coefficients (seed 20260604, one generator per
    series and specification). Residual block bootstrap: Pearson residuals in circular blocks of 8 weeks, 2,000
    replicates, model and alpha refitted in every replicate, the same resampled weeks in the five series. Crude
    ratios: paired moving-block bootstrap (blocks of 4 weeks, 8 as sensitivity; 2,000 replicates). Forecast: linear
    trend and two Fourier pairs; prediction interval simulated from the negative binomial (seed 20260605). Intervals:
    2.5th and 97.5th percentiles. The refits are distributed over min(10, CPU count - 2) worker processes (at least
    1), each with one numerical thread; the results do not depend on the number of processes.

Columns used
    Analysis table: anio, semana, nv_semanales, log_nv, pre_post_RSVpreF, and the weekly counts hosp_general_*,
    uci_* and consulta_ext_* with suffixes lt1a, 1a and 2a4a.
    Cohort denominators: anio, semana, nv_semana, den_menores_1a, den_12a23m, den_2a4a, den_1a4a.

Reads
    --data          weekly analysis table (CSV)
    <out>/0_cohort_denominators/01_cohort_denominators/denominadores_cohorte_semanales.csv
    <out>/4_rates_and_bootstrap/01_rate_models_cohort_denominators/impacto_tasas.csv, tasas_crudas_y_razones.csv
        and tasas_crudas_por_mes.csv
    <out>/4_rates_and_bootstrap/02_block_bootstrap_five_series/rrr_bootstrap.csv, diferencia_entre_grupos.csv,
        brecha_por_tramo.csv and diferencia_por_tramo.csv

Writes, in <out>/4_rates_and_bootstrap/03_placebo_and_forecast_rates/
    placebo_tasas.csv, placebo_diferencia_entre_grupos.csv, placebo_por_tramo.csv,
    placebo_diferencia_por_tramo.csv, placebo_segundo_tasas.csv, placebo_crudo_tasas.csv,
    placebo_crudo_por_mes.csv, pronostico_tasas.csv, pronostico_tasas_detalle.csv, placebo_vs_real_tasas.csv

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
from scipy import stats


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(
        description="Placebo in time and out-of-sample forecast of the rate models in five series."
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
    LB = 8
    Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")

    def sale(nombre):
        p = AQUI / nombre
        return p

    def guardar(df, nombre, **kw):
        df.to_csv(sale(nombre), **(kw or Wk))

    DES = ["hospitalizacion", "uci", "consulta"]
    SER = ["LN", "L52", "C1", "C", "C14"]
    ESPS = ["completo", "sin tendencia previa"]
    CONT = ["C1", "C", "C14"]
    PARES = [(gl, gc) for gl in ("LN", "L52") for gc in CONT]
    BLOCK = Path(a_.out) / "4_rates_and_bootstrap"
    AQUI = BLOCK / Path(__file__).stem
    AQUI.mkdir(parents=True, exist_ok=True)
    B37 = BLOCK / "01_rate_models_cohort_denominators"
    B38 = BLOCK / "02_block_bootstrap_five_series"
    fT = Path(a_.data)
    fD = Path(a_.out) / "0_cohort_denominators" / "01_cohort_denominators" / "denominadores_cohorte_semanales.csv"
    fI37 = B37 / "impacto_tasas.csv"
    fTC37 = B37 / "tasas_crudas_y_razones.csv"
    fTM37 = B37 / "tasas_crudas_por_mes.csv"
    fRB = B38 / "rrr_bootstrap.csv"
    fDG = B38 / "diferencia_entre_grupos.csv"
    fBT = B38 / "brecha_por_tramo.csv"
    fDT = B38 / "diferencia_por_tramo.csv"

    def rd(p, **kw):
        return pd.read_csv(p, **{**RT, **U8, **kw})

    # ---------- common data
    TF = rd(fT)
    TF["fecha"] = pd.to_datetime(TF.fec_inicio_SE)
    DEN = rd(fD)
    assert (
        (DEN.anio.to_numpy() == TF.anio.to_numpy()).all()
        and (DEN.semana.to_numpy() == TF.semana.to_numpy()).all()
        and (DEN.nv_semana.to_numpy() == TF.nv_semanales.to_numpy()).all()
    ), "the cohort denominators are not aligned with the analysis table"
    PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
    ZERO = ["pre_post_RSVpreF", "t_postRSVpreF", "pre_post_Nirsevimab", "t_postNirsevimab"]
    YSF = {
        "L": {d: TF[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES},
        "C1": {d: TF[f"{PRE[d]}_1a"].to_numpy(float) for d in DES},
        "C": {d: TF[f"{PRE[d]}_2a4a"].to_numpy(float) for d in DES},
    }
    YSF["C14"] = {d: YSF["C1"][d] + YSF["C"][d] for d in DES}
    NVF = TF.nv_semanales.to_numpy(float)
    DVF = {
        "L52": DEN.den_menores_1a.to_numpy(float),
        "C1": DEN.den_12a23m.to_numpy(float),
        "C": DEN.den_2a4a.to_numpy(float),
        "C14": DEN.den_1a4a.to_numpy(float),
        "LN": NVF,
    }
    OFFF = {g: np.log(DVF[g]) for g in SER if g != "LN"}
    OFFF["LN"] = TF.log_nv.to_numpy(float)
    YG = {"L52": "L", "LN": "L", "C1": "C1", "C": "C", "C14": "C14"}
    NOM = {
        "L52": "menores de 1 año",
        "LN": "menores de 1 año",
        "C1": "12 a 23 meses",
        "C": "2 a 4 años",
        "C14": "1 a 4 años",
    }
    DNOM = {
        "L52": "cohorte de 52 semanas (t-52 a t-1)",
        "LN": "NV de la semana (Modelo P)",
        "C1": "cohorte de 12 a 23 meses (t-104 a t-53)",
        "C": "cohorte de 2 a 4 años (t-260 a t-105)",
        "C14": "cohorte de 1 a 4 años (t-260 a t-53)",
    }
    # the 150 weeks before the first intervention, used for the placebo and for the forecast
    T = TF[TF.pre_post_RSVpreF == 0].reset_index(drop=True)
    n = len(T)
    a, s = T.anio.to_numpy(), T.semana.to_numpy()
    t = np.arange(n, dtype=float)
    YS = {k: {d: v[d][:n] for d in DES} for k, v in YSF.items()}
    DV = {g: DVF[g][:n] for g in SER}
    OFF = {g: OFFF[g][:n] for g in SER}
    assert (OFF["LN"] == T.log_nv.to_numpy(float)).all()
    # ---------- model functions of the placebo (design with fictitious cut-points, fit, impact)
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
    # indices of the paired moving-block bootstrap over weeks 1 to 45 (one generator: blocks of 4 first, then blocks of 8)
    rngb = np.random.default_rng(SEED)

    def indices(L):
        nb = int(np.ceil(45 / L))
        ini = rngb.integers(0, 45 - L + 1, size=(NREP, nb))
        return (ini[:, :, None] + np.arange(L)[None, None, :]).reshape(NREP, nb * L)[:, :45]

    IDXC = {4: indices(4), 8: indices(8)}

    # fit of the forecast on the training weeks
    def ajustar(y, X, off, tr):
        mu = sm.GLM(y[tr], X[tr], family=sm.families.Poisson(), offset=off[tr]).fit().mu
        alpha = np.sum((y[tr] - mu) ** 2 - y[tr]) / np.sum(mu**2)
        assert alpha > 0, "non-positive moment estimate of alpha"
        m = sm.GLM(y[tr], X[tr], family=sm.families.NegativeBinomial(alpha=alpha), offset=off[tr]).fit()
        return np.asarray(m.params), np.asarray(cov_hac(m, nlags=NLAGS)), alpha

    ajustar35 = ajustar

    def cero4(Xm, nm):
        Xc = Xm.copy()
        for z in ZERO:
            Xc[:, nm.index(z)] = 0
        return Xc

    def indices_bloques(n_):
        """Indices of the circular blocks of LB weeks: one matrix per outcome, a single generator run over the outcomes."""
        rngb = np.random.default_rng(SEED)
        nb_ = int(np.ceil(n_ / LB))
        out = {}
        for d in DES:
            ini = rngb.integers(0, n_, size=(NREP, nb_))
            idx = ((ini[:, :, None] + np.arange(LB)[None, None, :]) % n_).reshape(NREP, nb_ * LB)[:, :n_]
            out[d] = idx[:NR]
        return out

    def bootstrap(FITS, IDXd, MASKS, pool):
        """Series of every replicate, refit in the worker processes and sums by mask; keys are (series, specification, outcome)."""
        keys = list(FITS)
        rep = lambda k: np.rint(
            np.maximum(0, FITS[k]["fit"][None, :] + FITS[k]["rp"][IDXd[k[2]]] * FITS[k]["sd"][None, :])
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
        """RRR of the window m_ with its bootstrap intervals (observed varying and observed fixed) and p-values."""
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

    def dif(BTX, gl, gc, e, d, m_="VP"):
        """Paired comparison of infants under 1 year (gl) with a group (gc): ratio R, relative reduction and difference of RRR."""
        a1, b1 = BTX[(gl, e, d)], BTX[(gc, e, d)]
        ok = a1["ok"] & b1["ok"]
        rl, rc = a1["O"][m_] / a1["C"][m_], b1["O"][m_] / b1["C"][m_]
        R = rl / rc
        vl, vc = a1["Ob"][m_][ok] / a1["Cb"][m_][ok], b1["Ob"][m_][ok] / b1["Cb"][m_][ok]
        fl_, fc = a1["O"][m_] / a1["Cb"][m_][ok], b1["O"][m_] / b1["Cb"][m_][ok]
        Rv, Rf = vl / vc, fl_ / fc
        dv, df = 100 * (vc - vl), 100 * (fc - fl_)
        o = dict(
            razon_R=R,
            reduccion_relativa_pct=100 * (1 - R),
            RRR_menores_1a=100 * (1 - rl),
            RRR_grupo=100 * (1 - rc),
            reduccion_obsvariable_inf=100 * (1 - q(Rv)[1]),
            reduccion_obsvariable_sup=100 * (1 - q(Rv)[0]),
            R_obsvariable_inf=q(Rv)[0],
            R_obsvariable_sup=q(Rv)[1],
            p_obsvariable=pv(Rv, 1),
            reduccion_obsfijo_inf=100 * (1 - q(Rf)[1]),
            reduccion_obsfijo_sup=100 * (1 - q(Rf)[0]),
            R_obsfijo_inf=q(Rf)[0],
            R_obsfijo_sup=q(Rf)[1],
            p_obsfijo=pv(Rf, 1),
            diferencia_RRR_pp=100 * (rc - rl),
            diferencia_obsvariable_inf=q(dv)[0],
            diferencia_obsvariable_sup=q(dv)[1],
            diferencia_obsfijo_inf=q(df)[0],
            diferencia_obsfijo_sup=q(df)[1],
            correlacion_RRR_obsvariable=float(np.corrcoef(1 - vl, 1 - vc)[0, 1]),
            correlacion_RRR_obsfijo=float(np.corrcoef(1 - fl_, 1 - fc)[0, 1]),
            replicas_usadas=int(ok.sum()),
            replicas_validas_menores_1a=int(a1["ok"].sum()),
            replicas_validas_grupo=int(b1["ok"].sum()),
        )
        o.update(
            obsvariable_contiene_central=dentro(
                o["reduccion_obsvariable_inf"], o["reduccion_relativa_pct"], o["reduccion_obsvariable_sup"]
            ),
            obsfijo_contiene_central=dentro(
                o["reduccion_obsfijo_inf"], o["reduccion_relativa_pct"], o["reduccion_obsfijo_sup"]
            ),
        )
        return o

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

    def placebo_fits(c1, c2, esps):
        """Placebo fit of the five rate series; one generator of coefficient draws per series and specification."""
        Xp, nmp = diseno34(c1, c2)[:2]
        F = {}
        for g in SER:
            for e in esps:
                Xm, nm = (
                    (Xp, nmp)
                    if e == "completo"
                    else (
                        np.delete(Xp, nmp.index("tiempo_centrado"), axis=1),
                        [k for k in nmp if k != "tiempo_centrado"],
                    )
                )
                Xc = cero4(Xm, nm)
                rng = np.random.default_rng(SEED)
                for d in DES:
                    y = YS[YG[g]][d]
                    o = OFF[g]
                    m, vc, beta, alpha = ajustar34(y, Xm, o)
                    se = np.sqrt(np.diag(vc))
                    bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
                    fit = np.exp(Xm @ beta + o)
                    cf = np.exp(Xc @ beta + o)
                    fb = np.exp(Xm @ bb.T + o[:, None]).T
                    cb = np.exp(Xc @ bb.T + o[:, None]).T
                    co = {}
                    for k in NOM34:
                        if k in nm:
                            i = nm.index(k)
                            b, e_ = float(beta[i]), float(se[i])
                            co[k] = (
                                100 * (np.exp(b) - 1),
                                100 * (np.exp(b - 1.96 * e_) - 1),
                                100 * (np.exp(b + 1.96 * e_) - 1),
                                float(2 * stats.norm.sf(abs(b / e_))),
                            )
                    ix = [nm.index(z) for z in ZERO]
                    W = float(beta[ix] @ np.linalg.solve(vc[np.ix_(ix, ix)], beta[ix]))
                    pW = float(stats.chi2.sf(W, 4))
                    rp = np.asarray(m.resid_pearson)
                    sd = np.sqrt(fit + alpha * fit**2)
                    F[(g, e, d)] = dict(
                        y=y,
                        X=Xm,
                        Xc=Xc,
                        names=nm,
                        off=o,
                        m=m,
                        alpha=float(alpha),
                        beta=beta,
                        vc=vc,
                        fit=fit,
                        cf=cf,
                        fb=fb,
                        cb=cb,
                        rp=rp,
                        sd=sd,
                        coef=co,
                        W=W,
                        pW=pW,
                        converge=bool(m.converged),
                        sin_na=bool(not (np.isnan(beta).any() or np.isnan(vc).any() or np.isnan(bb).any())),
                    )
        return F

    # ---------- placebo fits and windows
    F1 = placebo_fits((2024, 47), (2025, 9), ESPS)
    V1 = [
        ("a", "SE 47/2024 a SE 46/2025", geq((2024, 47))),
        ("b", "SE 1 a SE 45 de 2025", (a == 2025) & (s <= 45)),
        ("c", "SE 47/2024 a SE 31/2025", geq((2024, 47)) & ~((a == 2025) & (s > 31))),
    ]
    VP1 = V1[0][2]
    IDX150 = indices_bloques(n)
    F2 = placebo_fits((2024, 27), (2024, 42), ["completo"])
    V2 = [("a", "SE 27/2024 a SE 26/2025", geq((2024, 27)) & ~((a == 2025) & (s > 26)))]
    VP2 = V2[0][2]
    imp = lambda A, mk: impacto34(A["y"], A["fit"], A["cf"], A["fb"], A["cb"], A["X"], A["Xc"], A["vc"], mk)
    pool = mp.Pool(procesos)
    RB38 = rd(fRB)
    RB8 = RB38[RB38.bloque_semanas == 8].set_index(["serie", "especificacion", "desenlace"])
    DG38 = rd(fDG)
    DG8 = DG38[DG38.bloque_semanas == 8].set_index(["menores_1a", "grupo", "especificacion", "desenlace"])
    # ---------- crude placebo: matrices of weeks 1 to 45 by year
    m45 = s <= 45
    AN3 = [2023, 2024, 2025]
    assert all(((a == y_) & m45).sum() == 45 for y_ in AN3)

    def mat3(v):
        return (
            pd.DataFrame({"semana": s[m45], "anio": a[m45], "v": np.asarray(v, float)[m45]})
            .pivot(index="semana", columns="anio", values="v")
            .loc[range(1, 46), AN3]
            .to_numpy(float)
        )

    def rz(Y_, P_, jn, jd, ix=None):
        """Rate ratio of year jn against year jd (with P_ = ones it is the ratio of counts); ix = bootstrap indices."""
        if ix is None:
            return (Y_[:, jn].sum() / P_[:, jn].sum()) / (Y_[:, jd].sum() / P_[:, jd].sum())
        return (Y_[ix, jn].sum(axis=1) / P_[ix, jn].sum(axis=1)) / (Y_[ix, jd].sum(axis=1) / P_[ix, jd].sum(axis=1))

    pv1 = lambda v: min(1.0, 2 * min((np.sum(v >= 1) + 1) / (NREP + 1), (np.sum(v <= 1) + 1) / (NREP + 1)))
    YM = {g: {d: mat3(YS[g][d]) for d in DES} for g in YS}
    PM = {g: mat3(DV[g]) for g in SER}
    UNOS = np.ones((45, 3))
    COMPC = [("2025/2024", 2, 1), ("2024/2023", 1, 0)]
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

    def error_total(g, d, ejercicio, tipo, vn, y, pred, pb, mk, extra):
        """Error of the forecast total over the weeks in mk, with its interval from the coefficient draws."""
        O, Pr = float(y[mk].sum()), float(pred[mk].sum())
        eb = 100 * (O / pb[:, mk].sum(axis=1) - 1)
        e = 100 * (O / Pr - 1)
        pf.append(
            dict(
                serie=g,
                grupo_edad=NOM[g],
                denominador=DNOM[g],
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

    for g in SER:
        rng = np.random.default_rng(SEED)
        rng2 = np.random.default_rng(SEED + 1)
        for d in DES:
            y = YS[YG[g]][d]
            off = OFF[g]
            beta, vc, alpha = ajustar35(y, XB, off, trA)
            bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
            pred = np.exp(XB @ beta + off)
            pb = np.exp(XB @ bb.T + off[:, None]).T
            for cod, vn, mk in VA:
                error_total(
                    g,
                    d,
                    "pronóstico 2025",
                    "ventana",
                    vn,
                    y,
                    pred,
                    pb,
                    mk,
                    dict(clave=cod, alpha=alpha, n_ajuste=int(trA.sum())),
                )
            for j, (vn, mk) in enumerate(SA, 1):
                error_total(
                    g,
                    d,
                    "pronóstico 2025",
                    "subperiodo",
                    vn,
                    y,
                    pred,
                    pb,
                    mk,
                    dict(clave=f"subperiodo {j:02d}", alpha=alpha, n_ajuste=int(trA.sum())),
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
                    serie=g,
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
                y = YS[YG[g]][d]
                off = OFF[g]
                beta, vc, alpha = ajustar35(y, XB, off, tr_)
                bb = rng.multivariate_normal(beta, vc, size=N_BOOT)
                pred = np.exp(XB @ beta + off)
                pb = np.exp(XB @ bb.T + off[:, None]).T
                error_total(
                    g,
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
                    g,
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
    PF = pd.DataFrame(pf)
    PCOB = pd.DataFrame(pcob)
    I37 = rd(fI37)
    I37i = I37.set_index(["modelo", "desenlace", "ventana"])
    po = []
    for g in SER:
        for d in DES:
            x = PF[(PF.serie == g) & (PF.desenlace == d)]
            A1 = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "ventana")].set_index("clave")
            B_ = x[x.ejercicio.str.startswith("año excluido")]
            todos = list(A1.error_pct) + list(B_.error_pct)
            mx = float(np.max(np.abs(todos)))
            sub = x[(x.ejercicio == "pronóstico 2025") & (x.tipo == "subperiodo")]
            cb_ = PCOB[(PCOB.serie == g) & (PCOB.desenlace == d)].iloc[0]
            f_ = dict(
                serie=g,
                grupo_edad=NOM[g],
                denominador=DNOM[g],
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
            ra = RB8.loc[(g, "completo", d)]
            rb_, rc_ = I37i.loc[(g, d, "b")], I37i.loc[(g, d, "c")]
            f_.update(
                MAPE_semanal_pct=cb_.MAPE_semanal_pct,
                sesgo_semanal_medio_pct=cb_.sesgo_semanal_medio_pct,
                cobertura_banda_media_95_pct=cb_.cobertura_banda_media_95_pct,
                cobertura_intervalo_prediccion_95_pct=cb_.cobertura_intervalo_prediccion_95_pct,
                alpha_A=cb_.alpha,
                maximo_error_absoluto_totales_pct=mx,
                maximo_error_absoluto_subperiodos_pct=float(sub.error_pct.abs().max()),
                brecha_real_2026_ventana_principal_pct=ra.RRR,
                real_principal_ic_extracciones_inf=ra.ic_extracciones_inf,
                real_principal_ic_extracciones_sup=ra.ic_extracciones_sup,
                real_principal_ic_bootstrap_inf=ra.boot_obsvariable_inf,
                real_principal_ic_bootstrap_sup=ra.boot_obsvariable_sup,
                fuente_real_principal="rrr_bootstrap.csv (valor central e IC de extracciones de coeficientes; IC de bootstrap de bloques de 8)",
                brecha_real_2026_SE1_45_pct=rb_.RRR_vs_observado,
                real_SE1_45_ic_inf=rb_.RRR_vs_observado_ic_inf,
                real_SE1_45_ic_sup=rb_.RRR_vs_observado_ic_sup,
                brecha_real_2026_hasta_SE31_pct=rc_.RRR_vs_observado,
                real_SE31_ic_inf=rc_.RRR_vs_observado_ic_inf,
                real_SE31_ic_sup=rc_.RRR_vs_observado_ic_sup,
                fuente_real_otras_ventanas="impacto_tasas.csv (IC de extracciones)",
                brecha_real_principal_sobre_max_error=ra.RRR / mx,
                brecha_real_supera_max_error=bool(abs(ra.RRR) > mx),
            )
            po.append(f_)
    PO = pd.DataFrame(po)

    # ---------- main placebo in rates (150 weeks; fictitious cut-points at weeks 47/2024 and 9/2025)
    se = lambda y_, i, j: (a == y_) & (s >= i) & (s <= j)
    TRP = [
        ("P1a", "T1a", "SE 47 a 52 de 2024", se(2024, 47, 53)),
        ("P1b", "T1b", "SE 1 a 8 de 2025", se(2025, 1, 8)),
        ("P2", "T2", "SE 9 a 17 de 2025", se(2025, 9, 17)),
        ("P3", "T3", "SE 18 a 35 de 2025", se(2025, 18, 35)),
        ("P4", "T4", "SE 36 a 46 de 2025", se(2025, 36, 46)),
    ]
    assert (
        np.sum([m_ for _, _, _, m_ in TRP], axis=0) == VP1
    ).all(), "the stretches do not add up to the placebo window"
    MK1 = {"VP": VP1}
    MK1.update({k: m_ for k, _, _, m_ in TRP})
    BT1 = bootstrap(F1, IDX150, MK1, pool)
    pt = []
    for g in SER:
        for e in ESPS:
            for d in DES:
                A = F1[(g, e, d)]
                i = imp(A, VP1)
                b_ = est_rrr(BT1[(g, e, d)])
                assert b_["observado"] == i["observado"] and abs(b_["contrafactual"] - i["contrafactual"]) < 1e-6
                f_ = dict(
                    serie=g,
                    grupo_edad=NOM[g],
                    denominador=DNOM[g],
                    especificacion=e,
                    desenlace=d,
                    cortes_ficticios="SE 47/2024 y SE 9/2025",
                    ventana=V1[0][1],
                    n_ajuste=n,
                    n_ventana=int(VP1.sum()),
                    alpha=A["alpha"],
                    converge=A["converge"],
                    sin_na=A["sin_na"],
                )
                for k, nk in NOMC.items():
                    v = A["coef"].get(k, (np.nan,) * 4)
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
                    **{k: v for k, v in b_.items() if k not in ("observado", "contrafactual", "evitados", "RRR")},
                    bloque_semanas=LB,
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
                pt.append(f_)
    PT = pd.DataFrame(pt)
    guardar(PT, "placebo_tasas.csv")

    # ---------- comparison between groups in the placebo year (paired replicates)
    pdg = []
    for gl, gc in PARES:
        for e in ESPS:
            for d in DES:
                o = dif(BT1, gl, gc, e, d)
                pdg.append(
                    dict(
                        menores_1a=gl,
                        grupo=gc,
                        grupo_edad=f"menores de 1 año ({DNOM[gl]}) frente a {NOM[gc]}",
                        especificacion=e,
                        desenlace=d,
                        bloque_semanas=LB,
                        ventana=V1[0][1],
                        **o,
                    )
                )
    PDG = pd.DataFrame(pdg)
    guardar(PDG, "placebo_diferencia_entre_grupos.csv")

    # ---------- placebo by stretch (complete specification, blocks of 8 weeks)
    ptr = []
    pdt = []
    marca = lambda pares_: "; ".join(nm_ for nm_, c_ in pares_ if c_ is False)
    for g in SER:
        for d in DES:
            A = F1[(g, "completo", d)]
            B = BT1[(g, "completo", d)]
            ok = B["ok"]
            for k, kr, es, mk in TRP + [("VP", "VP", V1[0][1] + " (ventana del placebo)", VP1)]:
                O, C_ = B["O"][k], B["C"][k]
                Ob, Cb = B["Ob"][k][ok], B["Cb"][k][ok]
                br = 100 * (1 - O / C_)
                var = 100 * (1 - Ob / Cb)
                fij = 100 * (1 - O / Cb)
                ge = q(100 * (1 - O / A["cb"][:, mk].sum(axis=1)))
                f_ = dict(
                    serie=g,
                    grupo_edad=NOM[g],
                    denominador=DNOM[g],
                    especificacion="completo",
                    desenlace=d,
                    tramo=k,
                    tramo_real_equivalente=kr,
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
                    brecha_ajustado_vs_cf_pct=float(100 * (1 - A["fit"][mk].sum() / C_)),
                    replicas_validas=int(ok.sum()),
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
                ptr.append(f_)
    for gl, gc in PARES:
        for d in DES:
            for k, kr, es, mk in TRP + [("VP", "VP", V1[0][1] + " (ventana del placebo)", VP1)]:
                o = dif(BT1, gl, gc, "completo", d, k)
                o["marca"] = marca(
                    (
                        ("el IC con lo observado fijo no contiene el valor central", o["obsfijo_contiene_central"]),
                        (
                            "el IC con lo observado variable no contiene el valor central",
                            o["obsvariable_contiene_central"],
                        ),
                    )
                )
                pdt.append(
                    dict(
                        menores_1a=gl,
                        grupo=gc,
                        grupo_edad=f"menores de 1 año ({DNOM[gl]}) frente a {NOM[gc]}",
                        especificacion="completo",
                        desenlace=d,
                        tramo=k,
                        tramo_real_equivalente=kr,
                        tramo_es=es,
                        n_semanas=int(mk.sum()),
                        **o,
                    )
                )
    PTR = pd.DataFrame(ptr)
    PDT = pd.DataFrame(pdt)
    guardar(PTR, "placebo_por_tramo.csv")
    guardar(PDT, "placebo_diferencia_por_tramo.csv")

    # ---------- second placebo (fictitious cut-points at weeks 27/2024 and 42/2024; complete specification)
    BT2 = bootstrap(F2, indices_bloques(n), {"VP": VP2}, pool)
    pool.close()
    pool.join()
    p2 = []
    for g in SER:
        for d in DES:
            A = F2[(g, "completo", d)]
            i = imp(A, VP2)
            b_ = est_rrr(BT2[(g, "completo", d)])
            f_ = dict(
                cantidad="RRR placebo (%)",
                serie=g,
                grupo="",
                grupo_edad=NOM[g],
                denominador=DNOM[g],
                especificacion="completo",
                desenlace=d,
                cortes_ficticios="SE 27/2024 y SE 42/2024",
                ventana=V2[0][1],
                n_ajuste=n,
                n_ventana=int(VP2.sum()),
                alpha=A["alpha"],
                converge=A["converge"],
                sin_na=A["sin_na"],
                wald_chi2=A["W"],
                wald_p=A["pW"],
                observado=i["observado"],
                contrafactual=i["contrafactual"],
                evitados=i["contrafactual"] - i["observado"],
                valor=i["RRR_vs_observado"],
                ic_extracciones_inf=i["RRR_vs_observado_ic_inf"],
                ic_extracciones_sup=i["RRR_vs_observado_ic_sup"],
                RRR_modelado=i["RRR_modelado"],
                RRR_modelado_ic_inf=i["RRR_modelado_ic_inf"],
                RRR_modelado_ic_sup=i["RRR_modelado_ic_sup"],
                boot_obsvariable_inf=b_["boot_obsvariable_inf"],
                boot_obsvariable_sup=b_["boot_obsvariable_sup"],
                boot_obsfijo_inf=b_["boot_obsfijo_inf"],
                boot_obsfijo_sup=b_["boot_obsfijo_sup"],
                mediana_replicas_obsvariable=b_["mediana_replicas_obsvariable"],
                p_obsvariable=b_["p_obsvariable"],
                p_obsfijo=b_["p_obsfijo"],
                replicas_validas=b_["replicas_validas"],
                replicas_sin_ajuste=b_["replicas_sin_ajuste"],
                mas_de_20_sin_ajuste=b_["mas_de_20_sin_ajuste"],
            )
            p2.append(f_)
    for gl, gc in PARES:
        for d in DES:
            o = dif(BT2, gl, gc, "completo", d)
            p2.append(
                dict(
                    cantidad="reducción relativa placebo de los menores de 1 año frente al grupo (%)",
                    serie=gl,
                    grupo=gc,
                    grupo_edad=f"menores de 1 año ({DNOM[gl]}) frente a {NOM[gc]}",
                    especificacion="completo",
                    desenlace=d,
                    cortes_ficticios="SE 27/2024 y SE 42/2024",
                    ventana=V2[0][1],
                    n_ajuste=n,
                    n_ventana=int(VP2.sum()),
                    valor=o["reduccion_relativa_pct"],
                    razon_R=o["razon_R"],
                    boot_obsvariable_inf=o["reduccion_obsvariable_inf"],
                    boot_obsvariable_sup=o["reduccion_obsvariable_sup"],
                    boot_obsfijo_inf=o["reduccion_obsfijo_inf"],
                    boot_obsfijo_sup=o["reduccion_obsfijo_sup"],
                    p_obsvariable=o["p_obsvariable"],
                    p_obsfijo=o["p_obsfijo"],
                    diferencia_RRR_pp=o["diferencia_RRR_pp"],
                    diferencia_obsvariable_inf=o["diferencia_obsvariable_inf"],
                    diferencia_obsvariable_sup=o["diferencia_obsvariable_sup"],
                    correlacion_RRR_obsvariable=o["correlacion_RRR_obsvariable"],
                    replicas_validas=o["replicas_usadas"],
                )
            )
    P2 = pd.DataFrame(p2)
    guardar(P2, "placebo_segundo_tasas.csv")

    # ---------- crude placebo in rates, weeks 1 to 45
    TC = rd(fTC37)
    pc = []
    tasa = lambda g, Y_, j: 1000 * Y_[:, j].sum() / (PM[g][:, j].sum() if g == "LN" else PM[g][:, j].mean())
    for d in DES:
        for nom, jn, jd in COMPC:
            for g in SER:
                Y_, P_ = YM[YG[g]][d], PM[g]
                b4, b8, bc = rz(Y_, P_, jn, jd, IDXC[4]), rz(Y_, P_, jn, jd, IDXC[8]), rz(Y_, UNOS, jn, jd, IDXC[4])
                k_ = TC[
                    TC.tipo.str.startswith("2")
                    & (TC.desenlace == d)
                    & (TC.grupo == g)
                    & (TC.comparacion == "2026/2025")
                ].iloc[0]
                pc.append(
                    dict(
                        tipo="razón de tasas",
                        desenlace=d,
                        grupo=g,
                        grupo_edad=NOM[g],
                        denominador=DNOM[g],
                        comparacion=nom,
                        tasa_x1000_numerador=tasa(g, Y_, jn),
                        tasa_x1000_denominador=tasa(g, Y_, jd),
                        razon=rz(Y_, P_, jn, jd),
                        ic_inf=q(b4)[0],
                        ic_sup=q(b4)[1],
                        p=pv1(b4),
                        bloque_semanas=4,
                        replicas=NREP,
                        ic_inf_bloques8=q(b8)[0],
                        ic_sup_bloques8=q(b8)[1],
                        razon_sobre_conteos=rz(Y_, UNOS, jn, jd),
                        conteos_ic_inf=q(bc)[0],
                        conteos_ic_sup=q(bc)[1],
                        real_2026_2025_razon=k_.razon,
                        real_2026_2025_ic_inf=k_.ic_inf,
                        real_2026_2025_ic_sup=k_.ic_sup,
                        real_2026_2025_p=k_.p,
                        fuente_real="tasas_crudas_y_razones.csv",
                    )
                )
            for gl, gc in PARES:
                YL, PL_, YC, PC_ = YM["L"][d], PM[gl], YM[gc][d], PM[gc]
                r4 = rz(YL, PL_, jn, jd, IDXC[4]) / rz(YC, PC_, jn, jd, IDXC[4])
                r8 = rz(YL, PL_, jn, jd, IDXC[8]) / rz(YC, PC_, jn, jd, IDXC[8])
                rc4 = rz(YL, UNOS, jn, jd, IDXC[4]) / rz(YC, UNOS, jn, jd, IDXC[4])
                k_ = TC[
                    TC.tipo.str.startswith("3")
                    & (TC.desenlace == d)
                    & (TC.grupo == f"{gl}/{gc}")
                    & (TC.comparacion == "2026/2025")
                ].iloc[0]
                pc.append(
                    dict(
                        tipo="razón de razones",
                        desenlace=d,
                        grupo=f"{gl}/{gc}",
                        grupo_edad=f"menores de 1 año / {NOM[gc]}",
                        denominador=f"{DNOM[gl]} / {DNOM[gc]}",
                        comparacion=nom,
                        razon=rz(YL, PL_, jn, jd) / rz(YC, PC_, jn, jd),
                        ic_inf=q(r4)[0],
                        ic_sup=q(r4)[1],
                        p=pv1(r4),
                        bloque_semanas=4,
                        replicas=NREP,
                        ic_inf_bloques8=q(r8)[0],
                        ic_sup_bloques8=q(r8)[1],
                        razon_sobre_conteos=rz(YL, UNOS, jn, jd) / rz(YC, UNOS, jn, jd),
                        conteos_ic_inf=q(rc4)[0],
                        conteos_ic_sup=q(rc4)[1],
                        real_2026_2025_razon=k_.razon,
                        real_2026_2025_ic_inf=k_.ic_inf,
                        real_2026_2025_ic_sup=k_.ic_sup,
                        real_2026_2025_p=k_.p,
                        fuente_real="tasas_crudas_y_razones.csv",
                    )
                )
    PCT = pd.DataFrame(pc)
    guardar(PCT, "placebo_crudo_tasas.csv")
    # by calendar month, with the crude monthly rates written by the first script of this block
    TM = rd(fTM37)
    MESES = [f"2026-{m_:02d}" for m_ in range(1, 11)]
    pm = []
    TMi = TM.set_index(["desenlace", "periodo", "grupo"])
    for d in DES:
        for per in MESES:
            fl = {}
            for g in SER:
                r = TMi.loc[(d, per, g)]
                m2 = float(np.mean([r.tasa_x1000_2023, r.tasa_x1000_2024]))
                fl[g] = dict(
                    desenlace=d,
                    mes=per[-2:],
                    periodo_2026=per,
                    grupo=g,
                    grupo_edad=NOM[g],
                    denominador=DNOM[g],
                    tasa_x1000_2023=r.tasa_x1000_2023,
                    tasa_x1000_2024=r.tasa_x1000_2024,
                    tasa_x1000_2025=r.tasa_x1000_2025,
                    media_2023_2024=m2,
                    razon_2025_vs_media_2023_2024=r.tasa_x1000_2025 / m2,
                    tasa_x1000_2026=r.tasa_x1000,
                    razon_2026_vs_anios_previos=r.razon_tasas,
                    real_rr_sobre_C1=r.razon_de_razones_tasas_sobre_C1,
                    real_rr_sobre_C=r.razon_de_razones_tasas_sobre_C,
                    real_rr_sobre_C14=r.razon_de_razones_tasas_sobre_C14,
                )
            for g in SER:
                for gc in CONT:
                    fl[g][f"placebo_rr_2025_sobre_{gc}"] = (
                        fl[g]["razon_2025_vs_media_2023_2024"] / fl[gc]["razon_2025_vs_media_2023_2024"]
                        if g in ("LN", "L52")
                        else np.nan
                    )
                fl[g][
                    "advertencia"
                ] = "sin IC: el mes tiene 4 o 5 semanas; 2025 se compara con la media de 2023 y 2024, y 2026 con la media de 2023 a 2025"
                pm.append(fl[g])
    PCM = pd.DataFrame(pm)
    guardar(PCM, "placebo_crudo_por_mes.csv")

    # ---------- out-of-sample forecast in rates
    guardar(PO, "pronostico_tasas.csv")
    guardar(
        pd.concat(
            [
                PF.assign(bloque="1 errores del total"),
                PCOB.assign(bloque="2 MAPE y coberturas del pronóstico de 2025 (52 semanas)"),
            ],
            ignore_index=True,
        ),
        "pronostico_tasas_detalle.csv",
    )

    # ---------- real against placebo (no new figures: built from files written before)
    BT38 = rd(fBT)
    DT38 = rd(fDT)
    pti = PT.set_index(["serie", "especificacion", "desenlace"])
    pdi = PDG.set_index(["menores_1a", "grupo", "especificacion", "desenlace"])
    p2r = P2[P2.grupo == ""].set_index(["serie", "desenlace"])
    p2d = P2[P2.grupo != ""].set_index(["serie", "grupo", "desenlace"])
    pv8 = []

    def fila8(cant, serie, grupo, e, d, tramo, tramo_pl, real, pl, seg, fuente):
        f_ = dict(
            cantidad=cant,
            serie=serie,
            grupo=grupo,
            especificacion=e,
            desenlace=d,
            tramo_real=tramo,
            tramo_placebo=tramo_pl,
            valor_real=real[0],
            real_ic_inf=real[1],
            real_ic_sup=real[2],
            real_obsfijo_inf=real[3],
            real_obsfijo_sup=real[4],
            fuente_real=fuente,
            valor_placebo=pl[0],
            placebo_ic_inf=pl[1],
            placebo_ic_sup=pl[2],
            placebo_obsfijo_inf=pl[3],
            placebo_obsfijo_sup=pl[4],
            p_placebo=pl[5],
            valor_segundo_placebo=seg[0],
            segundo_placebo_ic_inf=seg[1],
            segundo_placebo_ic_sup=seg[2],
            ic=(
                "bootstrap por bloques de 8 semanas, observado variable (I5); las columnas _obsfijo traen el de lo observado fijo"
            ),
        )
        f_.update(
            placebo_ic_incluye_cero=cero(pl[1], pl[2]),
            real_fuera_del_ic_placebo=bool(not dentro(pl[1], real[0], pl[2])),
            placebo_obsfijo_incluye_cero=cero(pl[3], pl[4]),
            real_fuera_del_ic_placebo_obsfijo=bool(not dentro(pl[3], real[0], pl[4])),
            real_menos_placebo=real[0] - pl[0],
        )
        pv8.append(f_)

    NA3 = (np.nan, np.nan, np.nan)
    for g in SER:
        for e in ESPS:
            for d in DES:
                r = RB8.loc[(g, e, d)]
                p_ = pti.loc[(g, e, d)]
                s2 = p2r.loc[(g, d)] if e == "completo" else None
                fila8(
                    "RRR (%), ventana de 52 semanas",
                    g,
                    "",
                    e,
                    d,
                    "SE 47/2025 a SE 45/2026",
                    "SE 47/2024 a SE 46/2025",
                    (r.RRR, r.boot_obsvariable_inf, r.boot_obsvariable_sup, r.boot_obsfijo_inf, r.boot_obsfijo_sup),
                    (
                        p_.RRR,
                        p_.boot_obsvariable_inf,
                        p_.boot_obsvariable_sup,
                        p_.boot_obsfijo_inf,
                        p_.boot_obsfijo_sup,
                        p_.p_obsvariable,
                    ),
                    ((s2.valor, s2.boot_obsvariable_inf, s2.boot_obsvariable_sup) if s2 is not None else NA3),
                    "rrr_bootstrap.csv",
                )
    for gl, gc in PARES:
        for e in ESPS:
            for d in DES:
                r = DG8.loc[(gl, gc, e, d)]
                p_ = pdi.loc[(gl, gc, e, d)]
                s2 = p2d.loc[(gl, gc, d)] if e == "completo" else None
                fila8(
                    "reducción relativa de los menores de 1 año frente al grupo (%), ventana de 52 semanas",
                    gl,
                    gc,
                    e,
                    d,
                    "SE 47/2025 a SE 45/2026",
                    "SE 47/2024 a SE 46/2025",
                    (
                        r.reduccion_relativa_pct,
                        r.reduccion_obsvariable_inf,
                        r.reduccion_obsvariable_sup,
                        r.reduccion_obsfijo_inf,
                        r.reduccion_obsfijo_sup,
                    ),
                    (
                        p_.reduccion_relativa_pct,
                        p_.reduccion_obsvariable_inf,
                        p_.reduccion_obsvariable_sup,
                        p_.reduccion_obsfijo_inf,
                        p_.reduccion_obsfijo_sup,
                        p_.p_obsvariable,
                    ),
                    ((s2.valor, s2.boot_obsvariable_inf, s2.boot_obsvariable_sup) if s2 is not None else NA3),
                    "diferencia_entre_grupos.csv",
                )
    b38 = BT38[(BT38.especificacion == "completo") & (BT38.desenlace == "hospitalizacion")].set_index(
        ["serie", "tramo"]
    )
    d38 = DT38[(DT38.especificacion == "completo") & (DT38.desenlace == "hospitalizacion")].set_index(
        ["menores_1a", "grupo", "tramo"]
    )
    ptri = PTR[PTR.desenlace == "hospitalizacion"].set_index(["serie", "tramo"])
    pdti = PDT[PDT.desenlace == "hospitalizacion"].set_index(["menores_1a", "grupo", "tramo"])
    for k, kr, es, mk in TRP:
        for g in SER:
            r = b38.loc[(g, kr)]
            p_ = ptri.loc[(g, k)]
            fila8(
                "brecha (%), por tramo",
                g,
                "",
                "completo",
                "hospitalizacion",
                r.tramo_es,
                es,
                (r.brecha_pct, r.boot_obsvariable_inf, r.boot_obsvariable_sup, r.boot_obsfijo_inf, r.boot_obsfijo_sup),
                (
                    p_.brecha_pct,
                    p_.boot_obsvariable_inf,
                    p_.boot_obsvariable_sup,
                    p_.boot_obsfijo_inf,
                    p_.boot_obsfijo_sup,
                    p_.p_obsvariable,
                ),
                NA3,
                "brecha_por_tramo.csv",
            )
        for gl, gc in PARES:
            r = d38.loc[(gl, gc, kr)]
            p_ = pdti.loc[(gl, gc, k)]
            fila8(
                "reducción relativa de los menores de 1 año frente al grupo (%), por tramo",
                gl,
                gc,
                "completo",
                "hospitalizacion",
                r.tramo_es,
                es,
                (
                    r.reduccion_relativa_pct,
                    r.reduccion_obsvariable_inf,
                    r.reduccion_obsvariable_sup,
                    r.reduccion_obsfijo_inf,
                    r.reduccion_obsfijo_sup,
                ),
                (
                    p_.reduccion_relativa_pct,
                    p_.reduccion_obsvariable_inf,
                    p_.reduccion_obsvariable_sup,
                    p_.reduccion_obsfijo_inf,
                    p_.reduccion_obsfijo_sup,
                    p_.p_obsvariable,
                ),
                NA3,
                "diferencia_por_tramo.csv",
            )
    PV8 = pd.DataFrame(pv8)
    guardar(PV8, "placebo_vs_real_tasas.csv")
    print("outputs written to:", AQUI)


if __name__ == "__main__":
    main()
