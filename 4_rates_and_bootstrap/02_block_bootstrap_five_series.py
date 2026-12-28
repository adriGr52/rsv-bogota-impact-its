"""Paired residual block bootstrap of the rate models in five series, comparison between infants under 1 year and
each non-eligible age group, gap by stretch of the post-intervention period, and a formatted table of the groups.

What it does
    For three weekly outcomes (general hospitalization, intensive care admission, outpatient visit) and five series
    (infants under 1 year with the live births of the week as offset, LN; infants under 1 year with the 52-week birth
    cohort, L52; 12 to 23 months, C1; 2 to 4 years, C; 1 to 4 years, C14), it fits the rate model, complete and
    without the pre-intervention trend, and bootstraps the relative reduction (RRR) of the main window. The same
    resampled weeks are used in the five series and in the two specifications, so the replicates are paired: the
    ratio R = (observed/counterfactual in infants) / (observed/counterfactual in the group) and the difference of
    RRR get their own intervals. It also writes the gap between observed and counterfactual by stretch, the
    replicates, and a formatted table that is built only from the files written before.

Method and parameters
    Model: negative binomial GLM, log link, offset = log of the denominator of the series, moment estimate of alpha
    from a Poisson fit, cut-points at epidemiological weeks 47/2025 and 9/2026, two Fourier pairs, counterfactual
    with the four intervention terms set to zero. Bootstrap: Pearson residuals of the fit resampled in circular
    blocks of 8 weeks (4 and 13 as sensitivity, complete specification), replicate series = round(max(0, fitted +
    resampled residual x standard deviation of the week)), model and alpha refitted in every replicate; 2,000
    replicates, seed 20260604, the generator restarted for each block length and run over the outcomes in the order
    hospitalization, intensive care, outpatient. Intervals: 2.5th and 97.5th percentiles, with the observed total
    varying between replicates and with the observed total fixed. Two-sided bootstrap p-values with the (+1)/(B+1)
    correction. The refits are distributed over min(10, CPU count - 2) worker processes (at least 1), each with one
    numerical thread; the results do not depend on the number of processes.

Columns used
    Analysis table: anio, semana, fec_inicio_SE, nv_semanales, log_nv, tiempo_centrado, pre_post_RSVpreF,
    t_postRSVpreF, pre_post_Nirsevimab, t_postNirsevimab, sin_52, cos_52, sin_26, cos_26, and the weekly counts
    hosp_general_*, uci_* and consulta_ext_* with suffixes lt1a, 1a and 2a4a.
    Cohort denominators: anio, semana, nv_semana, den_menores_1a, den_12a23m, den_2a4a, den_1a4a.

Reads
    --data          weekly analysis table (CSV)
    <out>/0_cohort_denominators/01_cohort_denominators/denominadores_cohorte_semanales.csv
    <out>/1_main_model/02_cumulative_impact/impacto_acumulado.csv and extracciones_<outcome>.csv
    <out>/3_diagnostics_sensitivity/04_sensitivity_table/sensibilidad_completa.csv
    <out>/4_rates_and_bootstrap/01_rate_models_cohort_denominators/impacto_tasas.csv,
        sensibilidad_sin_tendencia.csv, tasas_crudas_y_razones.csv and extracciones_<model>_<outcome>.csv

Writes, in <out>/4_rates_and_bootstrap/02_block_bootstrap_five_series/
    rrr_bootstrap.csv, diferencia_entre_grupos.csv, brecha_por_tramo.csv, diferencia_por_tramo.csv,
    replicas_bloques8_<outcome>.csv, grupos_en_tasas_formateada.csv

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


def read_args():
    """Command-line arguments: path of the weekly analysis table and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Paired residual block bootstrap of the rate models in five series.")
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
    NREP = 2000
    NR = NREP
    Wk = dict(index=False, float_format="%.17g", encoding="utf-8-sig")
    q = lambda v: np.quantile(v, [0.025, 0.975])
    DES = ["hospitalizacion", "uci", "consulta"]
    SER = ["LN", "L52", "C1", "C", "C14"]
    NUEVOS = ["L52", "C1", "C", "C14"]
    ESPS = ["completo", "sin tendencia previa"]
    SUF = {"completo": "", "sin tendencia previa": "_sin_tendencia"}
    MAIN = Path(a_.out) / "1_main_model"
    DIAG = Path(a_.out) / "3_diagnostics_sensitivity"
    BLOCK = Path(a_.out) / "4_rates_and_bootstrap"
    AQUI = BLOCK / Path(__file__).stem
    AQUI.mkdir(parents=True, exist_ok=True)
    B37 = BLOCK / "01_rate_models_cohort_denominators"
    fT = Path(a_.data)
    fD = Path(a_.out) / "0_cohort_denominators" / "01_cohort_denominators" / "denominadores_cohorte_semanales.csv"
    fI22 = MAIN / "02_cumulative_impact" / "impacto_acumulado.csv"
    fI37 = B37 / "impacto_tasas.csv"
    fS37 = B37 / "sensibilidad_sin_tendencia.csv"
    fTC37 = B37 / "tasas_crudas_y_razones.csv"
    fS44 = DIAG / "04_sensitivity_table" / "sensibilidad_completa.csv"
    fE22 = {d: MAIN / "02_cumulative_impact" / f"extracciones_{d}.csv" for d in DES}
    fE37 = {(g, e, d): B37 / f"extracciones_{g}{SUF[e]}_{d}.csv" for g in NUEVOS for e in ESPS for d in DES}

    def rd(p, **kw):
        return pd.read_csv(p, **{**RT, **U8, **kw})

    # fit on the data
    def ajustar(y, X, off):
        mu = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().mu
        alpha = np.sum((y - mu) ** 2 - y) / np.sum(mu**2)
        assert alpha > 0, "non-positive moment estimate of alpha"
        return sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(), alpha

    ajustar44 = ajustar

    # ---------- common data
    T = rd(fT)
    n = len(T)
    T["fecha"] = pd.to_datetime(T.fec_inicio_SE)
    DEN = rd(fD)
    assert (
        (DEN.anio.to_numpy() == T.anio.to_numpy()).all()
        and (DEN.semana.to_numpy() == T.semana.to_numpy()).all()
        and (DEN.nv_semana.to_numpy() == T.nv_semanales.to_numpy()).all()
    ), "the cohort denominators are not aligned with the analysis table"
    PRE = {"hospitalizacion": "hosp_general", "uci": "uci", "consulta": "consulta_ext"}
    EN = {
        "hospitalizacion": "General hospitalization",
        "uci": "PICU admissions",
        "consulta": "Outpatient/emergency visits",
    }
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
    Xs = np.delete(X, names.index("tiempo_centrado"), axis=1)
    names_s = [k for k in names if k != "tiempo_centrado"]
    a, s = T.anio.to_numpy(), T.semana.to_numpy()
    post = ((a == 2025) & (s >= 47)) | (a == 2026)
    pre = ~post
    assert (post == (T.pre_post_RSVpreF == 1).to_numpy()).all()
    YS = {
        "L": {d: T[f"{PRE[d]}_lt1a"].to_numpy(float) for d in DES},
        "C1": {d: T[f"{PRE[d]}_1a"].to_numpy(float) for d in DES},
        "C": {d: T[f"{PRE[d]}_2a4a"].to_numpy(float) for d in DES},
    }
    YS["C14"] = {d: YS["C1"][d] + YS["C"][d] for d in DES}
    NV = T.nv_semanales.to_numpy(float)
    assert np.allclose(np.log(NV), T.log_nv.to_numpy(float), rtol=1e-14)
    DV = {
        "L52": DEN.den_menores_1a.to_numpy(float),
        "C1": DEN.den_12a23m.to_numpy(float),
        "C": DEN.den_2a4a.to_numpy(float),
        "C14": DEN.den_1a4a.to_numpy(float),
        "LN": NV,
    }
    OFF = {g: np.log(DV[g]) for g in NUEVOS}
    OFF["LN"] = T.log_nv.to_numpy(float)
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
    # periods: calendar months (week assigned to the month of its Wednesday) and stretches of the post-intervention period
    mie = T.fecha + pd.Timedelta(days=3)
    mes = mie.dt.month.to_numpy()
    am = mie.dt.year.to_numpy()
    MES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    MES_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    se_rango = lambda y, i, j: (a == y) & (s >= i) & (s <= j)
    PER = []
    for Y, M in [(2025, 11), (2025, 12)] + [(2026, m_) for m_ in range(1, 12)]:
        obj = post & (am == Y) & (mes == M)
        extra = (s >= 47) if (Y, M) == (2025, 11) else (s <= 45) if (Y, M) == (2026, 11) else np.ones(n, bool)
        parcial = (Y, M) in ((2025, 11), (2026, 11))
        refs = {
            str(y): pre & (am == y) & (mes == M) & extra for y in ((2023, 2024) if Y == 2025 else (2023, 2024, 2025))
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
    PT = {p["clave"]: p for p in PER}
    TRAMOS = [
        dict(
            clave="T1a",
            es="SE 47 a 53 de 2025",
            obj=se_rango(2025, 47, 53),
            refs={str(y_): se_rango(y_, 47, 53) for y_ in (2023, 2024)},
        ),
        dict(
            clave="T1b",
            es="SE 1 a 8 de 2026",
            obj=se_rango(2026, 1, 8),
            refs={str(y_): se_rango(y_, 1, 8) for y_ in (2023, 2024, 2025)},
        ),
    ] + [dict(clave=k, es=PT[k]["es"], obj=PT[k]["obj"], refs=PT[k]["refs"]) for k in ("T2", "T3", "T4", "T1")]
    TRAMOS.append(
        dict(
            clave="VP",
            es="SE 47/2025 a SE 45/2026 (ventana principal)",
            obj=post,
            refs={
                "2023-24": se_rango(2023, 47, 53) | se_rango(2024, 1, 45),
                "2024-25": se_rango(2024, 47, 53) | se_rango(2025, 1, 45),
            },
        )
    )
    TRD = {t["clave"]: t for t in TRAMOS}
    TRL = [t["clave"] for t in TRAMOS]
    CINCO = ["T1a", "T1b", "T2", "T3", "T4"]
    assert (
        (TRD["T1a"]["obj"] | TRD["T1b"]["obj"]).tolist() == TRD["T1"]["obj"].tolist()
        and (np.sum([TRD[k]["obj"] for k in CINCO], axis=0) == post).all()
        and all((m_ & post).sum() == 0 and m_.sum() > 0 for t in TRAMOS for m_ in t["refs"].values())
    )
    MASKS = {p["clave"]: p["obj"] for p in PER}
    MASKS.update({k: TRD[k]["obj"] for k in ("T1a", "T1b", "VP")})

    def ajuste(g, esp, d):
        Xm, nm = (X, names) if esp == "completo" else (Xs, names_s)
        Xc = Xm.copy()
        for z in ZERO:
            Xc[:, nm.index(z)] = 0
        y = YS[YG[g]][d]
        o = OFF[g]
        m, alpha = ajustar44(y, Xm, o)
        beta = np.asarray(m.params)
        fit = np.exp(Xm @ beta + o)
        cf = np.exp(Xc @ beta + o)
        rp = np.asarray(m.resid_pearson)
        sd = np.sqrt(fit + alpha * fit**2)
        return dict(
            y=y,
            X=Xm,
            Xc=Xc,
            names=nm,
            off=o,
            m=m,
            alpha=float(alpha),
            beta=beta,
            fit=fit,
            cf=cf,
            rp=rp,
            sd=sd,
            converge=bool(m.converged),
        )

    AJ = {(g, e, d): ajuste(g, e, d) for g in SER for e in ESPS for d in DES}
    # ---------- indices: one matrix per outcome and block length, shared by the five series and the two specifications
    IDX = {}
    for L in (8, 4, 13):
        rngb = np.random.default_rng(SEED)
        nb_ = int(np.ceil(n / L))
        for d in DES:
            ini = rngb.integers(0, n, size=(NREP, nb_))
            idx = ((ini[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(NREP, nb_ * L)[:, :n]
            IDX[(d, L)] = idx[:NR]

    def serie_rep(key):
        g, e, d, L = key
        A = AJ[(g, e, d)]
        idx = IDX[(d, L)]
        return np.rint(np.maximum(0, A["fit"][None, :] + A["rp"][idx] * A["sd"][None, :]))

    DES413 = DES

    RAW = {}
    BT = {}

    def correr(keys, pool):
        gen = ((k, AJ[k[:3]]["X"], AJ[k[:3]]["off"], serie_rep(k)) for k in keys)
        for clave, BB, al, est, exc in pool.imap_unordered(_trabajo, gen):
            RAW[clave] = (BB, al, est, exc)
        for k in keys:
            A = AJ[k[:3]]
            ys = serie_rep(k)
            BB, al, est, exc = RAW[k]
            ok = est == 0
            cbb = np.exp(A["Xc"] @ BB.T + A["off"][:, None]).T
            fbb = np.exp(A["X"] @ BB.T + A["off"][:, None]).T
            BT[k] = dict(
                ok=ok,
                est=est,
                al=al,
                exc=exc,
                BB=BB,
                Ob={m_: ys[:, mk].sum(axis=1) for m_, mk in MASKS.items()},
                Cb={m_: cbb[:, mk].sum(axis=1) for m_, mk in MASKS.items()},
                Ab=fbb[:, post].sum(axis=1),
                O={m_: float(A["y"][mk].sum()) for m_, mk in MASKS.items()},
                C={m_: float(A["cf"][mk].sum()) for m_, mk in MASKS.items()},
                A_=float(A["fit"][post].sum()),
            )

    def pv(v, nulo):
        B_ = len(v)
        return float(min(1.0, 2 * min((np.sum(v >= nulo) + 1) / (B_ + 1), (np.sum(v <= nulo) + 1) / (B_ + 1))))

    # ---------- point estimates and intervals from coefficient draws written by earlier scripts (shown next to the bootstrap)
    I22 = rd(fI22).query("ventana == 'a'").set_index("desenlace")
    I37 = rd(fI37)
    I37a = I37[I37.ventana == "a"].set_index(["modelo", "desenlace"])
    S37 = rd(fS37).set_index(["modelo", "desenlace"])
    S44 = rd(fS44)
    SB1 = S44[S44.codigo == "B1"].set_index("desenlace")
    pool = mp.Pool(procesos)
    K1 = [("LN", "completo", d, L) for L in (8, 4, 13) for d in (DES if L == 8 else DES413)]
    correr(K1, pool)
    # ---------- bootstrap of every series (the same indices in the five series and in the two specifications)
    K2 = [(g, e, d, 8) for g in SER for e in ESPS for d in DES if (g, e) != ("LN", "completo")] + [
        (g, "completo", d, L) for L in (4, 13) for g in SER if g != "LN" for d in DES413
    ]
    correr(K2, pool)
    pool.close()
    pool.join()
    KEYS = [(g, e, d, 8) for g in SER for e in ESPS for d in DES] + [
        (g, "completo", d, L) for L in (4, 13) for g in SER for d in DES413
    ]
    assert set(KEYS) == set(BT)
    EXTIC = {}
    for d in DES:
        EXTIC[("LN", "completo", d)] = (I22.RRR[d], I22.RRR_ic_inf[d], I22.RRR_ic_sup[d], "impacto_acumulado.csv")
        EXTIC[("LN", "sin tendencia previa", d)] = (
            SB1.RRR[d],
            SB1.RRR_ic_inf[d],
            SB1.RRR_ic_sup[d],
            "sensibilidad_completa.csv (B1)",
        )
        for g in NUEVOS:
            r = I37a.loc[(g, d)]
            EXTIC[(g, "completo", d)] = (
                r.RRR_vs_observado,
                r.RRR_vs_observado_ic_inf,
                r.RRR_vs_observado_ic_sup,
                "impacto_tasas.csv",
            )
            r = S37.loc[(g, d)]
            EXTIC[(g, "sin tendencia previa", d)] = (
                r.RRR_vs_observado,
                r.RRR_vs_observado_ic_inf,
                r.RRR_vs_observado_ic_sup,
                "sensibilidad_sin_tendencia.csv",
            )
    dentro = lambda lo, c, hi: bool(lo <= c <= hi)
    cero = lambda lo, hi: bool(lo <= 0 <= hi)
    rb = []
    for k in KEYS:
        g, e, d, L = k
        B = BT[k]
        ok = B["ok"]
        O, C_ = B["O"]["VP"], B["C"]["VP"]
        Ob, Cb = B["Ob"]["VP"][ok], B["Cb"]["VP"][ok]
        rr = 100 * (C_ - O) / C_
        var = 100 * (1 - Ob / Cb)
        fij = 100 * (1 - O / Cb)
        ex = EXTIC[(g, e, d)]
        est = B["est"]
        f_ = dict(
            serie=g,
            grupo_edad=NOM[g],
            denominador=DNOM[g],
            especificacion=e,
            desenlace=d,
            bloque_semanas=L,
            observado=O,
            contrafactual=C_,
            evitados=C_ - O,
            RRR=rr,
            ic_extracciones_inf=ex[1],
            ic_extracciones_sup=ex[2],
            fuente_ic_extracciones=ex[3],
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
            tipos_de_error="; ".join(sorted(set(B["exc"]))),
            alpha=AJ[(g, e, d)]["alpha"],
            alpha_mediana_replicas=float(np.nanmedian(B["al"])),
        )
        f_.update(
            obsvariable_contiene_central=dentro(f_["boot_obsvariable_inf"], rr, f_["boot_obsvariable_sup"]),
            obsfijo_contiene_central=dentro(f_["boot_obsfijo_inf"], rr, f_["boot_obsfijo_sup"]),
            ic_incluye_cero_extracciones=cero(ex[1], ex[2]),
            ic_incluye_cero_obsvariable=cero(f_["boot_obsvariable_inf"], f_["boot_obsvariable_sup"]),
            ic_incluye_cero_obsfijo=cero(f_["boot_obsfijo_inf"], f_["boot_obsfijo_sup"]),
            mas_de_20_sin_ajuste=bool((~ok).sum() > 20),
        )
        rb.append(f_)
    RB = pd.DataFrame(rb)
    RB.to_csv(AQUI / "rrr_bootstrap.csv", **Wk)
    fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"

    # ---------- infants under 1 year against each non-eligible group (paired replicates)
    def dif(gl, gc, e, d, L, m_):
        a1, b1 = BT[(gl, e, d, L)], BT[(gc, e, d, L)]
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

    dg = []
    for gl in ("LN", "L52"):
        for gc in ("C1", "C", "C14"):
            for e, L, dd in [(e, 8, DES) for e in ESPS] + [("completo", L, DES413) for L in (4, 13)]:
                for d in dd:
                    o = dif(gl, gc, e, d, L, "VP")
                    dg.append(
                        dict(
                            menores_1a=gl,
                            grupo=gc,
                            grupo_edad=f"menores de 1 año ({DNOM[gl]}) frente a {NOM[gc]}",
                            especificacion=e,
                            desenlace=d,
                            bloque_semanas=L,
                            **o,
                        )
                    )
    DG = pd.DataFrame(dg)
    DG.to_csv(AQUI / "diferencia_entre_grupos.csv", **Wk)

    # ---------- gap by stretch (blocks of 8 weeks)
    bt = []
    dt = []
    for g in SER:
        for e in ESPS:
            for d in DES:
                A = AJ[(g, e, d)]
                B = BT[(g, e, d, 8)]
                ok = B["ok"]
                y, fit = A["y"], A["fit"]
                fe = fE22[d] if (g, e) == ("LN", "completo") else fE37.get((g, e, d))
                cb = None
                if fe is not None:
                    Eb = rd(fe, index_col=0)
                    assert list(Eb.columns) == A["names"]
                    cb = np.exp(A["Xc"] @ Eb.to_numpy(float).T + A["off"][:, None]).T
                for t in TRAMOS:
                    m_ = t["clave"]
                    mk = t["obj"]
                    O, C_ = B["O"][m_], B["C"][m_]
                    Ob, Cb = B["Ob"][m_][ok], B["Cb"][m_][ok]
                    br = 100 * (1 - O / C_)
                    var = 100 * (1 - Ob / Cb)
                    fij = 100 * (1 - O / Cb)
                    r26 = O / C_
                    ra = {k: float(y[mm].sum() / fit[mm].sum()) for k, mm in t["refs"].items() if mm.sum()}
                    rv = np.array(list(ra.values()))
                    ge = q(100 * (1 - O / cb[:, mk].sum(axis=1))) if cb is not None else (np.nan, np.nan)
                    f_ = dict(
                        serie=g,
                        grupo_edad=NOM[g],
                        denominador=DNOM[g],
                        especificacion=e,
                        desenlace=d,
                        tramo=m_,
                        tramo_es=t["es"],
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
                        fuente_ic_extracciones=(
                            "NA: no hay extracciones guardadas de esta especificación"
                            if cb is None
                            else (
                                "extracciones guardadas del Modelo P"
                                if g == "LN"
                                else "extracciones guardadas del modelo en tasas"
                            )
                        ),
                        brecha_ajustado_vs_cf_pct=float(100 * (1 - fit[mk].sum() / C_)),
                        ref_razon_obs_ajustado_min=float(rv.min()),
                        ref_razon_obs_ajustado_max=float(rv.max()),
                        ref_razon_obs_ajustado_media=float(rv.mean()),
                        ref_n_anios=len(rv),
                        ref_detalle="; ".join(f"{k}: {v:.3f}" for k, v in ra.items()),
                        ref_semanas="; ".join(f"{k}: {int(mm.sum())}" for k, mm in t["refs"].items()),
                        brecha_calibrada_pct=float(100 * (1 - r26 / rv.mean())),
                        replicas_validas=int(ok.sum()),
                    )
                    f_.update(
                        obsfijo_contiene_central=dentro(f_["boot_obsfijo_inf"], br, f_["boot_obsfijo_sup"]),
                        obsvariable_contiene_central=dentro(f_["boot_obsvariable_inf"], br, f_["boot_obsvariable_sup"]),
                        extracciones_contiene_central=(dentro(ge[0], br, ge[1]) if cb is not None else "NA"),
                    )
                    f_["marca"] = "; ".join(
                        nm_
                        for nm_, c_ in (
                            (
                                "el IC con lo observado fijo no contiene el valor central",
                                f_["obsfijo_contiene_central"],
                            ),
                            (
                                "el IC con lo observado variable no contiene el valor central",
                                f_["obsvariable_contiene_central"],
                            ),
                            ("el IC de extracciones no contiene el valor central", f_["extracciones_contiene_central"]),
                        )
                        if c_ is False
                    )
                    bt.append(f_)
    for gl in ("LN", "L52"):
        for gc in ("C1", "C", "C14"):
            for e in ESPS:
                for d in DES:
                    for t in TRAMOS:
                        o = dif(gl, gc, e, d, 8, t["clave"])
                        o["marca"] = "; ".join(
                            nm_
                            for nm_, c_ in (
                                (
                                    "el IC con lo observado fijo no contiene el valor central",
                                    o["obsfijo_contiene_central"],
                                ),
                                (
                                    "el IC con lo observado variable no contiene el valor central",
                                    o["obsvariable_contiene_central"],
                                ),
                            )
                            if not c_
                        )
                        dt.append(
                            dict(
                                menores_1a=gl,
                                grupo=gc,
                                grupo_edad=f"menores de 1 año ({DNOM[gl]}) frente a {NOM[gc]}",
                                especificacion=e,
                                desenlace=d,
                                tramo=t["clave"],
                                tramo_es=t["es"],
                                n_semanas=int(t["obj"].sum()),
                                **o,
                            )
                        )
    BRT = pd.DataFrame(bt)
    BRT.to_csv(AQUI / "brecha_por_tramo.csv", **Wk)
    DFT = pd.DataFrame(dt)
    DFT.to_csv(AQUI / "diferencia_por_tramo.csv", **Wk)
    # replicates of the blocks of 8 weeks
    for d in DES:
        fr = []
        for g in SER:
            for e in ESPS:
                B = BT[(g, e, d, 8)]
                x = pd.DataFrame(
                    dict(
                        replica=np.arange(NR), serie=g, especificacion=e, ajusta=B["ok"], estado=B["est"], alpha=B["al"]
                    )
                )
                for m_ in ["VP"] + [k for k in TRL if k != "VP"]:
                    x[f"observado_{m_}"] = B["Ob"][m_]
                    x[f"contrafactual_{m_}"] = B["Cb"][m_]
                fr.append(x)
        pd.concat(fr, ignore_index=True).to_csv(AQUI / f"replicas_bloques8_{d}.csv", **Wk)

    # ---------- formatted table of the groups (built only from files on disk)
    K = pd.read_csv(AQUI / "rrr_bootstrap.csv", **RT, **U8)
    K = K[K.bloque_semanas == 8].set_index(["serie", "especificacion", "desenlace"])
    KD = pd.read_csv(AQUI / "diferencia_entre_grupos.csv", **RT, **U8)
    KD = KD[KD.bloque_semanas == 8].set_index(["menores_1a", "grupo", "especificacion", "desenlace"])
    TC = rd(fTC37)
    M_ = "\u2212"
    en3 = lambda v, lo, hi, dd=1: f"{v:.{dd}f} ({lo:.{dd}f} to {hi:.{dd}f})".replace("-", M_)
    RAYA = "\u2014"
    SEN = {
        "LN": "Infants <1 year (weekly live births; Model P)",
        "L52": "Infants <1 year (52-week birth cohort)",
        "C1": "12\u201323 months (birth cohort)",
        "C": "2\u20134 years (birth cohort)",
        "C14": "1\u20134 years (birth cohort)",
    }
    LEN = {"LN": "weekly live births", "L52": "52-week birth cohort"}
    ts = []

    def celda(fila, col, txt):
        fila[col] = txt

    for g in SER:
        for d in DES:
            r = {"Series": SEN[g], "Outcome": EN[d]}
            kc = K.loc[(g, "completo", d)]
            ks = K.loc[(g, "sin tendencia previa", d)]
            celda(r, "Observed events", f"{kc.observado:,.0f}")
            celda(r, "Counterfactual events", f"{kc.contrafactual:,.0f}")
            celda(r, "RRR, full model, % (95% CI)", en3(kc.RRR, kc.boot_obsvariable_inf, kc.boot_obsvariable_sup))
            r["p-value"] = fp(kc.p_obsvariable)
            celda(
                r,
                "RRR, no pre-intervention trend, % (95% CI)",
                en3(ks.RRR, ks.boot_obsvariable_inf, ks.boot_obsvariable_sup),
            )
            for e, ee in (("completo", "full model"), ("sin tendencia previa", "no pre-intervention trend")):
                for gl in ("LN", "L52"):
                    col = f"Relative reduction in infants <1 year ({LEN[gl]}) vs. this group, {ee}, % (95% CI)"
                    if g in ("C1", "C", "C14"):
                        k_ = KD.loc[(gl, g, e, d)]
                        celda(
                            r,
                            col,
                            en3(k_.reduccion_relativa_pct, k_.reduccion_obsvariable_inf, k_.reduccion_obsvariable_sup),
                        )
                    else:
                        r[col] = RAYA
            for an in (2023, 2024, 2025, 2026):
                k_ = TC[TC.tipo.str.startswith("1") & (TC.desenlace == d) & (TC.grupo == g) & (TC.anio == an)]
                assert len(k_) == 1
                celda(r, f"Rate per 1,000, EW 1\u201345, {an}", f"{k_.tasa_x1000.iloc[0]:,.1f}")
            for cmp_, ce in (("2026/2025", "2026/2025"), ("2026/2023-2025", "2026/2023\u20132025")):
                k_ = TC[TC.tipo.str.startswith("2") & (TC.desenlace == d) & (TC.grupo == g) & (TC.comparacion == cmp_)]
                assert len(k_) == 1
                k_ = k_.iloc[0]
                celda(r, f"Rate ratio {ce} (95% CI)", en3(k_.razon, k_.ic_inf, k_.ic_sup, 2))
            for cmp_, ce in (("2026/2025", "2026/2025"), ("2026/2023-2025", "2026/2023\u20132025")):
                for gl in ("LN", "L52"):
                    col = f"Ratio of rate ratios {ce}, infants <1 year ({LEN[gl]}) / this group (95% CI)"
                    if g in ("C1", "C", "C14"):
                        k_ = TC[
                            TC.tipo.str.startswith("3")
                            & (TC.desenlace == d)
                            & (TC.grupo == f"{gl}/{g}")
                            & (TC.comparacion == cmp_)
                        ]
                        assert len(k_) == 1
                        k_ = k_.iloc[0]
                        celda(r, col, en3(k_.razon, k_.ic_inf, k_.ic_sup, 2))
                    else:
                        r[col] = RAYA
            ts.append(r)
    NOTA = (
        "Note. Observed and counterfactual events and RRR refer to the main window (EW 47/2025 to EW 45/2026). Each series was fitted as a rate model (negative binomial, log offset = denominator of the series; full model, or the same model without the pre-intervention trend term). "
        f"RRR and relative-reduction 95% CIs: residual moving-block bootstrap (Pearson residuals, circular blocks of 8 weeks, {NREP:,} replicates, model and dispersion parameter refitted in each replicate; observed counts also vary between replicates), 2.5th and 97.5th percentiles; p-values are two-sided bootstrap p-values with the (+1)/(B+1) correction. "
        "The same blocks of weeks were resampled in all series (paired resampling); relative reduction in infants vs. a group = 100 x (1 - R), R = (observed/counterfactual in infants) / (observed/counterfactual in the group). "
        f"Rates per 1,000 (EW 1\u201345 of each year): events per 1,000 live births of the same weeks for the weekly-live-births series, and events per 1,000 of the mean weekly cohort for the cohort series. Rate ratios and ratios of rate ratios: paired moving-block bootstrap by calendar week (4-week blocks, {NREP:,} replicates), 2.5th and 97.5th percentiles; 2026/2023\u20132025 = 2026 rate over the pooled rate of the three years."
    )
    TS = pd.DataFrame(ts)
    TSn = pd.concat([TS, pd.DataFrame([{c: (NOTA if c == "Series" else "") for c in TS.columns}])], ignore_index=True)
    TSn.to_csv(AQUI / "grupos_en_tasas_formateada.csv", index=False, encoding="utf-8-sig")
    print("outputs written to:", AQUI)


if __name__ == "__main__":
    main()
