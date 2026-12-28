"""Weekly rolling birth-cohort denominators of four age groups.

What it does
    Joins two weekly series of live births into one continuous series and, for every week t of the analysis table,
    adds up the live births of the weeks in which the children who belong to each age group at week t were born.
    The week t itself is not included. Birth windows:
    - infants under 1 year (den_menores_1a): weeks t-52 to t-1;
    - children aged 12 to 23 months (den_12a23m): weeks t-104 to t-53;
    - children aged 2 to 4 years (den_2a4a): weeks t-260 to t-105;
    - children aged 1 to 4 years (den_1a4a): weeks t-260 to t-53 (the sum of the two previous ones).
    For each denominator the table also gives the first and the last week of birth of its window. If a window starts
    before the first week of the live-births series, the script stops: nothing is imputed. It also stops if a week is
    repeated in the joined series or if the weeks of a year are not numbered consecutively from 1.

Columns used
    Weekly series of live births (--births): anio, semana, fec_inicio_SE, nv; only the weeks of 2018 to 2022.
    Analysis table (--data): anio, semana, fec_inicio_SE, nv_semanales (live births of the weeks from 2023 onwards).

Reads
    --data    weekly analysis table (CSV)
    --births  weekly series of live births (CSV)

Writes, in <out>/0_cohort_denominators/01_cohort_denominators/
    denominadores_cohorte_semanales.csv (one row per week of the analysis table)

The two tables have one row per epidemiological week (aggregated counts) and are not distributed with the code.
"""

import argparse
from pathlib import Path
import numpy as np, pandas as pd


def read_args():
    """Command-line arguments: paths of the two weekly tables and root folder for the outputs."""
    ap = argparse.ArgumentParser(description="Weekly rolling birth-cohort denominators of four age groups.")
    ap.add_argument("--data", default="data/analysis_table.csv", help="weekly aggregated analysis table (CSV)")
    ap.add_argument(
        "--births", default="data/weekly_live_births.csv", help="weekly aggregated series of live births (CSV)"
    )
    ap.add_argument("--out", default="outputs", help="root folder for the outputs")
    return ap.parse_args()


ARGS = read_args()
AQUI = Path(ARGS.out) / "0_cohort_denominators" / Path(__file__).stem
AQUI.mkdir(parents=True, exist_ok=True)
U8 = dict(encoding="utf-8-sig")


def se(a, w):
    return f"{int(a)}-SE{int(w):02d}"


T = pd.read_csv(Path(ARGS.data))
S16 = pd.read_csv(Path(ARGS.births), **U8)
H = S16[S16.anio.between(2018, 2022)].copy()
P1 = pd.DataFrame(dict(anio=H.anio, semana=H.semana, fec_inicio_SE=H.fec_inicio_SE, nv=H.nv.astype(int)))
P2 = pd.DataFrame(dict(anio=T.anio, semana=T.semana, fec_inicio_SE=T.fec_inicio_SE, nv=T.nv_semanales.astype(int)))
W = pd.concat([P1, P2], ignore_index=True).sort_values(["anio", "semana"]).reset_index(drop=True)
assert not W.duplicated(["anio", "semana"]).any(), "a week is repeated in the joined series of live births"
assert all(
    (g.semana.to_numpy() == np.arange(1, len(g) + 1)).all() for _, g in W.groupby("anio")
), "the weeks of a year are not numbered consecutively from 1 in the joined series of live births"
nv = W.nv.to_numpy(float)
cs = np.concatenate([[0.0], np.cumsum(nv)])
i0 = int(np.flatnonzero((W.anio == 2023) & (W.semana == 1))[0])
DEF = {"menores_1a": (52, 1), "12a23m": (104, 53), "2a4a": (260, 105)}
D = W.iloc[i0:][["anio", "semana", "fec_inicio_SE", "nv"]].reset_index(drop=True).rename(columns={"nv": "nv_semana"})
idx = np.arange(i0, len(W))
lab = [se(a, w) for a, w in zip(W.anio, W.semana)]
for k, (lejos, cerca) in DEF.items():
    assert (idx - lejos >= 0).all(), f"{k}: weeks of birth are missing before the first week of the analysis table"
    D[f"den_{k}"] = (cs[idx - cerca + 1] - cs[idx - lejos]).astype(int)
    D[f"{k}_primera_semana_nac"] = [lab[i - lejos] for i in idx]
    D[f"{k}_ultima_semana_nac"] = [lab[i - cerca] for i in idx]
D["den_1a4a"] = D.den_12a23m + D.den_2a4a
D["1a4a_primera_semana_nac"] = D["2a4a_primera_semana_nac"]
D["1a4a_ultima_semana_nac"] = D["12a23m_ultima_semana_nac"]
D = D[
    [
        "anio",
        "semana",
        "fec_inicio_SE",
        "nv_semana",
        "den_menores_1a",
        "menores_1a_primera_semana_nac",
        "menores_1a_ultima_semana_nac",
        "den_12a23m",
        "12a23m_primera_semana_nac",
        "12a23m_ultima_semana_nac",
        "den_2a4a",
        "2a4a_primera_semana_nac",
        "2a4a_ultima_semana_nac",
        "den_1a4a",
        "1a4a_primera_semana_nac",
        "1a4a_ultima_semana_nac",
    ]
]
D.to_csv(AQUI / "denominadores_cohorte_semanales.csv", index=False, **U8)
