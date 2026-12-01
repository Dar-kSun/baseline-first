"""Does effective sample size really saturate in depth? Check it against measured data.

    python scripts/03_saturation_check.py

The planner (`baseline-first plan`) rests on one claim: under the Kish design
effect, n_eff = K*m / (1 + (m-1)*ICC) approaches K/ICC as cells per perturbation
m grows, so past a point depth buys almost nothing and only more perturbations
move the number. This script checks that claim numerically at the ICC this repo
actually measured, rather than at a convenient one:

1. The limit holds: n_eff(K, m) -> K/ICC from below, monotonically, and within
   floating-point tolerance of the closed form at large m.
2. Norman 2019's own realised design is compared with its ceiling, so the
   saturation statement is anchored to a real dataset.
3. The exchange rate (how much depth one more perturbation is worth) is checked
   by solving n_eff(K, m + d) = n_eff(K + 1, m) exactly.

Reads `results/effective_n/summary.csv` (written by
`scripts/02_effective_n_survey.py`), so the ICC is measured, not assumed.
Writes `results/plan/saturation.csv` and prints the table recorded in
`docs/findings.md`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_first.plan import ceiling, extra_depth_matching_one_perturbation, n_eff

SUMMARY = Path("results/effective_n/summary.csv")
OUT = Path("results/plan")
DEPTHS = (1, 10, 100, 382, 1_000, 10_000, 100_000, 1_000_000)


def saturation_table(n_perturbations: int, icc: float) -> pd.DataFrame:
    """n_eff against depth at a fixed library size, as a fraction of the ceiling."""
    cap = ceiling(n_perturbations, icc)
    rows = []
    for m in DEPTHS:
        value = n_eff(n_perturbations, m, icc)
        rows.append(
            {
                "cells_per_perturbation": m,
                "cells_total": n_perturbations * m,
                "n_eff": value,
                "fraction_of_ceiling": value / cap,
                "n_eff_per_1000_extra_cells": (
                    (n_eff(n_perturbations, m + 1, icc) - value) * 1000.0
                ),
            }
        )
    return pd.DataFrame(rows)


def check(label: str, passed: bool) -> bool:
    print(f"  [{'ok' if passed else 'FAILED'}] {label}")
    return passed


def main() -> int:
    if not SUMMARY.exists():
        print(f"{SUMMARY} is missing; run scripts/02_effective_n_survey.py first")
        return 1
    measured = pd.read_csv(SUMMARY).set_index("dataset")
    norman = measured.loc["norman2019"]
    icc = float(norman["icc_median"])
    conditions = int(norman["n_conditions"])
    cells = int(norman["n_cells"])
    depth = cells / conditions
    cap = ceiling(conditions, icc)
    realised = n_eff(conditions, depth, icc)

    print(f"Norman 2019 as measured: {cells:,} cells, {conditions} conditions, ICC {icc:.6g}")
    print(f"  mean depth {depth:,.1f} cells per condition")
    print(f"  n_eff {realised:,.0f}; ceiling K/ICC {cap:,.0f}; {realised / cap:.1%} of it")

    ok = True
    # 1. The limit, checked numerically rather than quoted.
    huge = n_eff(conditions, 10**9, icc)
    ok &= check("n_eff approaches K/ICC as depth grows", abs(huge / cap - 1) < 1e-6)
    curve = [n_eff(conditions, m, icc) for m in DEPTHS]
    ok &= check("n_eff increases monotonically in depth", all(np.diff(curve) > 0))
    ok &= check("n_eff never exceeds the ceiling", max(curve) < cap)
    # 2. Saturation: the second half of a 100x increase in depth buys almost nothing.
    at_depth = n_eff(conditions, depth, icc)
    doubled = n_eff(conditions, 2 * depth, icc)
    hundred = n_eff(conditions, 100 * depth, icc)
    ok &= check(
        f"doubling Norman's depth adds {doubled / at_depth - 1:.1%}, 100x adds "
        f"{hundred / at_depth - 1:.1%}",
        doubled / at_depth < 1.10,
    )
    # 3. Breadth: one more perturbation is worth this much depth, solved exactly.
    extra = extra_depth_matching_one_perturbation(conditions, depth, icc)
    ok &= check(
        "the exchange rate solves n_eff(K, m+d) = n_eff(K+1, m)",
        extra is not None
        and abs(n_eff(conditions, depth + extra, icc) / n_eff(conditions + 1, depth, icc) - 1)
        < 1e-9,
    )
    if extra is not None:
        print(
            f"  one more perturbation ({depth:,.0f} cells) = {extra:,.0f} more cells in every "
            f"one of {conditions} conditions, i.e. {conditions * extra / depth:,.1f}x its cells"
        )

    table = saturation_table(conditions, icc)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "saturation.csv", index=False)
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    print(f"\nwrote {OUT / 'saturation.csv'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
