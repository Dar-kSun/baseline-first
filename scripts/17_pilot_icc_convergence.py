"""How large must a pilot be before its ICC is worth planning on?

`baseline-first plan` refuses to run without an ICC and tells the user to
measure one from a pilot. That advice is load-bearing and, until this script,
unquantified: the cost-optimal depth is

    m* = sqrt(r * (1 - ICC) / ICC)

so m* scales as roughly 1/sqrt(ICC). A pilot whose ICC is wrong by a factor of
two moves the recommended depth by a factor of about 1.4. If a pilot small
enough to actually run cannot pin ICC down to better than that, the pilot pitch
has to change, and this script is written to report that outcome as readily as
the comfortable one.

Method. Draw pilots of K perturbations x m cells from Norman 2019, re-measure
the median per-gene ICC exactly as `effective_n` does (including re-selecting
the 2,000 most variable genes *within the pilot*, which is what a real pilot
would have to do), and compare against the full-data value. Repeat at many
seeds and report the spread, not just the mean: the question is not whether a
small pilot is right on average, it is whether any single pilot you actually
run can be trusted.

Criterion, fixed before looking: a pilot size passes if its 10th-90th
percentile interval over seeds lies inside [reference / 2, reference * 2],
i.e. a single pilot of that size is unlikely to be wrong by a factor of two.

Writes results/pilot_icc/{convergence.csv,summary.md,pilot_icc.png}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_first.data import load_norman2019
from baseline_first.data.schema import CONTROL
from baseline_first.effective_n import effective_n

PERTURBATIONS = (10, 20, 30, 50, 100)
CELLS = (25, 50, 100, 200)
N_SEEDS = 20
N_GENES = 2000
OUT = Path("results/pilot_icc")


def pilot_icc(X, labels, perturbations, n_perturbations, n_cells, rng) -> dict | None:
    """Median ICC of one simulated pilot, or None if it cannot be drawn."""
    eligible = [p for p in perturbations if (labels == p).sum() >= n_cells]
    if len(eligible) < n_perturbations:
        return None
    chosen = rng.choice(eligible, n_perturbations, replace=False)
    rows = [rng.choice(np.flatnonzero(labels == p), n_cells, replace=False) for p in chosen]
    index = np.sort(np.concatenate(rows))
    result = effective_n(X[index], labels[index], n_top_genes=N_GENES)
    return {
        "icc_median": result.icc_median,
        "icc_q1": result.icc_iqr[0],
        "icc_q3": result.icc_iqr[1],
        "n_eff": result.n_eff,
        "m0": result.m0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    adata = load_norman2019()
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    X = adata.X
    perturbations = np.array(sorted({p for p in labels if p != CONTROL}))

    # The reference: the whole dataset, measured the way the survey measures it.
    full = effective_n(X, labels, n_top_genes=N_GENES)
    reference = full.icc_median
    print(f"reference ICC (all {full.n_conditions} conditions): {reference:.7f}", flush=True)

    rows = []
    for n_perturbations in PERTURBATIONS:
        for n_cells in CELLS:
            start = time.time()
            for seed in range(args.seeds):
                rng = np.random.default_rng([20261209, n_perturbations, n_cells, seed])
                drawn = pilot_icc(X, labels, perturbations, n_perturbations, n_cells, rng)
                if drawn is None:
                    print(f"  {n_perturbations}x{n_cells}: infeasible", flush=True)
                    break
                rows.append(
                    {
                        "n_perturbations": n_perturbations,
                        "cells_per_perturbation": n_cells,
                        "cells": n_perturbations * n_cells,
                        "seed": seed,
                        **drawn,
                    }
                )
            print(
                f"  {n_perturbations:3d} x {n_cells:3d} cells done in {time.time() - start:5.1f}s",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame["ratio_to_full"] = frame["icc_median"] / reference
    frame.to_csv(args.out / "convergence.csv", index=False)

    summary = (
        frame.groupby(["n_perturbations", "cells_per_perturbation", "cells"])["icc_median"]
        .agg(
            mean="mean",
            sd="std",
            p10=lambda s: s.quantile(0.10),
            p90=lambda s: s.quantile(0.90),
            lo="min",
            hi="max",
        )
        .reset_index()
    )
    summary["bias"] = summary["mean"] / reference
    summary["p10_ratio"] = summary["p10"] / reference
    summary["p90_ratio"] = summary["p90"] / reference
    # Fixed in advance: the 10th-90th percentile interval inside a factor of two.
    summary["within_2x"] = (summary["p10_ratio"] >= 0.5) & (summary["p90_ratio"] <= 2.0)
    summary = summary.sort_values("cells").reset_index(drop=True)
    summary.to_csv(args.out / "summary.csv", index=False)

    passing = summary[summary["within_2x"]]
    smallest = passing.iloc[0] if len(passing) else None
    write_summary(args.out, frame, summary, reference, smallest, full)
    figure(args.out / "pilot_icc.png", summary, reference)

    print(f"\nreference {reference:.7f}", flush=True)
    print(summary.to_string(index=False), flush=True)
    if smallest is None:
        print("\nNO pilot size tested keeps the ICC inside a factor of two.", flush=True)
    else:
        print(
            f"\nsmallest passing pilot: {int(smallest['n_perturbations'])} x "
            f"{int(smallest['cells_per_perturbation'])} = {int(smallest['cells'])} cells",
            flush=True,
        )
    print(f"total {time.time() - started:.0f}s -> {args.out}", flush=True)
    return 0


def write_summary(out: Path, frame, summary, reference, smallest, full) -> None:
    lines = [
        "# How large must a pilot be for its ICC to be stable?",
        "",
        f"Command: `python scripts/17_pilot_icc_convergence.py`. "
        f"{len(frame):,} pilots drawn from Norman 2019.",
        "",
        f"Reference: the full dataset, {full.n_cells:,} cells in {full.n_conditions} "
        f"conditions, median per-gene ICC over {full.n_genes:,} genes = "
        f"**{reference:.7f}**.",
        "",
        "Criterion fixed before looking: the 10th-90th percentile of the median ICC "
        "across seeds must lie inside a factor of two of that reference.",
        "",
        "| pilot | cells | mean ICC | mean / full | 10th-90th pct | as a ratio | within 2x |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {int(row['n_perturbations'])} x {int(row['cells_per_perturbation'])} "
            f"| {int(row['cells']):,} | {row['mean']:.5f} | {row['bias']:.2f}x "
            f"| {row['p10']:.5f} - {row['p90']:.5f} "
            f"| {row['p10_ratio']:.2f}x - {row['p90_ratio']:.2f}x "
            f"| {'yes' if row['within_2x'] else 'no'} |"
        )
    lines += ["", "## What this says", ""]
    if smallest is None:
        lines.append(
            "**No pilot size tested here pins the ICC down to within a factor of two.** "
            "The pilot pitch has to be qualified accordingly."
        )
    else:
        lines.append(
            f"The smallest pilot meeting the criterion is "
            f"**{int(smallest['n_perturbations'])} perturbations x "
            f"{int(smallest['cells_per_perturbation'])} cells "
            f"= {int(smallest['cells']):,} cells**."
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "reference_icc": float(reference),
                "n_pilots": int(len(frame)),
                "smallest_passing": None
                if smallest is None
                else {
                    "n_perturbations": int(smallest["n_perturbations"]),
                    "cells_per_perturbation": int(smallest["cells_per_perturbation"]),
                    "cells": int(smallest["cells"]),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def figure(target: Path, summary, reference) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    colours = ["#C44E52", "#4C72B0", "#55A868", "#937860"]
    for colour, (cells, part) in zip(
        colours, summary.groupby("cells_per_perturbation"), strict=False
    ):
        part = part.sort_values("n_perturbations")
        left.plot(
            part["n_perturbations"], part["mean"], "o-", color=colour, label=f"{cells} cells each"
        )
        left.fill_between(
            part["n_perturbations"], part["p10"], part["p90"], color=colour, alpha=0.18
        )
    left.axhline(reference, color="black", ls="--", lw=1)
    left.annotate(
        f"full data {reference:.4f}",
        (summary["n_perturbations"].max(), reference),
        textcoords="offset points",
        xytext=(-4, 5),
        ha="right",
        fontsize=8,
    )
    left.axhspan(reference / 2, reference * 2, color="black", alpha=0.06)
    left.set_xlabel("perturbations in the pilot")
    left.set_ylabel("median ICC measured")
    left.set_title("A pilot's ICC against the full dataset's")
    left.legend(fontsize=8)

    for colour, (cells, part) in zip(
        colours, summary.groupby("cells_per_perturbation"), strict=False
    ):
        part = part.sort_values("cells")
        right.plot(
            part["cells"],
            part["p90_ratio"] / part["p10_ratio"],
            "o-",
            color=colour,
            label=f"{cells} cells each",
        )
    right.axhline(4.0, color="black", ls="--", lw=1)
    right.annotate(
        "a factor-of-two interval",
        (summary["cells"].max(), 4.0),
        textcoords="offset points",
        xytext=(-4, 5),
        ha="right",
        fontsize=8,
    )
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("cells in the pilot")
    right.set_ylabel("width of the 10th-90th interval (x)")
    right.set_title("How wide the estimate still is")
    right.legend(fontsize=8)
    fig.suptitle("How large a pilot must be before its ICC is worth planning on", fontsize=11)
    fig.text(
        0.5,
        0.005,
        "Norman 2019, 20 seeds per point; HVGs re-selected within each pilot, as a real "
        "pilot would have to. Shaded band: 10th-90th percentile over seeds. Grey band on "
        "the left: a factor of two either side of the full-data value.",
        ha="center",
        fontsize=7.5,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
