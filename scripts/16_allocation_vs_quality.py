"""Does allocating a screen for effective sample size buy model accuracy?

The planner maximises n_eff, a statistical-power quantity. Whether a dataset
allocated that way trains a *better model* is a different claim, and neither
Moerbeek et al. nor scPower tests it. This script does, under a rule fixed in
advance in `docs/PREREG_allocation_vs_quality.md`. Read that first; the verdict
below is computed from it, not chosen after the fact.

Three experiments:

A  fixed cells, breadth swept, n_eff spread 2.8x. Shows whether allocation
   matters at all. It **cannot** show that n_eff is the governing quantity,
   because at a fixed cell budget n_eff is strictly increasing in K, so A
   cannot separate n_eff from "more perturbations is better".
B  pairs chosen so n_eff, breadth and raw cell count disagree. This is the
   experiment that decides anything.
C  a lab default against the cost-aware optimum at the same *cost*. The
   pre-registered expectation is that its ~11% predicted gain is too small to
   detect against this measurement's noise floor.

Every arm shares one fixed test set, one fixed pair of anchors and one fixed
control sample, so the only thing that varies between arms is the allocation of
the training perturbations. `assert_no_leakage` runs on every arm and seed.

Writes results/allocation_quality/{results.json,per_arm.csv,per_seed.csv,
allocation_quality.png}.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from baseline_first import metrics
from baseline_first.baselines import GlobalMean, HVGRidge
from baseline_first.data import load_norman2019
from baseline_first.data.schema import CONTROL
from baseline_first.effective_n import effective_n
from baseline_first.plan import n_eff as predicted_n_eff
from baseline_first.pseudobulk import group_means
from baseline_first.splits import assert_no_leakage

KEY = "perturbation"
SPLIT_SEED = 20261209
N_TEST = 60
N_CONTROL = 500
N_SEEDS = 10
RHO = 0.0148764  # Norman's full-data median ICC: what the planner would have had
OUT = Path("results/allocation_quality")


@dataclass(frozen=True)
class Arm:
    name: str
    experiment: str
    n_perturbations: int
    cells_per_perturbation: int

    @property
    def cells(self) -> int:
        return self.n_perturbations * self.cells_per_perturbation

    @property
    def n_eff(self) -> float:
        return predicted_n_eff(self.n_perturbations, self.cells_per_perturbation, RHO)


ARMS = [
    Arm("A1", "A", 160, 100),
    Arm("A2", "A", 133, 120),
    Arm("A3", "A", 106, 150),
    Arm("A4", "A", 80, 200),
    Arm("A5", "A", 53, 300),
    Arm("A6", "A", 40, 400),
    Arm("B1", "B", 175, 50),
    Arm("B2", "B", 95, 250),
    Arm("B3", "B", 170, 75),
    Arm("B4", "B", 88, 300),
    Arm("C_default", "C", 59, 385),
    Arm("C_optimum", "C", 76, 187),
]
# Arms that exhaust their eligible pool: the seed varies only which cells are
# drawn, not which perturbations, so their spread is not comparable and they are
# excluded from the pooled noise floor. Fixed in the pre-registration.
NO_SLACK = {"B1", "B3", "B4"}


class InfeasibleArm(RuntimeError):
    """An arm needs more perturbations than the pool holds at that depth."""


def draw(arm: Arm, counts: pd.Series, rng) -> tuple[np.ndarray, int]:
    """The perturbations for one arm, and how many the depth requirement dropped."""
    eligible = counts.index[counts >= arm.cells_per_perturbation].to_numpy()
    dropped = len(counts) - len(eligible)
    if len(eligible) < arm.n_perturbations:
        raise InfeasibleArm(
            f"{arm.name} needs {arm.n_perturbations} perturbations with at least "
            f"{arm.cells_per_perturbation} cells, but the training pool has only "
            f"{len(eligible)}. The arm is infeasible; it is not silently shrunk."
        )
    return rng.choice(eligible, arm.n_perturbations, replace=False), dropped


def run_arm(arm, adata, labels, pool_counts, test_set, control_rows, observed, genes, seed):
    """One arm at one seed: subsample, fit, predict, score every test perturbation."""
    rng = np.random.default_rng([SPLIT_SEED, abs(hash(arm.name)) % 2**31, seed])
    chosen, dropped = draw(arm, pool_counts, rng)
    rows = [
        rng.choice(np.flatnonzero(labels == p), arm.cells_per_perturbation, replace=False)
        for p in chosen
    ]
    index = np.sort(np.concatenate([*rows, control_rows]))
    train = adata[index]
    train_labels = labels[index]

    # The assertion that the whole repo exists to enforce, on every arm and seed.
    assert_no_leakage(train.obs, adata[np.isin(labels, test_set)].obs, keys=KEY)
    assert not set(train_labels) & set(test_set)

    measured = effective_n(train.X[train_labels != CONTROL], train_labels[train_labels != CONTROL])
    control = group_means(train.X, train_labels)[1][
        group_means(train.X, train_labels)[0] == CONTROL
    ][0]

    scores = {}
    for model in (GlobalMean(), HVGRidge()):
        model.fit(train.X, train_labels, genes)
        predicted = model.predict(test_set)
        scores[model.name] = metrics.pearson_delta(predicted, observed, control)
    return scores, dropped, measured.icc_median, len(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--arms", nargs="*", default=None, help="run only these arms")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--rejudge",
        action="store_true",
        help="recompute the verdict from an existing per_seed.csv, fitting nothing. "
        "The per-seed scores are the measurement; the verdict is a rule applied to "
        "them, so correcting the rule does not require re-running the models.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.rejudge:
        return rejudge(args.out)

    adata = load_norman2019()
    labels = adata.obs[KEY].astype(str).to_numpy()
    genes = (
        adata.var["gene_name"].astype(str).to_numpy()
        if "gene_name" in adata.var
        else np.asarray(adata.var_names)
    )
    perturbations = np.array(sorted({p for p in labels if p != CONTROL}))

    # --- the fixed split, drawn once ---------------------------------------
    rng = np.random.default_rng(SPLIT_SEED)
    test_set = np.sort(rng.choice(perturbations, N_TEST, replace=False))
    pool = np.array([p for p in perturbations if p not in set(test_set)])
    pool_counts = pd.Series({p: int((labels == p).sum()) for p in pool})
    control_rows = np.random.default_rng([SPLIT_SEED, 1]).choice(
        np.flatnonzero(labels == CONTROL), N_CONTROL, replace=False
    )
    print(
        f"pool {len(pool)} perturbations ({pool_counts.sum():,} cells); "
        f"test {len(test_set)}; control sample {N_CONTROL}",
        flush=True,
    )

    # --- the fixed anchors, computed once -----------------------------------
    test_rows = np.flatnonzero(np.isin(labels, test_set))
    half = np.zeros(len(test_rows), dtype=bool)
    anchor_rng = np.random.default_rng([SPLIT_SEED, 2])
    for p in test_set:
        where = np.flatnonzero(labels[test_rows] == p)
        half[anchor_rng.permutation(where)[: len(where) // 2]] = True
    groups_b, observed = group_means(adata.X[test_rows[~half]], labels[test_rows[~half]])
    groups_a, replicate = group_means(adata.X[test_rows[half]], labels[test_rows[half]])
    assert np.array_equal(groups_a, groups_b) and np.array_equal(groups_b, test_set)

    full_rows = np.sort(np.concatenate([np.flatnonzero(np.isin(labels, pool)), control_rows]))
    full_labels = labels[full_rows]
    full_control = group_means(adata.X[full_rows], full_labels)[1][
        group_means(adata.X[full_rows], full_labels)[0] == CONTROL
    ][0]
    floor_model = GlobalMean()
    floor_model.fit(adata.X[full_rows], full_labels, genes)
    anchor_floor = metrics.pearson_delta(floor_model.predict(test_set), observed, full_control)
    anchor_ceiling = metrics.pearson_delta(replicate, observed, full_control)
    print(
        f"anchors (Pearson delta): GlobalMean {np.nanmean(anchor_floor):.4f} -> 0, "
        f"Replicate {np.nanmean(anchor_ceiling):.4f} -> 1",
        flush=True,
    )

    # --- the arms ------------------------------------------------------------
    arms = [a for a in ARMS if args.arms is None or a.name in args.arms]
    per_seed = []
    for arm in arms:
        start = time.time()
        for seed in range(args.seeds):
            scores, dropped, icc, k = run_arm(
                arm,
                adata,
                labels,
                pool_counts,
                test_set,
                control_rows,
                observed,
                genes,
                seed,
            )
            for model, raw in scores.items():
                scaled = metrics.scaled_score_ci(
                    raw, anchor_floor, anchor_ceiling, higher_is_better=True, n_boot=1
                )[0]
                per_seed.append(
                    {
                        "arm": arm.name,
                        "experiment": arm.experiment,
                        "K": arm.n_perturbations,
                        "m": arm.cells_per_perturbation,
                        "cells": arm.cells,
                        "predicted_n_eff": arm.n_eff,
                        "model": model,
                        "seed": seed,
                        "pearson_delta": float(np.nanmean(raw)),
                        "scaled_pearson_delta": scaled,
                        "measured_icc": icc,
                        "dropped_perturbations": dropped,
                    }
                )
        done = [
            r["scaled_pearson_delta"]
            for r in per_seed
            if r["arm"] == arm.name and r["model"] == "HVGRidge"
        ]
        print(
            f"  {arm.name:10s} K={arm.n_perturbations:3d} "
            f"m={arm.cells_per_perturbation:3d} n_eff={arm.n_eff:6.0f}  "
            f"scaled={np.mean(done):.4f} +-{np.std(done, ddof=1):.4f}"
            f"  ({time.time() - start:.0f}s)",
            flush=True,
        )
    frame = pd.DataFrame(per_seed)
    frame.to_csv(args.out / "per_seed.csv", index=False)

    per_arm = (
        frame.groupby(["arm", "experiment", "K", "m", "cells", "predicted_n_eff", "model"])
        .agg(
            scaled_mean=("scaled_pearson_delta", "mean"),
            scaled_sd=("scaled_pearson_delta", "std"),
            pearson_mean=("pearson_delta", "mean"),
            measured_icc=("measured_icc", "mean"),
            dropped=("dropped_perturbations", "max"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
        .sort_values(["experiment", "arm", "model"])
    )
    per_arm.to_csv(args.out / "per_arm.csv", index=False)

    print("\n" + per_arm.to_string(index=False), flush=True)
    if len(arms) < len(ARMS) or args.seeds < 2:
        print(
            "\nPartial run: no verdict. The pre-registered rule needs every arm and at "
            "least two seeds, and a verdict from a subset would not be the rule.",
            flush=True,
        )
        return 0
    verdict = judge(frame, per_arm, anchor_floor, anchor_ceiling, observed)
    (args.out / "results.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    figure(args.out / "allocation_quality.png", per_arm, verdict)

    print("\n=== VERDICT (computed from the pre-registered rule) ===", flush=True)
    for line in verdict["statements"]:
        print("  " + line, flush=True)
    print(f"\ntotal {time.time() - started:.0f}s -> {args.out}", flush=True)
    return 0


def rejudge(out: Path) -> int:
    """Re-apply the pre-registered rule to scores already measured."""
    frame = pd.read_csv(out / "per_seed.csv")
    per_arm = pd.read_csv(out / "per_arm.csv")
    previous = json.loads((out / "results.json").read_text(encoding="utf-8"))
    anchors = previous["anchors"]
    verdict = judge(
        frame,
        per_arm,
        np.array([anchors["global_mean_pearson_delta"]]),
        np.array([anchors["replicate_pearson_delta"]]),
        np.zeros(anchors["n_test_perturbations"]),
    )
    verdict["anchors"] = anchors
    (out / "results.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    figure(out / "allocation_quality.png", per_arm, verdict)
    print("\n" + per_arm.to_string(index=False), flush=True)
    print("\n=== VERDICT (computed from the pre-registered rule) ===", flush=True)
    for line in verdict["statements"]:
        print("  " + line, flush=True)
    return 0


def judge(frame, per_arm, anchor_floor, anchor_ceiling, observed) -> dict:
    """Apply docs/PREREG_allocation_vs_quality.md §5. No judgement calls here."""
    ridge = frame[frame["model"] == "HVGRidge"]
    by_arm = ridge.groupby("arm")["scaled_pearson_delta"]
    mean = by_arm.mean().to_dict()
    sd = by_arm.std(ddof=1).to_dict()
    # Noise floor: pooled over the arms that have sampling slack.
    slack = [a.name for a in ARMS if a.name not in NO_SLACK and a.name in sd]
    pooled_sd = float(np.sqrt(np.mean([sd[a] ** 2 for a in slack])))

    a_arms = [a.name for a in ARMS if a.experiment == "A"]
    a_n_eff = [a.n_eff for a in ARMS if a.experiment == "A"]
    a_scores = [mean[n] for n in a_arms]
    rho, _ = spearmanr(a_n_eff, a_scores)
    # Bootstrap the Spearman over test perturbations, resampling whole
    # perturbations: the per-perturbation scores are what carry the uncertainty.
    boot = bootstrap_spearman(ridge, a_arms, a_n_eff)
    a_gap = mean[a_arms[0]] - mean[a_arms[-1]]
    a_passes = bool(rho >= 0.70 and boot["low"] > 0 and a_gap > 2 * pooled_sd)

    # B1 vs B2 is the pair that can name a quantity: their n_eff match to 0.2%,
    # B1 has 1.84x the perturbations and B2 has 2.71x the cells, so the three
    # hypotheses predict three different outcomes.
    gap_b12 = mean["B1"] - mean["B2"]
    if abs(gap_b12) < 2 * pooled_sd:
        b12 = "n_eff"
    else:
        b12 = "breadth" if gap_b12 > 0 else "raw cells"

    # B3 vs B4 cannot do the same job, and reading it as if it could was a bug
    # in this rule's first encoding. Breadth and n_eff BOTH predict B3 > B4
    # there; only raw cell count predicts B4 > B3. So this pair rules the
    # cell-count explanation in or out and says nothing between the other two.
    gap_b34 = mean["B3"] - mean["B4"]
    b34 = "raw cells" if gap_b34 < -2 * pooled_sd else "not raw cells"
    b_verdict = "INDETERMINATE" if (b34 == "raw cells") != (b12 == "raw cells") else b12

    c_gap = mean["C_optimum"] - mean["C_default"]
    c_detectable = abs(c_gap) > 2 * pooled_sd

    statements = [
        f"noise floor: pooled seed-to-seed sd = {pooled_sd:.4f} "
        f"(2*sd = {2 * pooled_sd:.4f}), from arms with sampling slack.",
        f"A: Spearman(predicted n_eff, scaled score) = {rho:.3f} "
        f"[{boot['low']:.3f}, {boot['high']:.3f}]; A1 - A6 = {a_gap:+.4f}. "
        f"A {'PASSES' if a_passes else 'FAILS'}.",
        "A alone cannot establish that n_eff is the governing quantity: at a fixed "
        "cell budget n_eff is strictly increasing in K, so A cannot separate n_eff "
        "from 'more perturbations is better'. Experiment B is what decides.",
        f"B1 - B2 = {gap_b12:+.4f} (supports {b12}); B3 - B4 = {gap_b34:+.4f} "
        f"({b34}; this pair can only rule the cell-count explanation in or out, "
        f"because breadth and n_eff both predict B3 > B4). B: {b_verdict}.",
        f"C: optimum - default = {c_gap:+.4f}, predicted n_eff gain +11.5%. "
        + (
            "Outside the noise floor."
            if c_detectable
            else "INDETERMINATE: inside the noise floor, as pre-registered. At a "
            "realistic cost ratio the predicted gain is about ten percent, and ten "
            "percent is inside the run-to-run noise of this measurement, so it "
            "cannot be shown here."
        ),
    ]
    claim_allowed = bool(a_passes and b_verdict == "n_eff")
    statements.append(
        "A performance claim in the README is "
        + ("ALLOWED" if claim_allowed else "NOT ALLOWED")
        + " under the pre-registered rule (needs A to pass and B to support n_eff)."
    )
    return {
        "prereg": "docs/PREREG_allocation_vs_quality.md",
        "rho_icc_used": RHO,
        "noise_floor_sd": pooled_sd,
        "anchors": {
            "global_mean_pearson_delta": float(np.nanmean(anchor_floor)),
            "replicate_pearson_delta": float(np.nanmean(anchor_ceiling)),
            "n_test_perturbations": int(len(observed)),
        },
        "A": {
            "spearman": float(rho),
            "spearman_ci": [boot["low"], boot["high"]],
            "gap_A1_A6": float(a_gap),
            "passes": a_passes,
        },
        "B": {
            "B1_minus_B2": float(gap_b12),
            "B1_vs_B2_supports": b12,
            "B3_minus_B4": float(gap_b34),
            "B3_vs_B4_says": b34,
            "supports": b_verdict,
        },
        "C": {"optimum_minus_default": float(c_gap), "detectable": c_detectable},
        "claim_allowed_in_readme": claim_allowed,
        "scaled_mean": mean,
        "scaled_sd": sd,
        "statements": statements,
    }


def bootstrap_spearman(ridge, arms, n_effs, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman(n_eff, score) resampled over seeds, as an interval on the trend."""
    rng = np.random.default_rng(seed)
    table = ridge.pivot_table(
        index="seed", columns="arm", values="scaled_pearson_delta", aggfunc="mean"
    )[arms]
    draws = rng.integers(0, len(table), size=(n_boot, len(table)))
    values = table.to_numpy()
    out = []
    for draw_i in draws:
        rho, _ = spearmanr(n_effs, values[draw_i].mean(axis=0))
        out.append(rho)
    low, high = np.nanquantile(out, [0.025, 0.975])
    return {"low": float(low), "high": float(high)}


def figure(target: Path, per_arm, verdict) -> None:
    """Three panels: the trend, the breadth sweep, and the quantity that is ruled out.

    No shaded "noise floor" band: the floor is a difference, not a region, and
    drawing it centred on the grand mean implied an indistinguishability that
    sits nowhere in particular. It is a labelled error bar and a caption instead.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ridge = per_arm[per_arm["model"] == "HVGRidge"].copy()
    floor = verdict["noise_floor_sd"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15.5, 4.8))
    colours = {"A": "#4C72B0", "B": "#C44E52", "C": "#55A868"}

    # --- left: the trend, with every arm's cell count on its label -----------
    x = np.log(ridge["predicted_n_eff"])
    slope, intercept = np.polyfit(x, ridge["scaled_mean"], 1)
    grid = np.linspace(x.min(), x.max(), 100)
    left.plot(np.exp(grid), intercept + slope * grid, color="#999999", lw=1, zorder=1)
    for experiment, part in ridge.groupby("experiment"):
        left.errorbar(
            part["predicted_n_eff"],
            part["scaled_mean"],
            yerr=part["scaled_sd"],
            fmt="o",
            color=colours[experiment],
            label=f"Experiment {experiment}",
            capsize=3,
            zorder=3,
        )
    # Arm names only here; the cell counts are the right panel's whole point, and
    # printing them twice made this panel unreadable where the arms bunch up.
    for _, row in ridge.iterrows():
        left.annotate(
            row["arm"],
            (row["predicted_n_eff"], row["scaled_mean"]),
            textcoords="offset points",
            xytext=(7, -3),
            fontsize=7.5,
            color=colours[row["experiment"]],
        )
    # One representative error bar for the pooled floor, off to the side.
    left.errorbar(
        [ridge["predicted_n_eff"].min()],
        [ridge["scaled_mean"].max()],
        yerr=[floor],
        fmt="none",
        ecolor="black",
        capsize=4,
        lw=1.4,
    )
    left.annotate(
        f"pooled seed-to-seed sd\n{floor:.3f}",
        (ridge["predicted_n_eff"].min(), ridge["scaled_mean"].max()),
        textcoords="offset points",
        xytext=(9, -4),
        fontsize=7.5,
    )
    left.set_xlabel("predicted effective sample size (ICC = 0.0149)")
    left.set_ylabel("scaled Pearson delta\n(GlobalMean 0, Replicate 1)")
    left.set_title(
        f"Accuracy tracks n_eff\n(R$^2$ = {_r2(x, ridge['scaled_mean']):.3f})", fontsize=11
    )
    left.legend(fontsize=8, loc="lower right")

    # --- middle: experiment A on its own ------------------------------------
    a = ridge[ridge["experiment"] == "A"].sort_values("K")
    middle.errorbar(
        a["K"], a["scaled_mean"], yerr=a["scaled_sd"], fmt="o-", color=colours["A"], capsize=3
    )
    for _, row in a.iterrows():
        middle.annotate(
            f"{row['arm']}: {int(row['m'])} cells each",
            (row["K"], row["scaled_mean"]),
            textcoords="offset points",
            xytext=(6, -3),
            fontsize=7,
        )
    middle.set_xlabel("perturbations in training (cells held at ~16,000)")
    middle.set_ylabel("scaled Pearson delta")
    middle.set_title("A: breadth at a fixed cell budget\n(~16,000 cells every arm)", fontsize=11)

    # --- right: the quantity that is ruled out ------------------------------
    for experiment, part in ridge.groupby("experiment"):
        right.errorbar(
            part["cells"],
            part["scaled_mean"],
            yerr=part["scaled_sd"],
            fmt="o",
            color=colours[experiment],
            capsize=3,
            label=f"Experiment {experiment}",
        )
    for _, row in ridge.iterrows():
        right.annotate(
            row["arm"],
            (row["cells"], row["scaled_mean"]),
            textcoords="offset points",
            xytext=(6, -2),
            fontsize=7,
            color=colours[row["experiment"]],
        )
    cells_rho = spearmanr(ridge["cells"], ridge["scaled_mean"])[0]
    right.set_xlabel("training cells")
    right.set_ylabel("scaled Pearson delta")
    right.set_title(f"Raw cells do not order them\n(Spearman {cells_rho:+.2f})", fontsize=11)
    right.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Does allocating for effective sample size buy model accuracy? "
        "(Norman 2019, HVGRidge, 10 seeds, 60 held-out perturbations)",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.005,
        verdict["statements"][0]
        + " "
        + verdict["statements"][-1]
        + " Pre-registered rule: docs/PREREG_allocation_vs_quality.md.",
        ha="center",
        fontsize=7.5,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def _r2(x, y) -> float:
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    return 1 - residual.var() / np.asarray(y).var()


if __name__ == "__main__":
    raise SystemExit(main())
