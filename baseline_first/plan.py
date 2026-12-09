"""Planning the next screen: how to spend a budget, and what depth cannot buy.

From the Kish design effect already in `effective_n`, with `K` perturbations at
`m` cells each (so `n = K * m` cells in total):

    n_eff(K, m) = K * m / (1 + (m - 1) * ICC)

**The budget is a cost, not a cell count.** A screen pays for each perturbation
it brings in — guide synthesis, cloning, library QC, a well — and then for each
cell it sequences:

    C = K * (c_pert + m * c_cell)

Everything here works in *cell-equivalents*: divide that through by `c_cell` and
the budget is `C / c_cell` with one free parameter, the **cost ratio**
`r = c_pert / c_cell`, read as "a perturbation costs as much as r cells".
`r = 0` prices a perturbation at zero and recovers the cells-only model
`C = K * m` exactly.

Two consequences follow, both exact under that model:

1. **Depth saturates.** As `m` grows, `n_eff -> K / ICC`. No amount of
   sequencing depth buys more effective sample size than that, and the bound
   depends only on how many perturbations are in the library.
2. **There is an interior optimum in depth, and it is a known result.**
   Minimising the variance of a mean under a cost constraint is exactly
   maximising Kish n_eff, because `Var = sigma_total^2 / n_eff`. The optimum is

       m* = sqrt( (c_pert / c_cell) * (1 - ICC) / ICC )

   Moerbeek, M., Van Breukelen, G. J. P., Berger, M. P. F., & Ausems, M. (2003).
   *Optimal Sample Sizes in Experimental Designs With Individuals Nested Within
   Clusters.* Understanding Statistics, 2(3), 151-175, Equation 9. The line goes
   back to Raudenbush (1997), and to Cochran and Kish before that. Note what the
   formula does not contain: **the budget does not affect m*.** It only sets how
   many perturbations you can afford at that depth.

   At `r = 0` the optimum collapses onto the depth floor, because a perturbation
   priced at zero is always worth adding. That is an artefact of the cost model,
   not a finding, which is why a cost ratio is required rather than defaulted.

This repo does not claim the optimal-allocation result, and budget-constrained
design for single-cell data is itself already done:

- **scPower** (Schmid, K. T., Hollbacher, B., Cruceanu, C., et al., Nature
  Communications 12, 6625, 2021) optimises samples, cells per sample and reads
  per cell under a budget for single-cell differential expression and eQTL, and
  reports that shallow sequencing of many cells beats deep sequencing of few.
  Its recommendations are, in its own words, "optimized for differential
  expression between individuals", and it warns that "other applications might
  result in very different optimal experimental designs." It does not mention
  CRISPR perturbation screens.
- **Mandric et al.** (Nature Communications 11, 5504, 2020) optimise
  cell-type-specific eQTL designs under a budget **using effective sample size
  as the objective** -- the same criterion as this module. scPower's own
  discussion marks that as a limitation of theirs: it was "based solely on the
  effective sample size, ignoring actual effect sizes and expression strength".
  The same limitation applies here, and §2 of `docs/findings.md` says so.

What is this module's own is the **setting** (CRISPR perturbation screens), the
**ICC measured from the user's own pilot** rather than taken from a literature
prior, and the **tooling**. That is the whole of the claim.

Because the ICC enters `m*` directly, the recommendation itself moves with ICC,
and ICC is a per-gene quantity with a wide interquartile range. So every
allocation is reported at three ICC percentiles, never one, and `regret_table`
says what following the wrong one costs (see `docs/findings.md`).

Nothing here is optimal for model performance. It is optimal for effective
sample size under the stated model, which is a different claim.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

from baseline_first.effective_n import EffectiveN

MODEL = (
    "n_eff = K*m / (1 + (m-1)*ICC), the Kish (1965) design effect, with K "
    "perturbations at m cells each, maximised under the cost constraint "
    "C = K*(c_pert + m*c_cell). It assumes roughly balanced groups and "
    "approximately normal, homoscedastic condition effects."
)
OPTIMUM = (
    "The interior optimum is m* = sqrt((c_pert/c_cell) * (1-ICC)/ICC), which is "
    "Moerbeek, Van Breukelen, Berger & Ausems (2003), Understanding Statistics "
    "2(3) 151-175, Equation 9; the line goes back to Raudenbush (1997). The "
    "budget does not enter m*: it only sets how many perturbations you can "
    "afford at that depth. Prior art in single-cell design: scPower (Schmid et "
    "al., Nat. Commun. 12, 6625, 2021), optimised for differential expression "
    "between individuals and not covering CRISPR screens, and Mandric et al. "
    "(Nat. Commun. 11, 5504, 2020), which optimises eQTL designs under a budget "
    "using effective sample size, the same objective used here. What is new "
    "here is the setting, the ICC measured from your own pilot rather than a "
    "literature prior, and the tooling."
)
CELLS_ONLY_WARNING = (
    "cells-only budget: a perturbation is priced at zero, so the optimum is "
    "your depth floor by construction. Give --cost-ratio for a real optimum."
)
NO_COST_MODEL = (
    "the optimal cells per perturbation depends on what a perturbation costs "
    "relative to a cell. There is no universal value, so give --cost-ratio, or "
    "--cost-per-perturbation with --cost-per-cell, or --cells-only to reproduce "
    "the old cells-only model."
)
LIMITS = (
    "ICC is a per-gene quantity summarised by a median with a wide "
    "interquartile range, and single-cell noise pushes it down. Batch, guide "
    "efficiency and cell cycle lie outside the model, so realised n_eff will "
    "be lower than planned. Reaching the K/ICC ceiling does not make a "
    "dataset sufficient for any particular model; it only bounds what depth "
    "can buy."
)
_SCAN_CAP = 2_000_000


class BudgetTooSmall(ValueError):
    """The budget cannot buy a design worth planning."""


@dataclass(frozen=True)
class Allocation:
    """One allocation of a budget, at one value of ICC.

    The budget is in **cell-equivalents**: `cost_ratio` cell-equivalents per
    perturbation plus one per cell, so a design costs
    `n_perturbations * (cost_ratio + cells_per_perturbation)`. At
    `cost_ratio = 0` that is just the cell count and `cells_unspent` is cells.
    """

    label: str
    icc: float
    n_perturbations: int
    cells_per_perturbation: int
    cells_used: int
    cells_unspent: int
    n_eff: float
    ceiling: float
    fraction_of_ceiling: float
    design_effect: float
    binding_constraint: str
    extra_depth_matching_one_perturbation: float | None
    depth_cells_per_breadth_cell: float | None
    degenerate: bool = False
    cost_ratio: float = 0.0
    cost_used: float = 0.0
    unconstrained_optimal_depth: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def optimal_depth(cost_ratio: float, icc: float) -> float:
    """`m* = sqrt(r * (1 - ICC) / ICC)`, the cost-optimal cells per perturbation.

    `cost_ratio` is `c_pert / c_cell`: what one perturbation costs in cells.
    Moerbeek et al. (2003), Equation 9; see the module docstring. Returns 0.0
    at `cost_ratio = 0` (a free perturbation is always worth adding, so the
    optimum is the depth floor) and `inf` at `ICC = 0` (with no clustering,
    depth is free information, so the optimum is the deepest design affordable).
    """
    if cost_ratio < 0:
        raise ValueError(f"cost_ratio must be non-negative, got {cost_ratio}")
    if not 0 <= icc <= 1:
        raise ValueError(f"ICC must be in [0, 1], got {icc}")
    if cost_ratio == 0:
        return 0.0
    if icc == 0:
        return float("inf")
    return float(np.sqrt(cost_ratio * (1 - icc) / icc))


def closed_form_allocation(
    budget_cells: float, icc: float, cost_ratio: float
) -> tuple[float, float, float]:
    """The *continuous* cost-optimal `(m*, K*, n_eff*)`, ignoring every constraint.

    This is the test oracle, not the implementation: `optimal_allocation` runs a
    grid search, because the closed form stops applying the moment a floor or a
    cap binds, and because `K` and `m` are whole numbers in a real screen. The
    two agree to the rounding whenever nothing binds.
    """
    m = optimal_depth(cost_ratio, icc)
    if not np.isfinite(m) or m <= 0:
        raise ValueError(
            "the continuous optimum is not interior at this cost ratio and ICC "
            f"(m* = {m}); it sits on a constraint, so use optimal_allocation"
        )
    k = budget_cells / (cost_ratio + m)
    return m, k, k * m / (1 + (m - 1) * icc)


def n_eff(n_perturbations: int, cells_per_perturbation: float, icc: float) -> float:
    """Effective sample size of `n_perturbations` groups of `cells_per_perturbation` cells."""
    if n_perturbations < 1 or cells_per_perturbation < 1:
        raise ValueError("need at least one perturbation and one cell per perturbation")
    if not 0 <= icc <= 1:
        raise ValueError(f"ICC must be in [0, 1], got {icc}")
    return n_perturbations * cells_per_perturbation / (1 + (cells_per_perturbation - 1) * icc)


def ceiling(n_perturbations: int, icc: float) -> float:
    """The limit of n_eff as cells per perturbation grow: `K / ICC` (inf when ICC is 0)."""
    return float("inf") if icc == 0 else n_perturbations / icc


def extra_depth_matching_one_perturbation(
    n_perturbations: int, cells_per_perturbation: float, icc: float
) -> float | None:
    """Extra cells per perturbation that buy as much n_eff as one more perturbation.

    Returns None when no depth can match it, which happens whenever the gain
    from one more perturbation exceeds the room left under the `K / ICC`
    ceiling. This is exact, not a derivative: it solves
    ``n_eff(K, m + d) = n_eff(K + 1, m)`` for ``d``.
    """
    m = float(cells_per_perturbation)
    per_perturbation = m / (1 + (m - 1) * icc)
    target = per_perturbation * (1 + 1 / n_perturbations)
    if target * icc >= 1:
        return None
    return target * (1 - icc) / (1 - target * icc) - m


def _constraint(
    budget: int,
    m: int,
    m_min: int,
    k: int,
    k_max: int | None,
    m_max: int | None,
    cost_ratio: float,
    target: float | None,
) -> str:
    """What chose this answer: a constraint you supplied, or the cost optimum itself."""
    if m_max is not None and m == m_max:
        return f"the depth cap you supplied ({m_max:,} cells per perturbation)"
    if k_max is not None and k == k_max:
        return f"the library size you supplied ({k_max:,} perturbations)"
    if m == m_min:
        if cost_ratio == 0:
            return (
                f"the depth floor you supplied ({m_min:,} cells per perturbation); with a "
                "perturbation priced at zero the floor is the optimum by construction"
            )
        return f"the depth floor you supplied ({m_min:,} cells per perturbation)"
    if cost_ratio == 0:
        return f"the budget ({budget:,} cells)"
    return (
        f"the cost optimum m* = {target:,.0f} cells per perturbation at a cost ratio of "
        f"{cost_ratio:,.4g} (Moerbeek et al. 2003, Eq. 9), with the budget setting K"
    )


def _allocation(
    budget: int,
    icc: float,
    k: int,
    m: int,
    m_min: int,
    k_max: int | None,
    m_max: int | None,
    label: str,
    degenerate: bool = False,
    cost_ratio: float = 0.0,
) -> Allocation:
    value = n_eff(k, m, icc)
    limit = ceiling(k, icc)
    depth = extra_depth_matching_one_perturbation(k, m, icc)
    target = optimal_depth(cost_ratio, icc)
    cost = k * (cost_ratio + m)
    return Allocation(
        label=label,
        icc=icc,
        n_perturbations=k,
        cells_per_perturbation=m,
        cells_used=k * m,
        cells_unspent=budget - cost,
        n_eff=value,
        ceiling=limit,
        fraction_of_ceiling=0.0 if limit == float("inf") else value / limit,
        design_effect=k * m / value,
        binding_constraint=_constraint(budget, m, m_min, k, k_max, m_max, cost_ratio, target),
        extra_depth_matching_one_perturbation=depth,
        depth_cells_per_breadth_cell=None if depth is None else k * depth / m,
        degenerate=degenerate,
        cost_ratio=float(cost_ratio),
        cost_used=float(cost),
        unconstrained_optimal_depth=None if not np.isfinite(target) else float(target),
    )


def optimal_allocation(
    budget_cells: int,
    icc: float,
    min_cells_per_perturbation: int,
    max_perturbations: int | None = None,
    max_cells_per_perturbation: int | None = None,
    label: str = "",
    cost_ratio: float = 0.0,
) -> Allocation:
    """The whole-perturbation, whole-cell allocation of `budget_cells` maximising n_eff.

    The budget is in cell-equivalents and a design costs
    `K * (cost_ratio + m)`, so `cost_ratio` is what one perturbation costs in
    cells. `cost_ratio = 0` is the cells-only model, under which the optimum is
    always the depth floor.

    `min_cells_per_perturbation` is required, and is not derived from this
    model: see the module docstring. Raises `BudgetTooSmall` if the budget
    cannot buy two perturbations at that depth.

    This is a grid search, deliberately: `closed_form_allocation` gives the
    continuous optimum, but it stops applying as soon as a floor or a cap binds,
    and K and m are whole numbers. `binding_constraint` names what chose the
    answer.
    """
    budget = int(budget_cells)
    m_min = int(min_cells_per_perturbation)
    ratio = float(cost_ratio)
    if m_min < 1:
        raise ValueError("min_cells_per_perturbation must be at least 1")
    if ratio < 0:
        raise ValueError("cost_ratio must be non-negative")
    if max_perturbations is not None and max_perturbations < 2:
        raise ValueError("a plan needs at least two perturbations")
    if max_cells_per_perturbation is not None and max_cells_per_perturbation < m_min:
        raise ValueError("max_cells_per_perturbation is below min_cells_per_perturbation")
    if not 0 <= icc <= 1:
        raise ValueError(f"ICC must be in [0, 1], got {icc}")
    if budget < 2 * (ratio + m_min):
        raise BudgetTooSmall(
            f"a budget of {budget:,} cell-equivalents buys fewer than two perturbations at "
            f"{m_min:,} cells each"
            + (f" plus {ratio:,.4g} per perturbation" if ratio else "")
            + ", so there is no allocation to choose. Either raise the budget, or justify a "
            "lower floor on cells per perturbation."
        )

    def feasible(depth: int) -> tuple[int, int] | None:
        m = depth if max_cells_per_perturbation is None else min(depth, max_cells_per_perturbation)
        if m < m_min:
            return None
        k = int(budget // (ratio + m))
        k = k if max_perturbations is None else min(k, max_perturbations)
        return (k, m) if k >= 2 else None

    def build(candidate: tuple[int, int], degenerate: bool = False) -> Allocation:
        k, m = candidate
        return _allocation(
            budget,
            icc,
            k,
            m,
            m_min,
            max_perturbations,
            max_cells_per_perturbation,
            label,
            degenerate,
            ratio,
        )

    # The deepest design the budget allows while still buying two perturbations.
    deepest = int(budget / 2 - ratio)
    if icc == 0:
        # Every cell counts: the design effect is 1 and n_eff is just the cells
        # spent. At cost_ratio 0 every allocation that spends the budget is
        # equally good, so the floor is reported (as it always was). With a cost
        # ratio, each perturbation wastes `ratio` cell-equivalents of overhead,
        # so the deepest affordable design buys the most cells.
        candidate = feasible(m_min if ratio == 0 else max(m_min, deepest))
        if candidate is None:
            raise BudgetTooSmall(f"no allocation of {budget:,} cell-equivalents reaches two")
        return build(candidate, degenerate=True)

    best: Allocation | None = None
    # A library-size cap makes depth the only outlet for the rest of the budget,
    # and n_eff rises with depth at fixed K, so that whole region has one
    # candidate: the deepest design that still uses every perturbation.
    if max_perturbations is not None:
        capped = feasible(int(budget / max_perturbations - ratio))
        if capped is not None and capped[0] == max_perturbations:
            best = build(capped)
    # Everywhere else the budget binds. The cells bought cost at most the budget
    # (K*m <= K*(ratio+m) = C), so n_eff <= budget / (1 + (m-1)*ICC) whatever the
    # cost ratio. That bound falls strictly with m: scan up from the floor and
    # stop once it cannot win.
    start = m_min
    if max_perturbations is not None:
        start = max(m_min, int(budget / max_perturbations - ratio))
    for step in range(_SCAN_CAP):
        m = start + step
        if m > deepest:
            break
        if best is not None and budget / (1 + (m - 1) * icc) <= best.n_eff:
            break
        candidate = feasible(m)
        if candidate is not None:
            trial = build(candidate)
            if best is None or trial.n_eff > best.n_eff:
                best = trial
    else:  # pragma: no cover - the bound always prunes the scan long before this
        raise RuntimeError("the allocation scan did not converge")
    if best is None:
        raise BudgetTooSmall(
            f"no allocation of {budget:,} cell-equivalents reaches two perturbations"
        )
    return best


@dataclass(frozen=True)
class Regret:
    """What following one ICC percentile's advice costs if another ICC is the truth.

    `percent[chosen][true]` is the n_eff that `chosen`'s recommended depth
    realises when `true` is the real ICC, as a percentage of what the planner
    would have recommended had it known `true`. The diagonal is 100% by
    construction. `worst[chosen]` is that row's minimum, and `minimax` is the
    row whose worst case is least bad -- the choice to make when the ICC is
    uncertain, which it always is.
    """

    labels: list[str]
    depth: dict[str, int]
    percent: dict[str, dict[str, float]]
    worst: dict[str, float]
    minimax: str

    def as_dict(self) -> dict:
        return asdict(self)


def regret_table(
    budget_cells: int,
    icc_by_label: Mapping[str, float],
    min_cells_per_perturbation: int,
    max_perturbations: int | None = None,
    max_cells_per_perturbation: int | None = None,
    cost_ratio: float = 0.0,
) -> Regret:
    """The regret table: three recommendations, each scored under all three ICCs.

    Three different recommendations is not an answer, so this says what each one
    costs if it is the wrong one. Only meaningful when `cost_ratio > 0`: at
    cost_ratio 0 every percentile recommends the depth floor and the table is
    all 100s.
    """
    plans = {
        label: optimal_allocation(
            budget_cells,
            icc,
            min_cells_per_perturbation,
            max_perturbations,
            max_cells_per_perturbation,
            label=label,
            cost_ratio=cost_ratio,
        )
        for label, icc in icc_by_label.items()
    }
    labels = list(icc_by_label)
    percent: dict[str, dict[str, float]] = {}
    for chosen in labels:
        m = plans[chosen].cells_per_perturbation
        row = {}
        for true in labels:
            true_icc = icc_by_label[true]
            k = int(budget_cells // (cost_ratio + m))
            if max_perturbations is not None:
                k = min(k, max_perturbations)
            realised = n_eff(k, m, true_icc)
            row[true] = 100.0 * realised / plans[true].n_eff
        percent[chosen] = row
    worst = {chosen: min(percent[chosen].values()) for chosen in labels}
    return Regret(
        labels=labels,
        depth={label: plans[label].cells_per_perturbation for label in labels},
        percent=percent,
        worst=worst,
        minimax=max(worst, key=lambda label: worst[label]),
    )


def saturation_figure(
    plans: list[Allocation],
    budget_cells: int,
    min_cells_per_perturbation: int,
    target,
    icc_source: str,
    proposal: Allocation | None = None,
    cost_ratio: float = 0.0,
) -> None:
    """Write the hero figure to `target` (a path or a file object).

    Left: n_eff against cells per perturbation at a fixed library size, each
    curve flattening into its `K / ICC` ceiling. Middle: the same budget spent
    broadly or deeply, at all three ICC percentiles, with the cost-aware
    optimum marked. Right: `m*` against the cost ratio at all three ICCs, which
    is where the recommendation actually comes from. The caption carries the
    numbers, so the figure can be read on its own.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    middle = plans[len(plans) // 2]
    icc = middle.icc
    fig, (left, right, costs) = plt.subplots(1, 3, figsize=(15.5, 4.5))
    depth = np.unique(np.geomspace(1, max(20 * min_cells_per_perturbation, 4000), 400).astype(int))

    libraries = sorted(
        {max(2, middle.n_perturbations // 4), middle.n_perturbations, middle.n_perturbations * 4}
    )
    colours = ["#8C8C8C", "#4C72B0", "#55A868"]
    for k, colour in zip(libraries, colours, strict=False):
        curve = [n_eff(k, int(m), icc) for m in depth]
        left.plot(depth, curve, color=colour, label=f"{k:,} perturbations")
        if icc > 0:
            left.axhline(k / icc, color=colour, ls=":", lw=1)
            left.annotate(
                f"ceiling K/ICC = {k / icc:,.0f}",
                (depth[-1], k / icc),
                textcoords="offset points",
                xytext=(-4, 4),
                ha="right",
                fontsize=8,
                color=colour,
            )
    left.set_xscale("log")
    if icc > 0:
        left.set_ylim(0, max(libraries) / icc * 1.18)  # room for the ceiling labels
    left.set_xlabel("cells per perturbation")
    left.set_ylabel("effective sample size")
    left.set_title(f"Depth saturates (ICC = {icc:.4g})")
    left.legend(fontsize=8, loc="upper left")

    for plan, colour in zip(plans, ["#C44E52", "#4C72B0", "#937860"], strict=False):
        feasible = depth[(depth >= min_cells_per_perturbation) & (budget_cells // depth >= 2)]
        curve = [n_eff(budget_cells // int(m), int(m), plan.icc) for m in feasible]
        right.plot(feasible, curve, color=colour, label=f"{plan.label} = {plan.icc:.4g}")
        right.plot([plan.cells_per_perturbation], [plan.n_eff], "o", color=colour, ms=5)
    if proposal is not None:
        right.axvline(proposal.cells_per_perturbation, color="black", ls="--", lw=1)
        right.annotate(
            f"your design\n{proposal.cells_per_perturbation:,} cells/pert",
            xy=(proposal.cells_per_perturbation, 0.22),
            xycoords=right.get_xaxis_transform(),
            textcoords="offset points",
            xytext=(6, 0),
            va="bottom",
            fontsize=8,
        )
    # The three vertical markers can land close together, so each is pinned to a
    # different height in axes coordinates rather than to the curve, which is
    # what used to make them collide at the bottom of the panel.
    if cost_ratio > 0:
        right.axvline(middle.cells_per_perturbation, color="#4C72B0", ls="-.", lw=1.2)
        right.annotate(
            f"cost-aware optimum\nm* = {middle.cells_per_perturbation:,} cells/pert",
            xy=(middle.cells_per_perturbation, 0.97),
            xycoords=right.get_xaxis_transform(),
            textcoords="offset points",
            xytext=(-7, -2),
            ha="right",
            va="top",
            fontsize=8,
            color="#4C72B0",
        )
    right.axvline(min_cells_per_perturbation, color="#4C72B0", lw=1, alpha=0.4)
    right.annotate(
        f"your floor\n{min_cells_per_perturbation:,} cells/pert",
        xy=(min_cells_per_perturbation, 0.02),
        xycoords=right.get_xaxis_transform(),
        textcoords="offset points",
        xytext=(5, 0),
        va="bottom",
        fontsize=7.5,
        color="#4C72B0",
    )
    right.set_xscale("log")
    unit = "cells" if cost_ratio == 0 else "cell-equivalents"
    right.set_xlabel(f"cells per perturbation (budget fixed at {budget_cells:,} {unit})")
    right.set_ylabel("effective sample size")
    right.set_title(
        "The same budget, spent broadly or deeply"
        if cost_ratio == 0
        else f"The same budget (a perturbation costs {cost_ratio:,.4g} cells)"
    )
    right.legend(fontsize=8, loc="upper right")
    for axis in (left, right):
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # Third panel: where the recommendation comes from. m* depends on the cost
    # ratio and the ICC, and on nothing else -- not on the budget.
    ratios = np.geomspace(10, 10_000, 300)
    for plan, colour in zip(plans, ["#C44E52", "#4C72B0", "#937860"], strict=False):
        curve = [optimal_depth(float(r), plan.icc) for r in ratios]
        costs.plot(ratios, curve, color=colour, label=f"{plan.label} = {plan.icc:.4g}")
    if cost_ratio > 0:
        costs.axvline(cost_ratio, color="black", ls="--", lw=1)
        for plan, colour in zip(plans, ["#C44E52", "#4C72B0", "#937860"], strict=False):
            star = optimal_depth(cost_ratio, plan.icc)
            costs.plot([cost_ratio], [star], "o", color=colour, ms=5)
            costs.annotate(
                f"{star:,.0f}",
                (cost_ratio, star),
                textcoords="offset points",
                xytext=(7, -2),
                fontsize=8,
                color=colour,
            )
        costs.annotate(
            f"your cost ratio\n{cost_ratio:,.4g} cells per perturbation",
            (cost_ratio, costs.get_ylim()[0]),
            textcoords="offset points",
            xytext=(-6, 14),
            ha="right",
            fontsize=7.5,
        )
    costs.axhline(min_cells_per_perturbation, color="#4C72B0", lw=1, alpha=0.4, ls=":")
    costs.annotate(
        f"your floor, {min_cells_per_perturbation:,}",
        (ratios[0], min_cells_per_perturbation),
        textcoords="offset points",
        xytext=(4, 4),
        fontsize=7.5,
        color="#4C72B0",
    )
    costs.set_xscale("log")
    costs.set_yscale("log")
    costs.set_xlabel("cost of one perturbation, in cells (c_pert / c_cell)")
    costs.set_ylabel("optimal cells per perturbation, m*")
    costs.set_title("Where the recommendation comes from")
    costs.legend(fontsize=8, loc="upper left")
    costs.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    exchange = middle.depth_cells_per_breadth_cell
    trade = (
        "no amount of depth matches one more perturbation"
        if exchange is None
        else f"one more perturbation is worth {exchange:,.1f}x its cells spent on depth"
    )
    fig.suptitle(
        f"Effective sample size is linear in perturbations and saturating in depth "
        f"({budget_cells:,}-{unit[:-1] if unit.endswith('s') else unit} budget)",
        fontsize=11,
    )
    chose = (
        "A perturbation is priced at zero here, so the optimum is the depth floor by "
        "construction; give a cost ratio for a real optimum. "
        if cost_ratio == 0
        else f"m* = sqrt((c_pert/c_cell)*(1-ICC)/ICC) = "
        f"{middle.unconstrained_optimal_depth:,.1f} (Moerbeek et al. 2003, Eq. 9); the "
        f"budget does not enter m*, only K. "
    )
    fig.text(
        0.5,
        0.005,
        f"Optimum at this budget: {middle.n_perturbations:,} perturbations x "
        f"{middle.cells_per_perturbation:,} cells = n_eff {middle.n_eff:,.0f} "
        f"({middle.fraction_of_ceiling:.0%} of the K/ICC ceiling); {trade}. "
        f"{chose}ICC from {icc_source}. "
        "Optimal for effective sample size, not for model performance.",
        ha="center",
        fontsize=7.5,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(target, dpi=150, format="png")
    plt.close(fig)


def icc_percentiles(result: EffectiveN) -> dict[str, float]:
    """The three per-gene ICC percentiles an `EffectiveN` carries, lowest first."""
    low, high = result.icc_iqr
    return {"ICC 25th pct": low, "ICC median": result.icc_median, "ICC 75th pct": high}


def allocations(
    budget_cells: int,
    icc_by_label: Mapping[str, float],
    min_cells_per_perturbation: int,
    max_perturbations: int | None = None,
    max_cells_per_perturbation: int | None = None,
    cost_ratio: float = 0.0,
) -> list[Allocation]:
    """One `Allocation` per ICC percentile. Never a single allocation.

    With a cost ratio above zero the *allocation itself* moves with ICC, not
    only the n_eff it reaches, because ICC enters `m*` directly. See
    `regret_table` for which percentile to follow.
    """
    return [
        optimal_allocation(
            budget_cells,
            icc,
            min_cells_per_perturbation,
            max_perturbations,
            max_cells_per_perturbation,
            label=label,
            cost_ratio=cost_ratio,
        )
        for label, icc in icc_by_label.items()
    ]


def proposed(
    n_perturbations: int,
    cells_per_perturbation: int,
    icc_by_label: Mapping[str, float],
    cost_ratio: float = 0.0,
) -> list[Allocation]:
    """Score a design the user already has in mind, at each ICC percentile.

    Its budget is its own cost, `K * (cost_ratio + m)` cell-equivalents, which
    is what makes it comparable with an optimum at the same money.
    """
    budget = int(n_perturbations * (cost_ratio + cells_per_perturbation))
    return [
        _allocation(
            budget,
            icc,
            n_perturbations,
            cells_per_perturbation,
            cells_per_perturbation,
            n_perturbations,
            None,
            label=label,
            degenerate=icc == 0,
            cost_ratio=cost_ratio,
        )
        for label, icc in icc_by_label.items()
    ]
