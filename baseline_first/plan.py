"""Planning the next screen: how to spend a cell budget, and what depth cannot buy.

From the Kish design effect already in `effective_n`, with `K` perturbations at
`m` cells each (so `n = K * m` cells in total):

    n_eff(K, m) = K * m / (1 + (m - 1) * ICC)

Two consequences follow, both exact under that model:

1. **Depth saturates.** As `m` grows, `n_eff -> K / ICC`. No amount of
   sequencing depth buys more effective sample size than that, and the bound
   depends only on how many perturbations are in the library.
2. **At a fixed cell budget, depth never beats breadth.** Holding `n = K * m`
   fixed, `n_eff = n / (1 + (m - 1) * ICC)` falls monotonically in `m`, so the
   allocation maximising n_eff always sits at the smallest depth the experiment
   allows. That floor is *not* set by this model: how many cells a single
   perturbation's mean needs is a measurement question. This module takes the
   floor as a required input and names it in every output.

Because of (2) the optimal allocation barely depends on ICC: the ICC changes
the n_eff achieved, the ceiling and the exchange rate between breadth and
depth, but not where the optimum sits. The three ICC percentiles are reported
anyway, because on real data they differ by a factor of several, and because an
allocation quoted from a single median ICC claims a precision this estimator
does not have (see `docs/effective-n-method.md`).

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
    "perturbations at m cells each. It assumes roughly balanced groups and "
    "approximately normal, homoscedastic condition effects."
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
    """One allocation of a cell budget, at one value of ICC."""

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

    def as_dict(self) -> dict:
        return asdict(self)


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
    budget: int, m: int, m_min: int, k: int, k_max: int | None, m_max: int | None
) -> str:
    if m_max is not None and m == m_max:
        return f"the depth cap you supplied ({m_max:,} cells per perturbation)"
    if k_max is not None and k == k_max:
        return f"the library size you supplied ({k_max:,} perturbations)"
    if m == m_min:
        return f"the depth floor you supplied ({m_min:,} cells per perturbation)"
    return f"the budget ({budget:,} cells)"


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
) -> Allocation:
    value = n_eff(k, m, icc)
    limit = ceiling(k, icc)
    depth = extra_depth_matching_one_perturbation(k, m, icc)
    return Allocation(
        label=label,
        icc=icc,
        n_perturbations=k,
        cells_per_perturbation=m,
        cells_used=k * m,
        cells_unspent=budget - k * m,
        n_eff=value,
        ceiling=limit,
        fraction_of_ceiling=0.0 if limit == float("inf") else value / limit,
        design_effect=k * m / value,
        binding_constraint=_constraint(budget, m, m_min, k, k_max, m_max),
        extra_depth_matching_one_perturbation=depth,
        depth_cells_per_breadth_cell=None if depth is None else k * depth / m,
        degenerate=degenerate,
    )


def optimal_allocation(
    budget_cells: int,
    icc: float,
    min_cells_per_perturbation: int,
    max_perturbations: int | None = None,
    max_cells_per_perturbation: int | None = None,
    label: str = "",
) -> Allocation:
    """The whole-perturbation, whole-cell allocation of `budget_cells` maximising n_eff.

    `min_cells_per_perturbation` is required, and is not derived from this
    model: see the module docstring. Raises `BudgetTooSmall` if the budget
    cannot buy two perturbations at that depth.
    """
    budget = int(budget_cells)
    m_min = int(min_cells_per_perturbation)
    if m_min < 1:
        raise ValueError("min_cells_per_perturbation must be at least 1")
    if max_perturbations is not None and max_perturbations < 2:
        raise ValueError("a plan needs at least two perturbations")
    if max_cells_per_perturbation is not None and max_cells_per_perturbation < m_min:
        raise ValueError("max_cells_per_perturbation is below min_cells_per_perturbation")
    if not 0 <= icc <= 1:
        raise ValueError(f"ICC must be in [0, 1], got {icc}")
    if budget < 2 * m_min:
        raise BudgetTooSmall(
            f"a budget of {budget:,} cells buys fewer than two perturbations at "
            f"{m_min:,} cells each, so there is no allocation to choose. Either raise the "
            "budget, or justify a lower floor on cells per perturbation."
        )

    def feasible(depth: int) -> tuple[int, int] | None:
        m = depth if max_cells_per_perturbation is None else min(depth, max_cells_per_perturbation)
        if m < m_min:
            return None
        k = budget // m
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
        )

    if icc == 0:
        # Every cell counts: the design effect is 1, n_eff is just the cells
        # spent, and every allocation that spends the budget is equally good.
        candidate = feasible(m_min)
        if candidate is None:
            raise BudgetTooSmall(f"no allocation of {budget:,} cells reaches two perturbations")
        return build(candidate, degenerate=True)

    best: Allocation | None = None
    # A library-size cap makes depth the only outlet for the rest of the budget,
    # and n_eff rises with depth at fixed K, so that whole region has one
    # candidate: the deepest design that still uses every perturbation.
    if max_perturbations is not None:
        capped = feasible(budget // max_perturbations)
        if capped is not None and capped[0] == max_perturbations:
            best = build(capped)
    # Everywhere else the budget binds, so n_eff <= budget / (1 + (m-1)*ICC).
    # That bound falls with m: scan up from the floor, stop once it cannot win.
    start = m_min if max_perturbations is None else max(m_min, budget // max_perturbations)
    for step in range(_SCAN_CAP):
        m = start + step
        if m > budget // 2:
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
        raise BudgetTooSmall(f"no allocation of {budget:,} cells reaches two perturbations")
    return best


def saturation_figure(
    plans: list[Allocation],
    budget_cells: int,
    min_cells_per_perturbation: int,
    target,
    icc_source: str,
    proposal: Allocation | None = None,
) -> None:
    """Write the hero figure to `target` (a path or a file object).

    Left: n_eff against cells per perturbation at a fixed library size, each
    curve flattening into its `K / ICC` ceiling. Right: the same budget spent
    broadly or deeply, at all three ICC percentiles. The caption carries the
    numbers, so the figure can be read on its own.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    middle = plans[len(plans) // 2]
    icc = middle.icc
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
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
            (proposal.cells_per_perturbation, 0),
            textcoords="offset points",
            xytext=(6, 12),
            fontsize=8,
        )
    right.axvline(min_cells_per_perturbation, color="#4C72B0", lw=1, alpha=0.4)
    right.annotate(
        f"your floor\n{min_cells_per_perturbation:,} cells/pert",
        (min_cells_per_perturbation, 0),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=7.5,
        color="#4C72B0",
    )
    right.set_xscale("log")
    right.set_xlabel(f"cells per perturbation (budget fixed at {budget_cells:,} cells)")
    right.set_ylabel("effective sample size")
    right.set_title("The same budget, spent broadly or deeply")
    right.legend(fontsize=8, loc="upper right")
    for axis in (left, right):
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    exchange = middle.depth_cells_per_breadth_cell
    trade = (
        "no amount of depth matches one more perturbation"
        if exchange is None
        else f"one more perturbation is worth {exchange:,.1f}x its cells spent on depth"
    )
    fig.suptitle(
        f"Effective sample size is linear in perturbations and saturating in depth "
        f"({budget_cells:,}-cell budget)",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.005,
        f"Optimum at this budget: {middle.n_perturbations:,} perturbations x "
        f"{middle.cells_per_perturbation:,} cells = n_eff {middle.n_eff:,.0f} "
        f"({middle.fraction_of_ceiling:.0%} of the K/ICC ceiling); {trade}. "
        f"ICC from {icc_source}. Model: {MODEL.split('.')[0]}. "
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
) -> list[Allocation]:
    """One `Allocation` per ICC percentile. Never a single allocation."""
    return [
        optimal_allocation(
            budget_cells,
            icc,
            min_cells_per_perturbation,
            max_perturbations,
            max_cells_per_perturbation,
            label=label,
        )
        for label, icc in icc_by_label.items()
    ]


def proposed(
    n_perturbations: int, cells_per_perturbation: int, icc_by_label: Mapping[str, float]
) -> list[Allocation]:
    """Score a design the user already has in mind, at each ICC percentile."""
    budget = n_perturbations * cells_per_perturbation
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
        )
        for label, icc in icc_by_label.items()
    ]
