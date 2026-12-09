import numpy as np
import pytest

from baseline_first.effective_n import EffectiveN
from baseline_first.plan import (
    BudgetTooSmall,
    allocations,
    ceiling,
    closed_form_allocation,
    extra_depth_matching_one_perturbation,
    icc_percentiles,
    n_eff,
    optimal_allocation,
    optimal_depth,
    proposed,
    regret_table,
)

# Norman 2019, as measured by scripts/02_effective_n_survey.py
NORMAN = {"cells": 91205, "conditions": 237, "icc": 0.0148764, "n_eff": 13677.6}
# The three per-gene ICC percentiles of Norman 2019, same source.
NORMAN_ICC = {"ICC 25th pct": 0.00431, "ICC median": 0.01488, "ICC 75th pct": 0.04463}


def brute_force(budget, icc, m_min, k_max=None, m_max=None, ratio=0.0):
    """The best (n_eff, K, m) over every feasible integer allocation.

    The cost model is `budget >= K * (ratio + m)`, so `ratio` is what one
    perturbation costs in cells. `ratio = 0` is the cells-only model.
    """
    best = (0.0, 0, 0)
    for m in range(m_min, (m_max or budget) + 1):
        k = int(budget // (ratio + m))
        if k_max is not None:
            k = min(k, k_max)
        if k < 2:
            continue
        value = n_eff(k, m, icc)
        if value > best[0]:
            best = (value, k, m)
    return best


def test_n_eff_approaches_the_ceiling_but_never_reaches_it():
    icc, k = 0.02, 300
    assert n_eff(k, 10**6, icc) < ceiling(k, icc)
    assert n_eff(k, 10**7, icc) == pytest.approx(ceiling(k, icc), rel=1e-3)
    assert n_eff(k, 1, icc) == k  # one cell each: no clustering to discount


def test_n_eff_at_icc_zero_is_the_cell_count():
    assert n_eff(100, 50, 0.0) == 5000
    assert ceiling(100, 0.0) == float("inf")


@pytest.mark.parametrize("icc", [0.001, 0.015, 0.1, 0.4])
@pytest.mark.parametrize(
    ("budget", "m_min", "k_max", "m_max"),
    [
        (1000, 30, None, None),
        (997, 7, None, None),
        (1000, 30, 10, None),
        (1000, 30, None, 60),
        (2048, 64, 12, 300),
        (500, 10, 40, None),
    ],
)
def test_matches_brute_force_grid_search(budget, icc, m_min, k_max, m_max):
    plan = optimal_allocation(budget, icc, m_min, k_max, m_max)
    best, _, _ = brute_force(budget, icc, m_min, k_max, m_max)
    assert plan.n_eff == pytest.approx(best)


def test_the_optimum_sits_at_the_depth_floor_you_supply():
    for m_min in (10, 50, 400):
        plan = optimal_allocation(100_000, 0.015, m_min)
        assert plan.cells_per_perturbation == m_min
        assert plan.n_perturbations == 100_000 // m_min
        assert "depth floor" in plan.binding_constraint


def test_without_a_cost_term_the_allocation_does_not_depend_on_icc_but_n_eff_does():
    """The cells-only model. Kept because `--cells-only` still reproduces it."""
    icc_by_label = {"ICC 25th pct": 0.004, "ICC median": 0.015, "ICC 75th pct": 0.045}
    plans = allocations(200_000, icc_by_label, 50, cost_ratio=0)
    designs = {(p.n_perturbations, p.cells_per_perturbation) for p in plans}
    assert len(designs) == 1
    assert plans[0].n_eff > plans[1].n_eff > plans[2].n_eff
    assert plans[0].n_eff / plans[2].n_eff > 2.5  # the same design, 2.7x apart in n_eff


def test_with_a_cost_term_the_recommendation_itself_moves_with_icc():
    """§1.4 of the cost-aware spec: this is what the cells-only model hid.

    Priced at zero, a perturbation is always worth adding, so every ICC gives
    the same answer and only the n_eff differs. Priced realistically, ICC
    enters m* directly and the *advice* moves by a factor of three.
    """
    plans = allocations(100_000, NORMAN_ICC, 1, cost_ratio=500)
    depths = [p.cells_per_perturbation for p in plans]
    assert depths == sorted(depths, reverse=True)  # higher ICC -> shallower
    assert depths[0] / depths[-1] > 3  # a 3.2x spread in the actual advice
    # Each sits at its own closed-form optimum, not at a shared constraint.
    for plan in plans:
        assert "cost optimum" in plan.binding_constraint
        assert plan.cells_per_perturbation == pytest.approx(optimal_depth(500, plan.icc), rel=0.04)


def test_a_library_cap_pushes_the_rest_of_the_budget_into_depth():
    plan = optimal_allocation(100_000, 0.015, 50, max_perturbations=100)
    assert plan.n_perturbations == 100
    assert plan.cells_per_perturbation == 1000
    assert "library size" in plan.binding_constraint
    assert plan.n_eff == pytest.approx(brute_force(100_000, 0.015, 50, 100)[0])


def test_a_depth_cap_leaves_part_of_the_budget_unspent_only_when_it_must():
    plan = optimal_allocation(1000, 0.015, 30, max_cells_per_perturbation=40)
    assert plan.cells_per_perturbation == 30
    assert plan.cells_used == 990
    assert plan.cells_unspent == 10


def test_budget_too_small_is_refused_with_a_reason():
    with pytest.raises(BudgetTooSmall, match="fewer than two perturbations"):
        optimal_allocation(500, 0.015, 400)
    with pytest.raises(BudgetTooSmall):
        allocations(100, {"ICC median": 0.015}, 100)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="ICC must be in"):
        optimal_allocation(10_000, 1.5, 50)
    with pytest.raises(ValueError, match="at least two perturbations"):
        optimal_allocation(10_000, 0.015, 50, max_perturbations=1)
    with pytest.raises(ValueError, match="below min_cells"):
        optimal_allocation(10_000, 0.015, 50, max_cells_per_perturbation=10)
    with pytest.raises(ValueError, match="at least 1"):
        optimal_allocation(10_000, 0.015, 0)


def test_the_exchange_rate_is_exact():
    k, m, icc = 237, 385, 0.0148764
    extra = extra_depth_matching_one_perturbation(k, m, icc)
    assert n_eff(k, m + extra, icc) == pytest.approx(n_eff(k + 1, m, icc))
    # Reported as cells on depth per cell on breadth: K extra cells each, vs m once.
    assert k * extra / m == pytest.approx(7.0, abs=0.1)


def test_no_depth_matches_one_more_perturbation_when_icc_is_high():
    assert extra_depth_matching_one_perturbation(10, 500, 0.5) is None
    assert extra_depth_matching_one_perturbation(10, 500, 1.0) is None
    deep = proposed(10, 500, {"high": 0.5})[0]
    assert deep.depth_cells_per_breadth_cell is None
    assert deep.fraction_of_ceiling > 0.99  # already at the ceiling: depth buys nothing


def test_icc_zero_is_flagged_as_the_no_clustering_limit():
    plan = optimal_allocation(10_000, 0.0, 50)
    assert plan.degenerate
    assert plan.n_eff == plan.cells_used
    assert plan.design_effect == pytest.approx(1.0)


def test_norman_is_already_near_its_saturation_ceiling():
    """The saturation claim, against the repo's own measured ICC.

    Recorded in docs/findings.md; reproduced by scripts/03_saturation_check.py.
    """
    k, icc = NORMAN["conditions"], NORMAN["icc"]
    m = NORMAN["cells"] / k
    limit = ceiling(k, icc)
    assert limit == pytest.approx(15_932, abs=5)
    realised = n_eff(k, m, icc)
    assert realised == pytest.approx(13_591, abs=5)  # m, not the ANOVA m0
    assert realised / limit == pytest.approx(0.853, abs=0.01)
    doubled = n_eff(k, 2 * m, icc)
    assert doubled / realised - 1 < 0.10
    assert doubled / realised == pytest.approx(1.079, abs=0.005)
    # Ten times the depth still cannot reach the ceiling.
    assert n_eff(k, 10 * m, icc) / limit < 1.0


def test_icc_percentiles_come_from_the_effective_n_result():
    result = EffectiveN(
        n_cells=100,
        n_conditions=10,
        m0=10.0,
        icc_median=0.015,
        icc_iqr=(0.004, 0.045),
        n_genes=2000,
        n_eff=50.0,
        inflation=2.0,
        inflation_conditions=10.0,
    )
    assert list(icc_percentiles(result).values()) == [0.004, 0.015, 0.045]
    assert list(icc_percentiles(result)) == ["ICC 25th pct", "ICC median", "ICC 75th pct"]


def test_a_proposed_design_is_scored_at_every_percentile():
    plans = proposed(300, 400, {"low": 0.004, "mid": 0.015, "high": 0.045})
    assert [p.n_perturbations for p in plans] == [300] * 3
    assert [p.cells_per_perturbation for p in plans] == [400] * 3
    assert plans[0].n_eff > plans[-1].n_eff
    assert plans[1].n_eff == pytest.approx(n_eff(300, 400, 0.015))


def test_the_figure_is_a_png(tmp_path):
    from baseline_first.plan import saturation_figure

    plans = allocations(100_000, {"low": 0.004, "mid": 0.015, "high": 0.045}, 50)
    path = tmp_path / "plan.png"
    saturation_figure(plans, 100_000, 50, path, "the bundled fixture", proposal=plans[1])
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_n_eff_rejects_impossible_designs():
    with pytest.raises(ValueError):
        n_eff(0, 10, 0.1)
    with pytest.raises(ValueError):
        n_eff(10, 0, 0.1)
    assert np.isfinite(n_eff(2, 2, 1.0))


# ---------------------------------------------------------------------------
# The cost-aware planner: the pre-registered checks of
# `baseline-first-cost-aware-planner.md` §1.6, written before it was implemented.
# ---------------------------------------------------------------------------


def test_a_free_perturbation_reproduces_the_old_cells_only_answer_exactly():
    """Non-negotiable backwards compatibility: c_pert = 0 is the depth floor.

    Every published number from the cells-only planner must still come out of
    this code unchanged, which is what `--cells-only` is for.
    """
    for m_min in (10, 50, 400):
        for icc in (0.004, 0.015, 0.045):
            plan = optimal_allocation(100_000, icc, m_min, cost_ratio=0)
            assert plan.cells_per_perturbation == m_min
            assert plan.n_perturbations == 100_000 // m_min
            assert "depth floor" in plan.binding_constraint
            assert plan.cost_used == plan.cells_used
            # Identical to calling it with no cost argument at all.
            assert plan.as_dict() == optimal_allocation(100_000, icc, m_min).as_dict()


def test_the_depth_optimum_is_8_14_times_the_square_root_of_the_cost_ratio():
    """§1.6: `sqrt((1-rho)/rho) = 8.1376` at Norman's median ICC."""
    rho = NORMAN["icc"]
    assert np.sqrt((1 - rho) / rho) == pytest.approx(8.1376, abs=5e-4)
    for ratio, expected in ((100, 81), (500, 182), (1000, 257), (2238, 385)):
        assert optimal_depth(ratio, rho) == pytest.approx(8.1376 * np.sqrt(ratio), rel=1e-4)
        assert round(optimal_depth(ratio, rho)) == expected


@pytest.mark.parametrize("ratio", [0, 1, 50, 500, 2238])
@pytest.mark.parametrize("icc", [0.001, 0.015, 0.1, 0.4])
@pytest.mark.parametrize(
    ("budget", "m_min", "k_max", "m_max"),
    [
        (20_000, 30, None, None),
        (19_997, 7, None, None),
        (20_000, 30, 10, None),
        (20_000, 30, None, 60),
        (40_960, 64, 12, 300),
        (10_000, 10, 40, None),
    ],
)
def test_the_cost_aware_grid_matches_brute_force(budget, icc, m_min, k_max, m_max, ratio):
    """The implementation against an exhaustive search, at every cost ratio."""
    plan = optimal_allocation(budget, icc, m_min, k_max, m_max, cost_ratio=ratio)
    best, _, _ = brute_force(budget, icc, m_min, k_max, m_max, ratio=ratio)
    assert plan.n_eff == pytest.approx(best)
    assert plan.cost_used <= budget  # never overspends


def test_the_grid_agrees_with_the_closed_form_when_nothing_binds():
    """§1.6: grid == closed form "to the rounding" when no constraint binds.

    The two cannot agree exactly, and the reason is worth stating. The closed
    form is continuous in both K and m; the grid buys whole perturbations. At
    this budget the closed form wants K* = 146.64, and rounding K down to 146
    would leave budget unspent, so the grid takes K = 147 and trims m to 180 to
    afford it. The n_eff the two reach differs by 0.04%.
    """
    rho, ratio, budget = NORMAN["icc"], 500, 100_000
    m_star, k_star, n_star = closed_form_allocation(budget, rho, ratio)
    assert round(m_star) == 182
    assert round(k_star) == 147
    assert n_star == pytest.approx(7227, abs=1)

    plan = optimal_allocation(budget, rho, 1, cost_ratio=ratio)
    assert plan.n_perturbations == 147
    assert plan.n_eff == pytest.approx(n_star, rel=1e-3)
    assert plan.cells_per_perturbation == pytest.approx(m_star, rel=0.02)
    assert plan.n_eff <= n_star  # the continuous optimum is an upper bound
    assert "cost optimum" in plan.binding_constraint


def test_the_budget_moves_the_library_size_but_never_the_depth():
    """Moerbeek et al. 2003: the budget does not enter m*, it only sets K."""
    rho, ratio = NORMAN["icc"], 500
    depths, libraries = set(), []
    for budget in (50_000, 100_000, 400_000, 1_000_000):
        plan = optimal_allocation(budget, rho, 1, cost_ratio=ratio)
        depths.add(plan.cells_per_perturbation)
        libraries.append(plan.n_perturbations)
    assert max(depths) / min(depths) < 1.05  # the same depth, to integer rounding
    assert libraries == sorted(libraries) and libraries[-1] / libraries[0] > 15


def test_a_vanishing_icc_drives_the_optimum_to_the_depth_cap():
    """§1.6: with no clustering, depth is free information."""
    assert optimal_depth(500, 0.0) == float("inf")
    deep = optimal_allocation(100_000, 1e-9, 50, max_cells_per_perturbation=500, cost_ratio=500)
    assert deep.cells_per_perturbation == 500
    assert deep.n_perturbations == 100  # 100 * (500 + 500) spends the budget exactly
    assert "depth cap" in deep.binding_constraint
    # A cap the budget cannot divide evenly leaves the optimum just under it,
    # because buying one more perturbation is worth more than the last few cells
    # of depth. The cap is still what chose the answer.
    ragged = optimal_allocation(100_000, 1e-9, 50, max_cells_per_perturbation=900, cost_ratio=500)
    assert ragged.cells_per_perturbation == 888
    assert ragged.cells_used > 71 * 900  # more cells than sitting exactly on the cap
    # And with no cap, the deepest design that still buys two perturbations.
    uncapped = optimal_allocation(100_000, 0.0, 50, cost_ratio=500)
    assert uncapped.degenerate
    assert uncapped.n_perturbations == 2
    assert uncapped.design_effect == pytest.approx(1.0)


def test_an_icc_of_one_drives_the_optimum_to_the_depth_floor():
    """§1.6: with cells fully redundant within a condition, depth buys nothing."""
    assert optimal_depth(500, 1.0) == 0.0
    plan = optimal_allocation(100_000, 1.0, 50, cost_ratio=500)
    assert plan.cells_per_perturbation == 50
    assert "depth floor" in plan.binding_constraint
    assert plan.n_eff == pytest.approx(plan.n_perturbations)  # one cell's worth each


def test_the_degenerate_cases_do_not_divide_by_zero():
    """§1.6: both limits must be computable, not merely documented."""
    assert np.isfinite(optimal_depth(0, 1e-12))
    assert optimal_depth(0, 0.0) == 0.0
    assert optimal_depth(1e9, 1.0) == 0.0
    with pytest.raises(ValueError, match="not interior"):
        closed_form_allocation(100_000, 0.0, 500)  # m* is infinite
    with pytest.raises(ValueError, match="not interior"):
        closed_form_allocation(100_000, 0.015, 0)  # m* is zero
    with pytest.raises(ValueError, match="non-negative"):
        optimal_depth(-1, 0.015)
    with pytest.raises(ValueError, match="non-negative"):
        optimal_allocation(100_000, 0.015, 50, cost_ratio=-1)


def test_a_constraint_that_chose_the_answer_says_so():
    """§1.3: the output must name a binding constraint rather than imply an optimum."""
    floor = optimal_allocation(100_000, NORMAN["icc"], 400, cost_ratio=500)
    assert floor.cells_per_perturbation == 400
    assert "depth floor" in floor.binding_constraint
    cap = optimal_allocation(
        100_000, NORMAN["icc"], 50, max_cells_per_perturbation=90, cost_ratio=500
    )
    assert "depth cap" in cap.binding_constraint
    library = optimal_allocation(100_000, NORMAN["icc"], 50, max_perturbations=40, cost_ratio=500)
    assert library.n_perturbations == 40
    assert "library size" in library.binding_constraint
    free = optimal_allocation(100_000, NORMAN["icc"], 50, cost_ratio=500)
    assert "cost optimum" in free.binding_constraint
    assert "Moerbeek" in free.binding_constraint


def test_the_regret_table_reproduces():
    """§1.5: the worked example, and the minimax row.

    Three recommendations is not an answer, so the table says what each costs
    if another ICC is the truth. The diagonal is 100% by construction: the
    denominator is what the planner would have advised had it known.
    """
    table = regret_table(52_215, NORMAN_ICC, 1, cost_ratio=500)
    assert table.depth == {"ICC 25th pct": 342, "ICC median": 187, "ICC 75th pct": 107}
    for label in table.labels:
        assert table.percent[label][label] == pytest.approx(100.0, abs=0.05)
    assert table.percent["ICC 25th pct"]["ICC median"] == pytest.approx(92.5, abs=0.05)
    assert table.percent["ICC 25th pct"]["ICC 75th pct"] == pytest.approx(81.4, abs=0.05)
    assert table.percent["ICC median"]["ICC 25th pct"] == pytest.approx(91.9, abs=0.05)
    assert table.percent["ICC median"]["ICC 75th pct"] == pytest.approx(95.2, abs=0.05)
    assert table.percent["ICC 75th pct"]["ICC 25th pct"] == pytest.approx(73.6, abs=0.05)
    assert table.percent["ICC 75th pct"]["ICC median"] == pytest.approx(94.7, abs=0.05)
    # The median is the minimax choice: 91.9% worst case against 81.4% and 73.6%.
    assert table.minimax == "ICC median"
    assert table.worst["ICC median"] == pytest.approx(91.9, abs=0.05)
    assert max(table.worst, key=lambda k: table.worst[k]) == "ICC median"


def test_the_regret_table_is_all_ones_without_a_cost_term():
    """At cost_ratio 0 every percentile advises the floor, so there is no regret."""
    table = regret_table(100_000, NORMAN_ICC, 50, cost_ratio=0)
    assert set(table.depth.values()) == {50}
    for chosen in table.labels:
        for true in table.labels:
            assert table.percent[chosen][true] == pytest.approx(100.0)


def test_normans_own_depth_is_optimal_at_a_plausible_price():
    """§1.7, the uncomfortable number: 385 cells/perturbation is not a mistake.

    It is the cost optimum if a perturbation costs about 2,240 cells, which is
    a plausible price for guide synthesis, cloning and a well. So the people who
    designed that screen may simply have been in a different cost regime.
    """
    rho = NORMAN["icc"]
    implied = 385**2 * rho / (1 - rho)
    assert implied == pytest.approx(2238, abs=5)
    assert round(optimal_depth(implied, rho)) == 385
    budget = 59 * (implied + 385)
    plan = optimal_allocation(int(budget), rho, 50, cost_ratio=implied)
    assert plan.n_perturbations == 59
    assert plan.cells_per_perturbation == pytest.approx(385, abs=2)
    assert plan.n_eff / n_eff(59, 385, rho) == pytest.approx(1.0, abs=0.002)


def test_the_headline_gain_is_a_function_of_the_cost_ratio_and_vanishes():
    """§1.7: the honest replacement for a single headline multiple.

    Same money, a 59 x 385 default against the cost-aware optimum. The gain is
    large when constructs are cheap and nothing when they are expensive, which
    is why no single number can be quoted.
    """
    rho = NORMAN["icc"]
    default = n_eff(59, 385, rho)
    gains = {}
    for ratio, expected_depth, expected_gain in (
        (100, 81, 0.727),
        (500, 187, 0.115),
        (1000, 257, 0.027),
        (2238, 385, 0.000),
    ):
        budget = int(59 * (ratio + 385))
        plan = optimal_allocation(budget, rho, 50, cost_ratio=ratio)
        assert plan.cells_per_perturbation == expected_depth
        gain = plan.n_eff / default - 1
        assert gain == pytest.approx(expected_gain, abs=0.005)
        gains[ratio] = gain
    # Monotonically decreasing in the cost ratio, to nothing at Norman's own.
    assert list(gains.values()) == sorted(gains.values(), reverse=True)
    assert gains[2238] == pytest.approx(0.0, abs=0.001)


def test_a_proposed_design_is_costed_at_the_cost_ratio():
    plans = proposed(59, 385, {"mid": NORMAN["icc"]}, cost_ratio=500)
    assert plans[0].cells_used == 59 * 385
    assert plans[0].cost_used == 59 * (500 + 385)
    assert plans[0].cost_ratio == 500
    assert proposed(59, 385, {"mid": NORMAN["icc"]})[0].cost_used == 59 * 385


def test_the_cost_aware_figure_is_a_png(tmp_path):
    from baseline_first.plan import saturation_figure

    plans = allocations(100_000, NORMAN_ICC, 50, cost_ratio=500)
    path = tmp_path / "plan.png"
    saturation_figure(
        plans, 100_000, 50, path, "the bundled fixture", proposal=plans[1], cost_ratio=500
    )
    assert path.read_bytes()[:4] == b"\x89PNG"
