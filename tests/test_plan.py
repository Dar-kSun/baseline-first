import numpy as np
import pytest

from baseline_first.effective_n import EffectiveN
from baseline_first.plan import (
    BudgetTooSmall,
    allocations,
    ceiling,
    extra_depth_matching_one_perturbation,
    icc_percentiles,
    n_eff,
    optimal_allocation,
    proposed,
)

# Norman 2019, as measured by scripts/02_effective_n_survey.py
NORMAN = {"cells": 91205, "conditions": 237, "icc": 0.0148764, "n_eff": 13677.6}


def brute_force(budget, icc, m_min, k_max=None, m_max=None):
    """The best (n_eff, K, m) over every feasible integer allocation."""
    best = (0.0, 0, 0)
    for m in range(m_min, (m_max or budget) + 1):
        k = budget // m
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


def test_the_allocation_does_not_depend_on_icc_but_n_eff_does():
    icc_by_label = {"ICC 25th pct": 0.004, "ICC median": 0.015, "ICC 75th pct": 0.045}
    plans = allocations(200_000, icc_by_label, 50)
    designs = {(p.n_perturbations, p.cells_per_perturbation) for p in plans}
    assert len(designs) == 1
    assert plans[0].n_eff > plans[1].n_eff > plans[2].n_eff
    assert plans[0].n_eff / plans[2].n_eff > 2.5  # the same design, 2.7x apart in n_eff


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
