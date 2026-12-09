"""The allocation-vs-accuracy experiment: its guards, and that its verdict is computed.

Pre-registration: `docs/PREREG_allocation_vs_quality.md`. The point of these
tests is that the three things that could quietly invalidate the experiment
cannot happen silently:

1. a test perturbation reaching a training set,
2. an infeasible arm being shrunk instead of raising,
3. the verdict being chosen rather than derived from the committed rule.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baseline_first.splits import LeakageError, assert_no_leakage

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "16_allocation_vs_quality.py"
RESULTS = ROOT / "results" / "allocation_quality"


def load_script():
    """Import the script by path; its name starts with a digit, so it is not importable."""
    spec = importlib.util.spec_from_file_location("allocation_vs_quality", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution because @dataclass looks its own module up in
    # sys.modules while the class body is being processed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


study = load_script()


# --- the arms themselves ----------------------------------------------------


def test_every_arm_is_declared_with_the_numbers_the_prereg_committed_to():
    """An arm edited after the fact would invalidate the pre-registration."""
    declared = {a.name: (a.n_perturbations, a.cells_per_perturbation) for a in study.ARMS}
    assert declared == {
        "A1": (160, 100),
        "A2": (133, 120),
        "A3": (106, 150),
        "A4": (80, 200),
        "A5": (53, 300),
        "A6": (40, 400),
        "B1": (175, 50),
        "B2": (95, 250),
        "B3": (170, 75),
        "B4": (88, 300),
        "C_default": (59, 385),
        "C_optimum": (76, 187),
    }


def test_experiment_a_holds_cells_constant_and_spreads_n_eff():
    """A's whole design: vary the allocation, hold the bill."""
    a = [arm for arm in study.ARMS if arm.experiment == "A"]
    # Whole perturbations at whole depths cannot hit 16,000 exactly; within
    # 1% is close enough that the bill is not what varies across the sweep.
    assert all(abs(arm.cells / 16_000 - 1) < 0.01 for arm in a)
    assert max(arm.n_eff for arm in a) / min(arm.n_eff for arm in a) == pytest.approx(2.8, abs=0.05)
    breadth = [arm.n_perturbations for arm in a]
    assert max(breadth) / min(breadth) == pytest.approx(4.0, abs=0.05)


def test_the_b_pair_separates_n_eff_from_breadth_and_from_raw_cells():
    """B is the only experiment that can decide which quantity governs."""
    arms = {a.name: a for a in study.ARMS}
    b1, b2 = arms["B1"], arms["B2"]
    # n_eff matched, breadth and cell count pulling opposite ways.
    assert abs(b1.n_eff / b2.n_eff - 1) < 0.01
    assert b1.n_perturbations / b2.n_perturbations == pytest.approx(1.84, abs=0.02)
    assert b2.cells / b1.cells == pytest.approx(2.71, abs=0.02)
    # The second pair: breadth and n_eff agree, cell count disagrees.
    b3, b4 = arms["B3"], arms["B4"]
    assert b3.n_perturbations > b4.n_perturbations and b3.n_eff > b4.n_eff
    assert b4.cells > b3.cells


def test_experiment_c_compares_at_equal_cost_not_equal_cells():
    """C is the comparison a lab faces: same money, not same cells."""
    arms = {a.name: a for a in study.ARMS}
    default, optimum = arms["C_default"], arms["C_optimum"]
    ratio = 500
    cost = lambda a: a.n_perturbations * (ratio + a.cells_per_perturbation)  # noqa: E731
    assert cost(default) == 52_215
    assert cost(optimum) <= cost(default)  # never more money than the default
    assert optimum.cells < default.cells  # fewer cells, more perturbations
    assert optimum.n_eff / default.n_eff - 1 == pytest.approx(0.115, abs=0.005)


# --- guard 1: an infeasible arm raises --------------------------------------


def test_an_infeasible_arm_raises_rather_than_shrinking():
    """§2.3 of the brief: never silently shrunk.

    Silently dropping to the perturbations that happen to be available would
    turn an arm into a different arm, and the n_eff on the x-axis would then be
    a number the run never had.
    """
    counts = pd.Series({f"P{i}": 100 for i in range(20)})
    arm = study.Arm("too_wide", "A", n_perturbations=50, cells_per_perturbation=100)
    with pytest.raises(study.InfeasibleArm, match="infeasible"):
        study.draw(arm, counts, np.random.default_rng(0))
    # And it says what it needed and what it had, so the arm can be recomputed.
    with pytest.raises(study.InfeasibleArm, match="only 20"):
        study.draw(arm, counts, np.random.default_rng(0))


def test_the_depth_requirement_drops_perturbations_before_drawing_and_counts_them():
    counts = pd.Series(
        {**{f"shallow{i}": 40 for i in range(30)}, **{f"deep{i}": 500 for i in range(10)}}
    )
    arm = study.Arm("deep", "A", n_perturbations=10, cells_per_perturbation=100)
    chosen, dropped = study.draw(arm, counts, np.random.default_rng(0))
    assert dropped == 30
    assert len(chosen) == 10
    assert all(name.startswith("deep") for name in chosen)
    # One more than the pool holds at that depth, and it refuses.
    with pytest.raises(study.InfeasibleArm):
        study.draw(study.Arm("x", "A", 11, 100), counts, np.random.default_rng(0))


# --- guard 2: the test set never reaches training ---------------------------


def test_a_training_set_sharing_a_perturbation_with_the_test_set_raises():
    """The assertion the script runs on every arm and every seed.

    Built deliberately leaky here, because a guard that is never seen to fire
    is not a guard.
    """
    train = pd.DataFrame({"perturbation": ["A", "A", "B", "C"]})
    clean = pd.DataFrame({"perturbation": ["X", "Y"]})
    assert_no_leakage(train, clean, keys="perturbation")
    leaky = pd.DataFrame({"perturbation": ["X", "B"]})
    with pytest.raises(LeakageError):
        assert_no_leakage(train, leaky, keys="perturbation")


def test_the_drawn_arm_never_contains_a_test_perturbation():
    """`draw` picks only from the pool it is handed, which excludes the test set."""
    test_set = {f"T{i}" for i in range(20)}
    counts = pd.Series({f"P{i}": 400 for i in range(60)})
    arm = study.Arm("a", "A", 40, 300)
    for seed in range(10):
        chosen, _ = study.draw(arm, counts, np.random.default_rng(seed))
        assert not set(chosen) & test_set
        assert len(set(chosen)) == arm.n_perturbations  # drawn without replacement


# --- guard 3: the verdict is computed from the rule -------------------------


def _synthetic(scores: dict[str, float], sd: float = 0.004, seeds: int = 10):
    """Per-seed rows with a given mean per arm, so `judge` has something to judge."""
    rows = []
    for arm in study.ARMS:
        rng = np.random.default_rng(abs(hash(arm.name)) % 2**31)
        noise = rng.normal(0, sd, seeds)
        noise -= noise.mean()
        for seed in range(seeds):
            rows.append(
                {
                    "arm": arm.name,
                    "experiment": arm.experiment,
                    "K": arm.n_perturbations,
                    "m": arm.cells_per_perturbation,
                    "cells": arm.cells,
                    "predicted_n_eff": arm.n_eff,
                    "model": "HVGRidge",
                    "seed": seed,
                    "pearson_delta": 0.7,
                    "scaled_pearson_delta": scores[arm.name] + noise[seed],
                    "measured_icc": 0.015,
                    "dropped_perturbations": 0,
                }
            )
    return pd.DataFrame(rows)


def test_the_rule_passes_a_clean_n_eff_trend_and_calls_b_for_n_eff():
    """Scores built to follow n_eff exactly: the rule must say so."""
    scores = {a.name: 0.3 + a.n_eff / 20_000 for a in study.ARMS}
    frame = _synthetic(scores)
    verdict = study.judge(frame, frame, np.array([0.5]), np.array([0.9]), np.zeros(60))
    assert verdict["A"]["passes"] is True
    assert verdict["A"]["spearman"] == pytest.approx(1.0)
    assert verdict["B"]["supports"] == "n_eff"  # B1 and B2 n_eff differ by 0.2%
    assert verdict["claim_allowed_in_readme"] is True


def test_the_rule_refuses_a_flat_result():
    """No trend, no claim. The default outcome must be the cautious one."""
    frame = _synthetic({a.name: 0.5 for a in study.ARMS})
    verdict = study.judge(frame, frame, np.array([0.5]), np.array([0.9]), np.zeros(60))
    assert verdict["A"]["passes"] is False
    assert verdict["claim_allowed_in_readme"] is False


def test_the_rule_detects_breadth_rather_than_n_eff():
    """If breadth is what governs, B must say breadth and the claim must fail."""
    scores = {a.name: 0.3 + a.n_perturbations / 400 for a in study.ARMS}
    frame = _synthetic(scores)
    verdict = study.judge(frame, frame, np.array([0.5]), np.array([0.9]), np.zeros(60))
    assert verdict["B"]["supports"] == "breadth"
    assert verdict["claim_allowed_in_readme"] is False


def test_the_rule_detects_raw_cell_count():
    scores = {a.name: 0.3 + a.cells / 60_000 for a in study.ARMS}
    frame = _synthetic(scores)
    verdict = study.judge(frame, frame, np.array([0.5]), np.array([0.9]), np.zeros(60))
    assert verdict["B"]["supports"] == "raw cells"
    assert verdict["claim_allowed_in_readme"] is False


def test_the_noise_floor_excludes_the_arms_with_no_sampling_slack():
    """B1, B3 and B4 use every eligible perturbation, so their spread is narrower."""
    assert study.NO_SLACK == {"B1", "B3", "B4"}
    frame = _synthetic({a.name: 0.5 for a in study.ARMS})
    # Give the no-slack arms an absurd spread; the floor must ignore it.
    mask = frame["arm"].isin(study.NO_SLACK)
    frame.loc[mask, "scaled_pearson_delta"] += np.tile([0, 5], mask.sum() // 2)
    verdict = study.judge(frame, frame, np.array([0.5]), np.array([0.9]), np.zeros(60))
    assert verdict["noise_floor_sd"] < 0.05


# --- the committed run ------------------------------------------------------


@pytest.mark.skipif(
    not (RESULTS / "results.json").exists(), reason="run scripts/16_allocation_vs_quality.py"
)
def test_the_committed_run_used_one_set_of_anchors_and_states_its_verdict():
    verdict = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    assert verdict["prereg"] == "docs/PREREG_allocation_vs_quality.md"
    assert verdict["rho_icc_used"] == pytest.approx(0.0148764)
    # One anchor pair for the whole run: scaled scores are comparable across arms.
    assert 0 < verdict["anchors"]["global_mean_pearson_delta"] < 1
    assert (
        verdict["anchors"]["replicate_pearson_delta"]
        > (verdict["anchors"]["global_mean_pearson_delta"])
    )
    assert verdict["anchors"]["n_test_perturbations"] == 60
    assert isinstance(verdict["claim_allowed_in_readme"], bool)
    frame = pd.read_csv(RESULTS / "per_seed.csv")
    assert set(frame["arm"]) == {a.name for a in study.ARMS}
    assert frame.groupby(["arm", "model"])["seed"].nunique().min() == 10
