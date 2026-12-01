import numpy as np
import pytest
import scipy.sparse as sp

from baseline_first.power import (
    pooled_within_sd,
    required_cells,
    required_cells_from_pilot,
)


def random_effects(k=40, m=60, n_genes=30, sigma_b=1.0, sigma_w=0.5, seed=0):
    rng = np.random.default_rng(seed)
    effects = rng.normal(scale=sigma_b, size=(k, n_genes))
    groups = np.repeat(np.arange(k), m)
    X = effects[groups] + rng.normal(scale=sigma_w, size=(k * m, n_genes))
    return X, groups


@pytest.mark.parametrize("sigma_w", [0.25, 0.5, 2.0])
def test_pooled_within_sd_recovers_the_noise_scale(sigma_w):
    X, groups = random_effects(sigma_w=sigma_w)
    sd = pooled_within_sd(X, groups)
    assert np.median(sd) == pytest.approx(sigma_w, rel=0.05)


def test_sparse_and_dense_agree():
    X, groups = random_effects()
    X = np.clip(X, 0, None)
    assert np.allclose(pooled_within_sd(X, groups), pooled_within_sd(sp.csr_matrix(X), groups))


def test_required_cells_scales_with_the_inverse_square_of_the_effect():
    sd = np.array([1.0])
    one = required_cells(0.5, sd, 2000)[0]
    two = required_cells(1.0, sd, 2000)[0]
    assert one / two == pytest.approx(4.0, rel=1e-6)


def test_required_cells_matches_the_textbook_formula():
    from scipy.stats import norm

    sd, effect, genes = 1.5, 1.0, 2000
    expected = ((norm.ppf(1 - 0.05 / (2 * genes)) + norm.ppf(0.8)) / (np.log(2) * effect / sd)) ** 2
    assert required_cells(effect, np.array([sd]), genes)[0] == pytest.approx(expected)


def test_a_stricter_correction_needs_more_cells():
    sd = np.array([1.0])
    assert required_cells(1.0, sd, 20_000)[0] > required_cells(1.0, sd, 200)[0]
    assert required_cells(1.0, sd, 2000, power=0.95)[0] > required_cells(1.0, sd, 2000)[0]


def test_bad_inputs_are_refused():
    sd = np.array([1.0])
    with pytest.raises(ValueError, match="must be positive"):
        required_cells(0.0, sd, 2000)
    with pytest.raises(ValueError, match="must lie in"):
        required_cells(1.0, sd, 2000, power=1.5)
    with pytest.raises(ValueError, match="at least two groups"):
        pooled_within_sd(np.ones((4, 3)), ["a"] * 4)


def test_a_statement_from_pilot_cells_carries_its_quartiles():
    X, groups = random_effects(sigma_w=1.0)
    statement = required_cells_from_pilot(X, groups, effect_log2fc=1.0)
    assert statement.n_genes_tested == 30
    assert statement.cells_q25 < statement.cells_median < statement.cells_q75
    assert statement.median_within_sd == pytest.approx(1.0, rel=0.05)
    sentence = statement.sentence()
    assert "log2 fold change" in sentence
    assert "80% power" in sentence
    assert f"{statement.cells_median:,.0f}" in sentence
