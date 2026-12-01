"""How many cells per perturbation a stated effect needs, under a stated test.

A power statement is the most legible thing this repo could print, and the
easiest to fake: the number is meaningless without an explicit effect-size
model and an explicit test. Both are named in `MODEL` and `TEST` below and are
printed with every number this module produces.

The effect size is a log2 fold change, because that is the unit a screen is
designed in. Converting it to a detectable shift needs the within-perturbation
standard deviation of each gene, which is a property of the assay and of the
dataset, so this module cannot run without pilot data: there is no universal
value to fall back on, exactly as with ICC. `required_cells_from_pilot`
therefore takes real cells, and the CLI refuses the request if it has none.

Treating cells within a perturbation as independent is correct *here* and wrong
in `effective_n`, which is not a contradiction: the clustering this repo warns
about is between perturbations, and this statement is about one perturbation's
own mean. Nothing in it accounts for guide efficiency, batch, or count
overdispersion beyond what the log transform leaves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

MODEL = (
    "Effect size: a log2 fold change in a gene's mean expression, converted to "
    "standard-deviation units with that gene's pooled within-perturbation SD of "
    "log1p-normalised expression, measured in the pilot data you supplied."
)
TEST = (
    "Test: a two-sided z-test of one perturbation's m cells against a large control "
    "pool, Bonferroni-corrected across the genes tested, at the stated power."
)
CAVEAT = (
    "The conversion treats a log2 fold change as a shift of ln(2)*log2FC on the "
    "log1p scale, which holds for genes expressed well above zero and overstates "
    "detectability for near-zero genes. Guide efficiency, batch and count "
    "overdispersion are not in the model."
)


@dataclass(frozen=True)
class PowerStatement:
    """Cells per perturbation needed to detect `effect_log2fc`, per gene quartiles."""

    effect_log2fc: float
    power: float
    alpha: float
    n_genes_tested: int
    cells_q25: float
    cells_median: float
    cells_q75: float
    median_within_sd: float

    def as_dict(self) -> dict:
        return asdict(self)

    def sentence(self) -> str:
        return (
            f"To detect a {self.effect_log2fc:g} log2 fold change at {self.power:.0%} power, "
            f"Bonferroni-corrected across {self.n_genes_tested:,} genes "
            f"(alpha {self.alpha:g}), the median gene needs "
            f"{self.cells_median:,.0f} cells per perturbation "
            f"(quartiles {self.cells_q25:,.0f} to {self.cells_q75:,.0f} across genes)."
        )


def pooled_within_sd(X, groups, n_top_genes: int = 2000) -> np.ndarray:
    """Pooled within-group SD per gene, on the `n_top_genes` most variable genes.

    `X` is cells x genes on a variance-stabilised scale (e.g. log1p-normalised),
    `groups` one label per cell. The same gene selection as `effective_n`.
    """
    X = sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X, dtype=float)
    labels = np.asarray(groups).astype(str)
    unique, inverse = np.unique(labels, return_inverse=True)
    k, n = len(unique), X.shape[0]
    if k < 2 or n - k < 1:
        raise ValueError("need at least two groups, and more cells than groups")
    mean = np.asarray(X.mean(axis=0)).ravel()
    squares = X.multiply(X) if sp.issparse(X) else X**2
    variance = np.asarray(squares.mean(axis=0)).ravel() - mean**2
    top = np.sort(np.argsort(-variance, kind="stable")[: min(n_top_genes, X.shape[1])])
    X = X[:, top]
    squares = X.multiply(X) if sp.issparse(X) else X**2
    indicator = sp.csr_matrix((np.ones(n), (inverse, np.arange(n))), shape=(k, n))
    sums = indicator @ X
    sums = np.asarray(sums.todense()) if sp.issparse(sums) else np.asarray(sums)
    sizes = np.bincount(inverse, minlength=k).astype(float)
    total_squares = np.asarray(squares.sum(axis=0)).ravel()
    within = total_squares - (sums**2 / sizes[:, None]).sum(axis=0)
    return np.sqrt(np.maximum(within, 0.0) / (n - k))


def required_cells(
    effect_log2fc: float,
    within_sd: np.ndarray,
    n_genes_tested: int,
    power: float = 0.8,
    alpha: float = 0.05,
) -> np.ndarray:
    """Cells per perturbation needed per gene, for the test named in `TEST`."""
    if effect_log2fc <= 0:
        raise ValueError("effect_log2fc must be positive")
    if not 0 < power < 1 or not 0 < alpha < 1:
        raise ValueError("power and alpha must lie in (0, 1)")
    shift = np.log(2) * effect_log2fc
    z_alpha = norm.ppf(1 - alpha / (2 * n_genes_tested))
    z_power = norm.ppf(power)
    with np.errstate(divide="ignore", invalid="ignore"):
        standardised = shift / np.asarray(within_sd, dtype=float)
    return ((z_alpha + z_power) / standardised) ** 2


def required_cells_from_pilot(
    X,
    groups,
    effect_log2fc: float,
    n_top_genes: int = 2000,
    power: float = 0.8,
    alpha: float = 0.05,
) -> PowerStatement:
    """A `PowerStatement` for `effect_log2fc`, with the SDs taken from pilot cells."""
    sd = pooled_within_sd(X, groups, n_top_genes=n_top_genes)
    sd = sd[np.isfinite(sd) & (sd > 0)]
    if len(sd) == 0:
        raise ValueError("no gene in the pilot has non-zero within-perturbation variance")
    cells = required_cells(effect_log2fc, sd, len(sd), power=power, alpha=alpha)
    q25, median, q75 = np.percentile(cells, [25, 50, 75])
    return PowerStatement(
        effect_log2fc=float(effect_log2fc),
        power=float(power),
        alpha=float(alpha),
        n_genes_tested=len(sd),
        cells_q25=float(q25),
        cells_median=float(median),
        cells_q75=float(q75),
        median_within_sd=float(np.median(sd)),
    )
