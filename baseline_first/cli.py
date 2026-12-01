"""Command-line interface: baseline-first report / plan / card / check-leakage / version."""

from __future__ import annotations

from pathlib import Path

import typer

from baseline_first import __version__

app = typer.Typer(help="Run the dumb baseline before you train the big model.")

DATASETS = ("norman2019", "fixture")
FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "norman2019_mini.h5ad"


@app.callback()
def main() -> None:
    """Keep the CLI a command group."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def card(
    dataset: str = typer.Option("norman2019", help=f"one of {', '.join(DATASETS)}"),
    folds: int = typer.Option(5, help="cross-validation folds over perturbations"),
    seed: int = typer.Option(0),
    out: Path = typer.Option(Path("results"), help="results directory"),
) -> None:
    """Run the baselines and effective-n estimate, and write a verdict card."""
    import anndata as ad

    from baseline_first.baselines import GlobalMean, HVGRidge
    from baseline_first.data import load_norman2019
    from baseline_first.effective_n import effective_n
    from baseline_first.evaluate import evaluate, summarise
    from baseline_first.verdict import make_card

    if dataset not in DATASETS:
        raise typer.BadParameter(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    adata = ad.read_h5ad(FIXTURE) if dataset == "fixture" else load_norman2019()
    for layer in [name for name in adata.layers if name is not None]:
        del adata.layers[layer]
    typer.echo(f"{dataset}: {adata.n_obs:,} cells; evaluating baselines ({folds} folds)...")
    results = evaluate(adata, [GlobalMean(), HVGRidge()], n_folds=folds, seed=seed)
    summary = summarise(results, seed=seed)
    n = effective_n(adata.X, adata.obs["perturbation"])
    path = make_card(
        dataset,
        summary,
        n,
        out / dataset,
        command=f"baseline-first card --dataset {dataset} --folds {folds} --seed {seed}",
        split=f"{folds}-fold cross-validation over perturbations; control always in training",
    )
    typer.echo(f"wrote {path}")


def _open(h5ad: Path | None, dataset: str | None) -> tuple[object, str, str]:
    """Return (adata, name, source) for a file path or a bundled dataset name."""
    import anndata as ad

    from baseline_first.data import load_norman2019

    if (h5ad is None) == (dataset is None):
        raise typer.BadParameter("give exactly one of a FILE argument or --dataset")
    if dataset is not None:
        if dataset not in DATASETS:
            raise typer.BadParameter(f"unknown dataset {dataset!r}; choose from {DATASETS}")
        if dataset == "fixture":
            return ad.read_h5ad(FIXTURE), "fixture", f"bundled fixture {FIXTURE.name}"
        return load_norman2019(), dataset, "Norman et al. 2019 (GEARS copy, see data/MANIFEST.md)"
    if not h5ad.exists():
        raise typer.BadParameter(f"{h5ad} does not exist")
    return ad.read_h5ad(h5ad), h5ad.stem, str(h5ad)


@app.command()
def report(
    h5ad: Path = typer.Argument(None, help="AnnData (.h5ad) file to qualify"),
    dataset: str = typer.Option(None, help=f"a bundled dataset instead of a file: {DATASETS}"),
    out: Path = typer.Option(None, help="output HTML file (default results/report/<name>.html)"),
    perturbation_key: str = typer.Option("perturbation", help="obs column naming the perturbation"),
    folds: int = typer.Option(3, help="cross-validation folds over perturbations"),
    seed: int = typer.Option(0),
    genes: int = typer.Option(2000, help="most variable genes used for the ICC"),
) -> None:
    """Qualify a dataset: one self-contained HTML report, with a verdict per section."""
    from baseline_first.report import build_report, summarise_verdicts, write_report

    adata, name, source = _open(h5ad, dataset)
    # A layer whose name is None is an alias for .X, so never delete that one.
    for layer in [name for name in getattr(adata, "layers", {}) if name is not None]:
        del adata.layers[layer]
    target = out or Path("results/report") / f"{name}.html"
    command = (
        f"baseline-first report {h5ad or ''}{'--dataset ' + dataset if dataset else ''} "
        f"--folds {folds} --seed {seed}".strip()
    )
    typer.echo(f"{name}: {adata.n_obs:,} cells x {adata.n_vars:,} genes; qualifying...")
    built = build_report(
        adata,
        dataset=name,
        source=source,
        command=command,
        folds=folds,
        seed=seed,
        pert_key=perturbation_key,
        n_top_genes=genes,
    )
    path = write_report(built, target)
    typer.echo(summarise_verdicts(built))
    typer.echo(f"wrote {path} ({path.stat().st_size / 1024:,.0f} KiB, no external assets)")


def _icc_sources(
    icc: float | None,
    icc_low: float | None,
    icc_high: float | None,
    pilot: Path | None,
    pilot_key: str,
    genes: int,
) -> tuple[dict[str, float], str, object]:
    """The three ICC percentiles, where they came from, and the pilot data if any.

    Refuses rather than inventing an ICC, and refuses a single ICC without its
    interquartile range: one allocation from one median claims a precision this
    estimator does not have.
    """
    import anndata as ad

    from baseline_first.effective_n import effective_n
    from baseline_first.plan import icc_percentiles

    if pilot is not None:
        if icc is not None:
            raise typer.BadParameter("give either --pilot or --icc, not both")
        adata = ad.read_h5ad(pilot)
        if pilot_key not in adata.obs.columns:
            raise typer.BadParameter(f"no {pilot_key!r} column in {pilot}")
        result = effective_n(adata.X, adata.obs[pilot_key].astype(str), n_top_genes=genes)
        source = (
            f"{pilot.name}: {result.n_cells:,} cells in {result.n_conditions:,} conditions, "
            f"per-gene ICC over {result.n_genes:,} genes"
        )
        return icc_percentiles(result), source, adata
    if icc is None:
        raise typer.BadParameter(
            "no ICC. The intraclass correlation is a property of your dataset and assay, so "
            "there is no default to fall back on: pass --pilot with data you already have, or "
            "--icc with --icc-low and --icc-high from a published estimate on comparable data."
        )
    if icc_low is None or icc_high is None:
        raise typer.BadParameter(
            "--icc needs --icc-low and --icc-high. ICC is a per-gene quantity with a wide "
            "spread (see docs/effective-n-method.md), and a plan quoted from one median "
            "claims a precision the estimate does not have."
        )
    if not icc_low <= icc <= icc_high:
        raise typer.BadParameter("--icc must lie between --icc-low and --icc-high")
    return (
        {"ICC 25th pct": icc_low, "ICC median": icc, "ICC 75th pct": icc_high},
        "the values you supplied",
        None,
    )


@app.command()
def plan(
    cells: int = typer.Option(None, help="total cell budget"),
    money: float = typer.Option(None, help="money budget, with --cost-per-cell"),
    cost_per_cell: float = typer.Option(None, help="cost of one cell, with --money"),
    icc: float = typer.Option(None, help="median ICC, with --icc-low and --icc-high"),
    icc_low: float = typer.Option(None, help="25th-percentile ICC across genes"),
    icc_high: float = typer.Option(None, help="75th-percentile ICC across genes"),
    pilot: Path = typer.Option(None, help="pilot .h5ad to estimate the ICC from"),
    pilot_key: str = typer.Option("perturbation", help="obs column naming the perturbation"),
    min_cells: int = typer.Option(
        50, help="floor on cells per perturbation; a measurement choice, not from this model"
    ),
    max_perturbations: int = typer.Option(None, help="library size, if it is capped"),
    max_cells_per_perturbation: int = typer.Option(None, help="depth cap, if there is one"),
    proposed_perturbations: int = typer.Option(None, help="a design you have in mind: K"),
    proposed_cells: int = typer.Option(None, help="a design you have in mind: cells each"),
    plot: Path = typer.Option(None, help="write the saturation figure here (PNG)"),
    export_methods: bool = typer.Option(False, help="print a paragraph for a methods section"),
    power_effect_size: float = typer.Option(
        None, help="log2 fold change to power for; needs --pilot"
    ),
    genes: int = typer.Option(2000, help="most variable genes used for the ICC"),
) -> None:
    """Spend a cell budget: the allocation maximising effective sample size, at three ICCs."""
    from baseline_first import plan as planning

    if (cells is None) == (money is None and cost_per_cell is None):
        raise typer.BadParameter("give either --cells, or --money with --cost-per-cell")
    if cells is None:
        if money is None or cost_per_cell is None or cost_per_cell <= 0:
            raise typer.BadParameter("--money needs a positive --cost-per-cell")
        cells = int(money // cost_per_cell)
        typer.echo(f"budget: {money:,.0f} / {cost_per_cell:g} per cell = {cells:,} cells")
    icc_by_label, icc_source, pilot_data = _icc_sources(
        icc, icc_low, icc_high, pilot, pilot_key, genes
    )
    if power_effect_size is not None and pilot_data is None:
        raise typer.BadParameter(
            "--power-effect-size needs --pilot: converting a fold change into a detectable "
            "shift needs the within-perturbation spread of your own data, and there is no "
            "universal value for it."
        )
    try:
        plans = planning.allocations(
            cells, icc_by_label, min_cells, max_perturbations, max_cells_per_perturbation
        )
    except planning.BudgetTooSmall as err:
        typer.echo(f"REFUSED: {err}", err=True)
        raise typer.Exit(1) from err

    typer.echo(f"\nICC from {icc_source}.\n")
    typer.echo(
        "| ICC percentile | ICC | allocation | n_eff | % of K/ICC ceiling "
        "| one more perturbation is worth |"
    )
    typer.echo("|---|---|---|---|---|---|")
    for item in plans:
        trade = (
            "no depth matches it"
            if item.depth_cells_per_breadth_cell is None
            else f"{item.depth_cells_per_breadth_cell:,.1f}x its cells on depth"
        )
        typer.echo(
            f"| {item.label} | {item.icc:.4g} | {item.n_perturbations:,} x "
            f"{item.cells_per_perturbation:,} cells | {item.n_eff:,.0f} | "
            f"{item.fraction_of_ceiling:.0%} (ceiling {item.ceiling:,.0f}) | {trade} |"
        )
    middle = plans[len(plans) // 2]
    typer.echo(
        f"\nThe allocation is the same at all three ICCs: at a fixed budget n_eff falls "
        f"monotonically with depth, so the optimum sits at {middle.binding_constraint}. "
        f"What the ICC changes is the n_eff it reaches "
        f"({plans[0].n_eff:,.0f} to {plans[-1].n_eff:,.0f}, a factor of "
        f"{plans[0].n_eff / plans[-1].n_eff:,.1f}) and the ceiling above it."
    )
    if middle.cells_unspent:
        typer.echo(f"{middle.cells_unspent:,} cells of the budget are left over.")
    if any(item.degenerate for item in plans):
        typer.echo(
            "At ICC = 0 the design effect is 1: cells are independent, n_eff is just the "
            "cells spent, and that row is the no-clustering limit rather than a recommendation."
        )

    proposal = None
    if (proposed_perturbations is None) != (proposed_cells is None):
        raise typer.BadParameter("--proposed-perturbations and --proposed-cells go together")
    if proposed_perturbations is not None:
        theirs = planning.proposed(proposed_perturbations, proposed_cells, icc_by_label)
        proposal = theirs[len(theirs) // 2]
        typer.echo(
            f"\nYour design: {proposed_perturbations:,} x {proposed_cells:,} = "
            f"{proposal.cells_used:,} cells, n_eff {theirs[0].n_eff:,.0f} to "
            f"{theirs[-1].n_eff:,.0f} across the ICC range ({proposal.n_eff:,.0f} at the "
            f"median), {proposal.fraction_of_ceiling:.0%} of its own K/ICC ceiling."
        )
        if proposal.cells_used <= cells:
            typer.echo(
                f"The same cells allocated as above reach n_eff {middle.n_eff:,.0f} at the "
                f"median ICC, a factor of {middle.n_eff / proposal.n_eff:,.2f}."
            )

    if power_effect_size is not None:
        from baseline_first.power import CAVEAT, MODEL, TEST, required_cells_from_pilot

        statement = required_cells_from_pilot(
            pilot_data.X,
            pilot_data.obs[pilot_key].astype(str),
            effect_log2fc=power_effect_size,
            n_top_genes=genes,
        )
        typer.echo("\n" + statement.sentence())
        typer.echo(f"{MODEL}\n{TEST}\n{CAVEAT}")
        typer.echo(
            "This is a statement about one perturbation's own mean, which is why it treats "
            "that perturbation's cells as independent; the clustering this repo warns about "
            "is between perturbations."
        )

    typer.echo(f"\nModel: {planning.MODEL}\nLimits: {planning.LIMITS}")
    typer.echo(
        "This allocation maximises effective sample size under that model. It is not "
        "optimal for model performance, which is a different claim."
    )

    if plot is not None:
        plot.parent.mkdir(parents=True, exist_ok=True)
        planning.saturation_figure(plans, cells, min_cells, plot, icc_source, proposal)
        typer.echo(f"wrote {plot}")
    if export_methods:
        typer.echo("\n--- methods paragraph ---")
        typer.echo(_methods_paragraph(plans, cells, min_cells, icc_source, proposal))


def _methods_paragraph(plans, cells: int, min_cells: int, icc_source: str, proposal) -> str:
    """A paragraph stating the allocation, the assumptions, and the ICC and its interval."""
    middle = plans[len(plans) // 2]
    trade = (
        "no attainable depth matches one further perturbation"
        if middle.depth_cells_per_breadth_cell is None
        else (
            f"one further perturbation adds as much effective sample size as "
            f"{middle.depth_cells_per_breadth_cell:,.1f} times its cells spent on depth"
        )
    )
    return (
        f"Cells were allocated to maximise effective sample size under the Kish (1965) design "
        f"effect, n_eff = K*m / (1 + (m-1)*ICC), for K perturbations at m cells each. The "
        f"intraclass correlation was estimated from {icc_source}, giving a median of "
        f"{middle.icc:.4g} (25th to 75th percentile across genes {plans[0].icc:.4g} to "
        f"{plans[-1].icc:.4g}). At a budget of {cells:,} cells and a floor of {min_cells:,} "
        f"cells per perturbation, the n_eff-maximising design is {middle.n_perturbations:,} "
        f"perturbations at {middle.cells_per_perturbation:,} cells each, giving n_eff "
        f"{middle.n_eff:,.0f} at the median ICC and {plans[0].n_eff:,.0f} to "
        f"{plans[-1].n_eff:,.0f} across that percentile range. Effective sample size is "
        f"bounded by K/ICC = {middle.ceiling:,.0f} however deep the sequencing, so {trade}"
        + (
            f"; the design originally proposed, {proposal.n_perturbations:,} perturbations at "
            f"{proposal.cells_per_perturbation:,} cells, reaches n_eff {proposal.n_eff:,.0f}"
            if proposal is not None
            else ""
        )
        + ". The design effect assumes roughly balanced groups and approximately normal, "
        "homoscedastic condition effects; batch, guide efficiency and cell-cycle structure "
        "lie outside the model and will lower realised effective sample size. The allocation "
        "is optimal for effective sample size, not for the performance of any particular "
        "model."
    )


@app.command("check-leakage")
def check_leakage(
    h5ad: Path = typer.Argument(..., help="AnnData file with a train/test column in obs"),
    split_col: str = typer.Option("split", help="obs column holding 'train' / 'test'"),
    keys: list[str] = typer.Option(["perturbation"], "--key", help="group keys to check"),
) -> None:
    """Fail (exit 1) if any group value appears in both train and test."""
    import anndata as ad

    from baseline_first.splits import LeakageError, assert_no_leakage

    obs = ad.read_h5ad(h5ad, backed="r").obs
    try:
        assert_no_leakage(obs[obs[split_col] == "train"], obs[obs[split_col] == "test"], keys)
    except LeakageError as err:
        typer.echo(f"LEAKAGE: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(f"no leakage on {', '.join(keys)}")


if __name__ == "__main__":
    app()
