"""Command-line interface: baseline-first report / plan / card / score / check-leakage / version."""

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


def _cost_ratio(
    cost_ratio: float | None,
    cost_per_perturbation: float | None,
    cost_per_cell: float | None,
    cells_only: bool,
) -> float:
    """What one perturbation costs in cells, from whichever of the three forms was given.

    Refuses if none was, rather than defaulting: the optimal depth is
    `sqrt(r * (1-ICC)/ICC)`, so a default `r` would be a silent default answer.
    """
    from baseline_first import plan as planning

    given = [
        name
        for name, value in (
            ("--cost-ratio", cost_ratio is not None),
            ("--cost-per-perturbation", cost_per_perturbation is not None),
            ("--cells-only", cells_only),
        )
        if value
    ]
    if len(given) > 1:
        raise typer.BadParameter(f"give only one of {', '.join(given)}")
    if not given:
        raise typer.BadParameter(planning.NO_COST_MODEL)
    if cells_only:
        return 0.0
    if cost_ratio is not None:
        if cost_ratio < 0:
            raise typer.BadParameter("--cost-ratio cannot be negative")
        return float(cost_ratio)
    if cost_per_cell is None or cost_per_cell <= 0:
        raise typer.BadParameter(
            "--cost-per-perturbation needs a positive --cost-per-cell: the optimum depends "
            "on the ratio between them, not on either price alone. Or give --cost-ratio "
            "directly."
        )
    if cost_per_perturbation < 0:
        raise typer.BadParameter("--cost-per-perturbation cannot be negative")
    return float(cost_per_perturbation) / float(cost_per_cell)


@app.command()
def plan(
    cells: int = typer.Option(None, help="total cell budget"),
    money: float = typer.Option(None, help="money budget, with --cost-per-cell"),
    cost_per_cell: float = typer.Option(None, help="cost of one cell, with --money"),
    cost_per_perturbation: float = typer.Option(
        None, help="cost of bringing in one perturbation, with --cost-per-cell"
    ),
    cost_ratio: float = typer.Option(
        None, help="a perturbation costs as much as this many cells (unit-free)"
    ),
    cells_only: bool = typer.Option(
        False, "--cells-only", help="price a perturbation at zero: the old cells-only model"
    ),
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
    # The ICC is resolved first: it is the older and more fundamental refusal,
    # and a plan without one is not a plan at all.
    icc_by_label, icc_source, pilot_data = _icc_sources(
        icc, icc_low, icc_high, pilot, pilot_key, genes
    )
    ratio = _cost_ratio(cost_ratio, cost_per_perturbation, cost_per_cell, cells_only)
    if cells is None:
        if money is None or cost_per_cell is None or cost_per_cell <= 0:
            raise typer.BadParameter("--money needs a positive --cost-per-cell")
        cells = int(money // cost_per_cell)
        unit = "cells" if ratio == 0 else "cell-equivalents"
        typer.echo(f"budget: {money:,.0f} / {cost_per_cell:g} per cell = {cells:,} {unit}")
    if cells_only:
        typer.echo(f"NOTE: {planning.CELLS_ONLY_WARNING}")
    else:
        typer.echo(
            f"cost model: C = K * (c_pert + m * c_cell), a perturbation priced at "
            f"{ratio:,.4g} cells"
            + (
                f" ({cost_per_perturbation:,.4g} / {cost_per_cell:,.4g})"
                if cost_per_perturbation is not None
                else ""
            )
            + f". Budget {cells:,} cell-equivalents."
        )
    if power_effect_size is not None and pilot_data is None:
        raise typer.BadParameter(
            "--power-effect-size needs --pilot: converting a fold change into a detectable "
            "shift needs the within-perturbation spread of your own data, and there is no "
            "universal value for it."
        )
    try:
        plans = planning.allocations(
            cells,
            icc_by_label,
            min_cells,
            max_perturbations,
            max_cells_per_perturbation,
            cost_ratio=ratio,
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
    depths = {item.cells_per_perturbation for item in plans}
    if len(depths) == 1:
        typer.echo(
            f"\nThe allocation is the same at all three ICCs: with a perturbation priced at "
            f"zero, n_eff falls monotonically with depth at a fixed budget, so the optimum "
            f"sits at {middle.binding_constraint}. What the ICC changes is the n_eff it "
            f"reaches ({plans[0].n_eff:,.0f} to {plans[-1].n_eff:,.0f}, a factor of "
            f"{plans[0].n_eff / plans[-1].n_eff:,.1f}) and the ceiling above it."
        )
    else:
        deep, shallow = max(depths), min(depths)
        typer.echo(
            f"\nThe recommendation itself moves with ICC: {shallow:,} to {deep:,} cells per "
            f"perturbation, a spread of {deep / shallow:,.1f}x. ICC enters m* directly "
            f"(m* = sqrt(r*(1-ICC)/ICC)), so a plan quoted from one percentile hides that "
            f"spread. The optimum here sits at {middle.binding_constraint}."
        )
    if middle.cells_unspent:
        typer.echo(
            f"{middle.cells_unspent:,.0f} cell-equivalents of the budget are left over "
            f"(the design costs {middle.cost_used:,.0f} of {cells:,})."
        )
    if any(item.degenerate for item in plans):
        typer.echo(
            "At ICC = 0 the design effect is 1: cells are independent, n_eff is just the "
            "cells spent, and that row is the no-clustering limit rather than a recommendation."
        )

    if len(depths) > 1:
        regret = planning.regret_table(
            cells,
            icc_by_label,
            min_cells,
            max_perturbations,
            max_cells_per_perturbation,
            cost_ratio=ratio,
        )
        typer.echo(
            "\nSo which percentile do you follow? What each choice realises if another ICC "
            "is the truth, as a percentage of what the planner would have advised had it "
            "known:\n"
        )
        header = " | ".join(f"true {label}" for label in regret.labels)
        typer.echo(f"| you choose | {header} | worst case |")
        typer.echo("|---" * (len(regret.labels) + 2) + "|")
        for chosen in regret.labels:
            cells_each = regret.depth[chosen]
            row = " | ".join(f"{regret.percent[chosen][t]:.1f}%" for t in regret.labels)
            star = " **(minimax)**" if chosen == regret.minimax else ""
            typer.echo(
                f"| {chosen} (m = {cells_each:,}){star} | {row} | {regret.worst[chosen]:.1f}% |"
            )
        typer.echo(
            f"\nFollow **{regret.minimax}**: its worst case is "
            f"{regret.worst[regret.minimax]:.1f}%, against "
            + " and ".join(f"{regret.worst[c]:.1f}%" for c in regret.labels if c != regret.minimax)
            + ". That is the minimax choice, so following the median stops being a "
            "convention and becomes a decision with a number behind it."
        )

    proposal = None
    if (proposed_perturbations is None) != (proposed_cells is None):
        raise typer.BadParameter("--proposed-perturbations and --proposed-cells go together")
    if proposed_perturbations is not None:
        theirs = planning.proposed(
            proposed_perturbations, proposed_cells, icc_by_label, cost_ratio=ratio
        )
        proposal = theirs[len(theirs) // 2]
        typer.echo(
            f"\nYour design: {proposed_perturbations:,} x {proposed_cells:,} = "
            f"{proposal.cells_used:,} cells, costing {proposal.cost_used:,.0f} "
            f"cell-equivalents. n_eff {theirs[0].n_eff:,.0f} to {theirs[-1].n_eff:,.0f} "
            f"across the ICC range ({proposal.n_eff:,.0f} at the median), "
            f"{proposal.fraction_of_ceiling:.0%} of its own K/ICC ceiling."
        )
        # Compare at equal *cost*, which is the comparison a lab actually faces.
        try:
            same_money = planning.optimal_allocation(
                int(proposal.cost_used),
                middle.icc,
                min_cells,
                max_perturbations,
                max_cells_per_perturbation,
                label=middle.label,
                cost_ratio=ratio,
            )
        except planning.BudgetTooSmall:
            same_money = None
        if same_money is not None:
            gain = same_money.n_eff / proposal.n_eff - 1
            typer.echo(
                f"For the same {proposal.cost_used:,.0f} cell-equivalents, the cost-aware "
                f"optimum is {same_money.n_perturbations:,} x "
                f"{same_money.cells_per_perturbation:,} = n_eff {same_money.n_eff:,.0f} at "
                f"the median ICC, a gain of {gain:+.1%}."
            )
            if ratio == 0:
                typer.echo(
                    "That gain is measured with a perturbation priced at zero, so it is an "
                    "upper bound and not a realistic one. How much you actually gain depends "
                    "on what a perturbation costs you; give --cost-ratio to find out."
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

    typer.echo(f"\nModel: {planning.MODEL}\nOptimum: {planning.OPTIMUM}")
    typer.echo(f"Limits: {planning.LIMITS}")
    typer.echo(
        "This allocation maximises effective sample size under that model. It is not "
        "optimal for model performance, which is a different claim."
    )

    if plot is not None:
        plot.parent.mkdir(parents=True, exist_ok=True)
        planning.saturation_figure(
            plans, cells, min_cells, plot, icc_source, proposal, cost_ratio=ratio
        )
        typer.echo(f"wrote {plot}")
    if export_methods:
        typer.echo("\n--- methods paragraph ---")
        typer.echo(
            _methods_paragraph(
                plans,
                cells,
                min_cells,
                icc_source,
                proposal,
                ratio,
                cost_per_perturbation,
                cost_per_cell,
            )
        )


def _methods_paragraph(
    plans,
    cells: int,
    min_cells: int,
    icc_source: str,
    proposal,
    cost_ratio: float = 0.0,
    cost_per_perturbation: float | None = None,
    cost_per_cell: float | None = None,
) -> str:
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
    if cost_ratio == 0:
        cost = (
            "The budget was treated as a cell count alone, C = K*m, which prices a "
            "perturbation at zero; under that model the optimum is the depth floor by "
            "construction, so the allocation below is a floor-driven answer and not a "
            "cost optimum. "
        )
    else:
        prices = (
            f"from a cost of {cost_per_perturbation:,.4g} per perturbation and "
            f"{cost_per_cell:,.4g} per cell"
            if cost_per_perturbation is not None and cost_per_cell
            else "supplied directly as a cost ratio"
        )
        cost = (
            f"The budget was treated as a cost, C = K*(c_pert + m*c_cell), where c_pert is "
            f"what bringing one perturbation into the screen costs (guide synthesis, cloning, "
            f"library QC, a well) and c_cell is what one cell costs (capture, library, "
            f"sequencing). One perturbation was priced at {cost_ratio:,.4g} cells ({prices}). "
            f"Under that constraint, maximising n_eff is equivalent to minimising the "
            f"variance of a mean, and the optimum number of cells per perturbation is "
            f"m* = sqrt((c_pert/c_cell) * (1-ICC)/ICC) = "
            f"{middle.unconstrained_optimal_depth:,.1f}, "
            f"after Moerbeek, Van Breukelen, Berger & Ausems (2003), Understanding Statistics "
            f"2(3), 151-175, Equation 9 (the result goes back to Raudenbush 1997). The budget "
            f"does not enter m*; it sets only how many perturbations are affordable at that "
            f"depth. Related prior art in single-cell design is scPower (Schmid et al., Nature "
            f"Communications 12, 6625, 2021), which optimises samples, cells per sample and "
            f"reads per cell for differential expression and eQTL but does not cover CRISPR "
            f"perturbation screens. "
        )
    return (
        cost + f"Cells were allocated to maximise effective sample size under the Kish (1965) "
        f"design effect, n_eff = K*m / (1 + (m-1)*ICC), for K perturbations at m cells each. "
        f"The intraclass correlation was estimated from {icc_source}, giving a median of "
        f"{middle.icc:.4g} (25th to 75th percentile across genes {plans[0].icc:.4g} to "
        f"{plans[-1].icc:.4g}); it was measured on that pilot rather than taken from a "
        f"literature prior. At a budget of {cells:,} cell-equivalents and a floor of "
        f"{min_cells:,} cells per perturbation, the n_eff-maximising design is "
        f"{middle.n_perturbations:,} perturbations at {middle.cells_per_perturbation:,} cells "
        f"each, giving n_eff {middle.n_eff:,.0f} at the median ICC and {plans[0].n_eff:,.0f} "
        f"to {plans[-1].n_eff:,.0f} across that percentile range; the choice was set by "
        f"{middle.binding_constraint}. Effective sample size is "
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
