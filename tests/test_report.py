"""The qualification report: verdicts, the QC roll-up, and self-containment."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from baseline_first.qc import collect_qc, describe_matrix, uns_provenance
from baseline_first.report import (
    CAUTION,
    PASS,
    STOP,
    build_report,
    render_html,
    summarise_verdicts,
    write_report,
)

CONTROL = "control"
FIXTURE = Path(__file__).parent / "fixtures" / "norman2019_mini.h5ad"


def synthetic(n_perturbations=40, cells=30, n_genes=60, effect=1.5, seed=0, split=None, **obs):
    """A small Perturb-seq-shaped AnnData with a real between-perturbation signal."""
    rng = np.random.default_rng(seed)
    names = [CONTROL] + [f"G{i}" for i in range(n_perturbations)]
    means = rng.normal(scale=effect, size=(len(names), n_genes))
    means[0] = 0.0
    groups = np.repeat(np.arange(len(names)), cells)
    X = np.clip(means[groups] + rng.normal(size=(len(groups), n_genes)), 0, None)
    frame = {"perturbation": pd.Categorical([names[g] for g in groups])}
    if split is not None:
        frame["split"] = pd.Categorical(split(np.array([names[g] for g in groups])))
    for key, value in obs.items():
        frame[key] = value(len(groups), rng) if callable(value) else value
    obs_frame = pd.DataFrame(frame, index=pd.Index([f"c{i}" for i in range(len(groups))]))
    return ad.AnnData(X=X.astype(np.float32), obs=obs_frame)


def build(adata, **kwargs):
    return build_report(
        adata, dataset="synthetic", source="generated in the test suite", command="pytest", **kwargs
    )


def levels(report):
    return {section.title: section.verdict.level for section in report.sections}


def find(report, fragment):
    return next(s for s in report.sections if fragment in s.title)


# ---------------------------------------------------------------- the whole report


def test_every_section_ends_in_a_verdict():
    report = build(synthetic(), folds=3)
    assert len(report.sections) == 6
    for section in report.sections:
        assert section.verdict.level in {PASS, CAUTION, STOP}
        assert section.verdict.reason.strip(), f"{section.title} has a level but no reason"


def test_the_overall_verdict_is_the_worst_section_and_names_the_sections_that_set_it():
    report = build(synthetic(n_perturbations=8), folds=3)
    assert report.overall.level == STOP
    worst = [s.title for s in report.sections if s.verdict.level == STOP]
    assert report.overall_reasons
    for title in worst:
        if title != "What this dataset cannot support":
            assert any(reason.startswith(title) for reason in report.overall_reasons)


def test_the_html_is_self_contained_and_offline():
    html = render_html(build(synthetic(), folds=3))
    assert html.startswith("<!doctype html>")
    external = re.findall(r'(?:src|href)="(?!data:)([^"]*)"', html)
    assert external == [], external
    assert "<script" not in html.lower()
    assert "data:image/png;base64," in html  # the figure travels inside the file


def test_write_report_makes_one_file(tmp_path):
    path = write_report(build(synthetic(), folds=3), tmp_path / "deep" / "r.html")
    assert path.exists() and path.stat().st_size > 20_000
    assert sorted(p.name for p in path.parent.iterdir()) == ["r.html"]


def test_the_terminal_summary_lists_every_section_and_the_overall():
    report = build(synthetic(), folds=3)
    lines = summarise_verdicts(report).splitlines()
    assert len(lines) == len(report.sections) + 1
    assert lines[-1].strip().startswith(report.overall.level.upper())


def test_a_missing_perturbation_column_names_the_columns_that_are_there():
    adata = synthetic()
    adata.obs = adata.obs.rename(columns={"perturbation": "target_gene"})
    with pytest.raises(KeyError, match="target_gene"):
        build(adata, folds=3)


# ---------------------------------------------------------------- how much is here


def test_too_few_perturbations_stops():
    report = build(synthetic(n_perturbations=8), folds=3)
    section = find(report, "How much is really here")
    assert section.verdict.level == STOP
    assert "below this tool's floor" in section.verdict.reason


def test_thin_perturbations_are_called_out_by_their_cell_count():
    report = build(synthetic(n_perturbations=40, cells=6), folds=3)
    reason = find(report, "How much is really here").verdict.reason
    assert "6 cells" in reason


def test_a_healthy_dataset_passes_the_size_check():
    report = build(synthetic(n_perturbations=150, cells=60), folds=3)
    assert find(report, "How much is really here").verdict.level == PASS


# ---------------------------------------------------------------- supplied splits


def test_a_cell_level_split_is_reported_as_leakage_and_stops():
    def by_cell(perturbations):
        return np.where(np.arange(len(perturbations)) % 4 == 0, "test", "train")

    report = build(synthetic(split=by_cell), folds=3)
    section = find(report, "Can a supplied split")
    assert section.verdict.level == STOP
    assert "both sides" in section.verdict.reason


def test_a_perturbation_level_split_passes():
    def by_perturbation(perturbations):
        held = {f"G{i}" for i in range(10)}
        return np.where(np.isin(perturbations, list(held)), "test", "train")

    report = build(synthetic(split=by_perturbation), folds=3)
    assert find(report, "Can a supplied split").verdict.level == PASS


def test_no_split_column_is_a_caution_not_a_pass():
    section = find(build(synthetic(), folds=3), "Can a supplied split")
    assert section.verdict.level == CAUTION
    assert "No split is recorded" in section.verdict.reason


def test_a_group_shared_across_both_sides_is_a_design_note_not_leakage():
    def by_perturbation(perturbations):
        held = {f"G{i}" for i in range(10)}
        return np.where(np.isin(perturbations, list(held)), "test", "train")

    adata = synthetic(split=by_perturbation, batch="run1")
    section = find(build(adata, folds=3), "Can a supplied split")
    assert section.verdict.level == PASS
    assert any("design question rather than leakage" in block for block in section.blocks)


# ---------------------------------------------------------------- baselines and the bar


def test_baselines_are_skipped_with_a_reason_when_there_are_no_controls():
    adata = synthetic()
    adata = adata[adata.obs["perturbation"] != CONTROL].copy()
    report = build(adata, folds=3)
    titles = [s.title for s in report.sections]
    assert "The bar a bigger model must clear" not in titles
    assert "Without control cells" in find(report, "trivial baselines").verdict.reason


def test_a_bar_above_the_replicate_ceiling_is_reported_as_unreachable_not_as_negative():
    """On the bundled fixture the baseline's interval runs past the replicate ceiling.

    The headroom to that ceiling is then negative, and a percentage of a distance that
    has already been overshot means nothing: say the interval is wider than the whole
    distance instead.
    """
    report = build(ad.read_h5ad(FIXTURE), folds=3)
    for title in ("trivial baselines", "The bar a bigger model"):
        reason = find(report, title).verdict.reason
        assert "%" not in reason, reason
        assert "ceiling of 1.00" in reason


def test_the_bar_is_the_upper_end_of_the_best_baselines_interval():
    report = build(synthetic(n_perturbations=60, cells=40), folds=3)
    section = find(report, "The bar a bigger model")
    assert "above" in "".join(section.blocks)
    assert "upper" in "".join(section.blocks)


# ---------------------------------------------------------------- cannot support


def test_what_the_dataset_cannot_support_is_about_the_data_not_the_people():
    report = build(synthetic(n_perturbations=8), folds=3)
    assert report.cannot_support
    banned = ("you should", "they should", "sloppy", "badly", "poorly designed", "mistake")
    joined = " ".join(report.cannot_support).lower()
    assert not any(word in joined for word in banned), joined
    assert any("40 perturbations" not in line for line in report.cannot_support)


def test_a_single_context_dataset_says_transfer_cannot_be_measured():
    adata = synthetic(cell_line="K562")
    lines = build(adata, folds=3).cannot_support
    assert any("K562" in line and "cannot be measured" in line for line in lines)


# ---------------------------------------------------------------- the QC roll-up


def test_qc_fields_present_are_summarised_and_absent_ones_are_named():
    adata = synthetic(
        total_counts=lambda n, rng: rng.integers(1000, 5000, n).astype(float),
        pct_counts_mt=lambda n, rng: rng.uniform(0, 10, n),
        predicted_doublet=lambda n, rng: rng.random(n) < 0.05,
    )
    found, missing = collect_qc(adata)
    labels = {field.label: field for field in found}
    assert set(labels) == {"counts per cell", "mitochondrial fraction", "doublet call or score"}
    assert "median" in labels["counts per cell"].summary
    assert "True" in labels["predicted_doublet" and "doublet call or score"].summary
    assert "batch or sample of origin" in missing
    assert "guide identity" in missing


def test_the_report_names_the_qc_fields_the_file_does_not_carry():
    section = find(build(synthetic(), folds=3), "What the file already records")
    assert section.verdict.level == CAUTION
    assert "mitochondrial fraction" in "".join(section.blocks)


def test_a_file_with_the_core_qc_fields_passes():
    adata = synthetic(
        total_counts=lambda n, rng: rng.integers(1000, 5000, n).astype(float),
        n_genes_by_counts=lambda n, rng: rng.integers(500, 2500, n).astype(float),
        pct_counts_mt=lambda n, rng: rng.uniform(0, 10, n),
    )
    assert find(build(adata, folds=3), "What the file already records").verdict.level == PASS


def test_describe_matrix_tells_counts_from_normalised_values():
    counts = ad.AnnData(X=np.random.default_rng(0).integers(0, 50, (20, 8)).astype(np.float32))
    note, integral = describe_matrix(counts)
    assert integral and "integer counts" in note
    logged = ad.AnnData(X=np.log1p(counts.X))
    note, integral = describe_matrix(logged)
    assert not integral and "already normalised" in note


def test_uns_provenance_reports_what_the_file_records():
    adata = synthetic()
    adata.uns["baseline_first"] = {"dataset": "synthetic", "md5": "abc"}
    adata.uns["other_tool"] = {"x": 1}
    lines = uns_provenance(adata)
    assert "dataset: synthetic" in lines
    assert any("other_tool" in line for line in lines)
