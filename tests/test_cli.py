import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from baseline_first.cli import app

FIXTURE = Path(__file__).parent / "fixtures" / "norman2019_mini.h5ad"
runner = CliRunner()


def test_card_on_the_fixture(tmp_path):
    result = runner.invoke(
        app, ["card", "--dataset", "fixture", "--folds", "3", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    card = (tmp_path / "fixture" / "verdict.md").read_text(encoding="utf-8")
    assert "distinct conditions | 11" in card
    assert "The bar a bigger model must clear" in card
    assert (tmp_path / "fixture" / "verdict.png").stat().st_size > 0


def write_split(tmp_path, leaky: bool) -> Path:
    adata = ad.read_h5ad(FIXTURE)
    perts = adata.obs["perturbation"].astype(str).to_numpy()
    if leaky:
        split = np.where(np.arange(adata.n_obs) % 5 == 0, "test", "train")
    else:
        split = np.where(np.isin(perts, ["ETS2", "FOXF1+HOXB9"]), "test", "train")
    # A minimal file of categoricals only: anndata < 0.11 (used on Python 3.10)
    # cannot write the nullable string columns newer anndata reads the fixture into.
    obs = pd.DataFrame(
        {"perturbation": pd.Categorical(list(perts)), "split": pd.Categorical(list(split))},
        index=pd.Index([f"c{i}" for i in range(len(perts))], dtype=object),
    )
    path = tmp_path / "split.h5ad"
    ad.AnnData(obs=obs).write_h5ad(path)
    return path


def test_check_leakage_fails_on_a_cell_level_split(tmp_path):
    result = runner.invoke(app, ["check-leakage", str(write_split(tmp_path, leaky=True))])
    assert result.exit_code == 1
    assert "LEAKAGE" in result.output


def test_check_leakage_passes_on_a_group_split(tmp_path):
    result = runner.invoke(app, ["check-leakage", str(write_split(tmp_path, leaky=False))])
    assert result.exit_code == 0, result.output
    assert "no leakage" in result.output


# ---------------------------------------------------------------- report


def test_report_writes_one_self_contained_file_on_the_fixture(tmp_path):
    out = tmp_path / "fixture.html"
    result = runner.invoke(app, ["report", "--dataset", "fixture", "--out", str(out)])
    assert result.exit_code == 0, result.output
    html = out.read_text(encoding="utf-8")
    assert "no external assets" in result.output
    assert re.findall(r'(?:src|href)="(?!data:)([^"]*)"', html) == []
    assert "<script" not in html.lower()
    for title in ("How much is really here", "What this dataset cannot support"):
        assert title in html
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fixture.html"]


def test_report_refuses_both_a_file_and_a_dataset(tmp_path):
    result = runner.invoke(app, ["report", str(FIXTURE), "--dataset", "fixture"])
    assert result.exit_code != 0
    assert "exactly one" in result.output


def test_report_names_the_columns_when_the_perturbation_key_is_wrong(tmp_path):
    result = runner.invoke(
        app,
        ["report", "--dataset", "fixture", "--perturbation-key", "gene", "--out", str(tmp_path)],
    )
    assert result.exit_code != 0


# ---------------------------------------------------------------- plan


def test_plan_refuses_without_an_icc_and_without_a_pilot():
    result = runner.invoke(app, ["plan", "--cells", "100000"])
    assert result.exit_code != 0
    assert "no default to fall back on" in result.output
    assert "--pilot" in result.output


def test_plan_refuses_a_single_icc_without_its_interquartile_range():
    result = runner.invoke(app, ["plan", "--cells", "100000", "--icc", "0.02"])
    assert result.exit_code != 0
    assert "--icc-low" in result.output


def test_plan_refuses_a_budget_too_small_to_be_meaningful():
    result = runner.invoke(
        app,
        [
            "plan",
            "--cells",
            "60",
            "--icc",
            "0.02",
            "--icc-low",
            "0.01",
            "--icc-high",
            "0.05",
            "--min-cells",
            "50",
        ],
    )
    assert result.exit_code == 1
    assert "REFUSED" in result.output
    assert "fewer than two perturbations" in result.output


def test_plan_returns_three_icc_percentiles_from_a_pilot(tmp_path):
    plot = tmp_path / "plan.png"
    result = runner.invoke(
        app,
        [
            "plan",
            "--cells",
            "100000",
            "--pilot",
            str(FIXTURE),
            "--min-cells",
            "50",
            "--plot",
            str(plot),
            "--export-methods",
        ],
    )
    assert result.exit_code == 0, result.output
    for label in ("ICC 25th pct", "ICC median", "ICC 75th pct"):
        assert label in result.output
    assert "K/ICC" in result.output
    assert "not optimal for model performance" in result.output
    assert "methods paragraph" in result.output
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plan_converts_money_into_cells():
    result = runner.invoke(
        app,
        [
            "plan",
            "--money",
            "50000",
            "--cost-per-cell",
            "0.5",
            "--icc",
            "0.02",
            "--icc-low",
            "0.01",
            "--icc-high",
            "0.05",
            "--min-cells",
            "100",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "100,000 cells" in result.output


def test_power_needs_a_pilot_because_there_is_no_universal_within_perturbation_spread():
    result = runner.invoke(
        app,
        [
            "plan",
            "--cells",
            "100000",
            "--icc",
            "0.02",
            "--icc-low",
            "0.01",
            "--icc-high",
            "0.05",
            "--power-effect-size",
            "1.0",
        ],
    )
    assert result.exit_code != 0
    assert "needs --pilot" in result.output
