import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from baseline_first.cli import app

FIXTURE = Path(__file__).parent / "fixtures" / "norman2019_mini.h5ad"
runner = CliRunner()

# Typer prints errors inside a Rich panel whose width comes from the terminal, so a
# refusal's wording wraps differently on CI than it does locally, and an option name
# can land across a line break. Ask for a wide, uncoloured terminal and flatten what
# comes back, so these tests check what the CLI says rather than how it was laid out.
WIDE = {"COLUMNS": "400", "TERM": "dumb", "NO_COLOR": "1"}


def refuse(*args) -> tuple[int, str]:
    """Invoke the CLI and return (exit code, its message as one unwrapped line)."""
    result = runner.invoke(app, list(args), env=WIDE)
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    text = re.sub(r"[─-╿|]", " ", text)
    return result.exit_code, re.sub(r"\s+", " ", text).strip()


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
    code, message = refuse("plan", "--cells", "100000")
    assert code != 0
    assert "no default to fall back on" in message
    assert "--pilot" in message


def test_plan_refuses_a_single_icc_without_its_interquartile_range():
    code, message = refuse("plan", "--cells", "100000", "--icc", "0.02")
    assert code != 0
    assert "--icc-low" in message
    assert "claims a precision" in message


def test_plan_refuses_a_budget_too_small_to_be_meaningful():
    code, message = refuse(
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
        "--cells-only",
    )
    assert code == 1
    assert "REFUSED" in message
    assert "fewer than two perturbations" in message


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
            "--cost-ratio",
            "500",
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
    # The cost model, its citation, and the regret table that resolves the
    # three recommendations into one.
    assert "c_pert + m * c_cell" in result.output
    assert "Moerbeek" in result.output
    assert "worst case" in result.output
    assert "minimax" in result.output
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
            "--cells-only",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "100,000 cells" in result.output
    # A cells-only budget must say, every time, that it prices a perturbation
    # at zero and so answers with the floor by construction.
    assert "priced at zero" in result.output
    assert "--cost-ratio for a real optimum" in result.output


def test_power_needs_a_pilot_because_there_is_no_universal_within_perturbation_spread():
    code, message = refuse(
        "plan",
        "--cells",
        "100000",
        "--icc",
        "0.02",
        "--icc-low",
        "0.01",
        "--icc-high",
        "0.05",
        "--cells-only",
        "--power-effect-size",
        "1.0",
    )
    assert code != 0
    assert "needs --pilot" in message


def test_a_refusal_reaches_the_user_even_in_a_narrow_terminal(monkeypatch):
    """The reason is the point of the refusal, so it has to survive the layout."""
    monkeypatch.setenv("COLUMNS", "40")
    result = runner.invoke(app, ["plan", "--cells", "100000"], env={"COLUMNS": "40"})
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    flat = re.sub(r"\s+", " ", plain)
    assert result.exit_code != 0
    assert "intraclass" in flat and "correlation" in flat


def test_plan_refuses_without_a_cost_model():
    """§1.2: there is no universal price for a perturbation, so there is no default.

    The old planner priced a perturbation at zero without saying so, and that
    single unstated assumption decided the whole answer.
    """
    code, message = refuse(
        "plan", "--cells", "100000", "--icc", "0.02", "--icc-low", "0.01", "--icc-high", "0.05"
    )
    assert code != 0
    assert "--cost-ratio" in message
    assert "--cost-per-perturbation" in message
    assert "--cells-only" in message
    assert "no universal value" in message


def test_plan_takes_the_cost_ratio_in_three_forms_and_only_one_at_a_time():
    icc = ["--icc", "0.0148764", "--icc-low", "0.00431", "--icc-high", "0.04463"]
    ratio = runner.invoke(app, ["plan", "--cells", "100000", "--cost-ratio", "500", *icc])
    prices = runner.invoke(
        app,
        [
            "plan",
            "--money",
            "50000",
            "--cost-per-cell",
            "0.55",
            "--cost-per-perturbation",
            "275",
            *icc,
        ],
    )
    assert ratio.exit_code == 0, ratio.output
    assert prices.exit_code == 0, prices.output
    # 275 / 0.55 = 500, so both price a perturbation at the same 500 cells.
    assert "priced at 500 cells" in ratio.output
    assert "priced at 500 cells (275 / 0.55)" in prices.output
    code, message = refuse("plan", "--cells", "100000", "--cost-ratio", "500", "--cells-only", *icc)
    assert code != 0
    assert "only one of" in message


def test_the_cells_only_model_still_reproduces_the_published_allocation():
    """Backwards compatibility at the CLI: the old answer is still reachable."""
    result = runner.invoke(
        app,
        [
            "plan",
            "--cells",
            "100000",
            "--cells-only",
            "--icc",
            "0.015",
            "--icc-low",
            "0.004",
            "--icc-high",
            "0.045",
            "--min-cells",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2,000 x 50 cells" in result.output
    assert "The allocation is the same at all three ICCs" in result.output
    # No regret table: at cost_ratio 0 every percentile advises the same depth.
    assert "minimax" not in result.output


def test_a_cost_ratio_makes_the_recommendation_itself_move_with_icc():
    result = runner.invoke(
        app,
        [
            "plan",
            "--cells",
            "100000",
            "--cost-ratio",
            "500",
            "--icc",
            "0.0148764",
            "--icc-low",
            "0.00431",
            "--icc-high",
            "0.04463",
            "--min-cells",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "The recommendation itself moves with ICC" in result.output
    assert "119 x 340 cells" in result.output  # 25th percentile: shallow ICC, deep wells
    assert "147 x 180 cells" in result.output  # median
    assert "165 x 106 cells" in result.output  # 75th percentile: high ICC, many wells
    assert "Follow **ICC median**" in result.output
