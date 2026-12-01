"""`baseline-first report`: the qualification report you send back with the data.

The first thing to run on a perturbation dataset, before any analysis. It
answers one question — *can this dataset support the thing someone is asking me
to do with it?* — in a single self-contained HTML file that can be forwarded to
whoever supplied the data.

Each section ends in a verdict: pass, caution or stop, with the reason that
produced it. The thresholds behind those verdicts are this tool's conventions,
not a community standard, so they are printed next to every verdict for the
reader to disagree with. The verdicts are about the data and never about the
people who produced it.

Sections: how much information is really here; what QC the file already
records; whether a supplied split can be trusted; what trivial baselines
already score under perturbation-held-out splits; the bar a bigger model must
clear; and what this dataset cannot support.
"""

from __future__ import annotations

import base64
import html
import io
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baseline_first import __version__
from baseline_first.data.schema import CONTROL
from baseline_first.effective_n import EffectiveN, effective_n
from baseline_first.qc import collect_qc, describe_matrix, uns_provenance
from baseline_first.splits import LeakageError, assert_no_leakage

PASS, CAUTION, STOP = "pass", "caution", "stop"
_ORDER = {PASS: 0, CAUTION: 1, STOP: 2}

LEVEL_MEANING = {
    PASS: "nothing in this section blocks modelling work on this dataset",
    CAUTION: "usable, but it limits what can be claimed; read the reason",
    STOP: "this will not support the analysis as stated; read the reason",
}

# This tool's conventions, printed with every verdict that uses them.
MIN_PERTURBATIONS_STOP = 20
MIN_PERTURBATIONS_CAUTION = 100
MIN_CELLS_PER_PERTURBATION_STOP = 10
MIN_CELLS_PER_PERTURBATION_CAUTION = 50
HEADROOM_STOP = 0.10
HEADROOM_CAUTION = 0.30

THRESHOLDS = (
    f"Conventions used below, which are this tool's and not a standard: fewer than "
    f"{MIN_PERTURBATIONS_STOP} distinct perturbations stops, fewer than "
    f"{MIN_PERTURBATIONS_CAUTION} cautions; fewer than {MIN_CELLS_PER_PERTURBATION_STOP} "
    f"cells in a perturbation stops, fewer than {MIN_CELLS_PER_PERTURBATION_CAUTION} "
    f"cautions; less than {HEADROOM_STOP:.0%} of the distance between a trivial baseline "
    f"and a repeat of the experiment left unclaimed stops, less than "
    f"{HEADROOM_CAUTION:.0%} cautions. Any leakage found in a supplied split stops."
)

SPLIT_COLUMNS = ("split", "fold", "set", "subset", "partition", "train_test", "is_train", "group")
GROUPISH_COLUMNS = (
    "cell_line",
    "batch",
    "sample",
    "donor",
    "donor_id",
    "gem_group",
    "guide_identity",
    "guide_id",
    "lane",
)


@dataclass(frozen=True)
class Verdict:
    level: str
    reason: str


@dataclass
class Section:
    title: str
    blocks: list[str] = field(default_factory=list)
    verdict: Verdict = Verdict(PASS, "")


@dataclass
class Report:
    title: str
    meta: dict[str, str]
    sections: list[Section]
    overall: Verdict
    cannot_support: list[str]
    overall_reasons: list[str] = field(default_factory=list)


def worst(*verdicts: Verdict) -> Verdict:
    """The most serious of several verdicts, keeping every reason."""
    level = max((v.level for v in verdicts), key=lambda name: _ORDER[name])
    reasons = [v.reason for v in verdicts if v.reason]
    return Verdict(level, " ".join(reasons))


def overall_level(sections: list[Section]) -> str:
    """The most serious level any section reached."""
    return max((s.verdict.level for s in sections), key=lambda name: _ORDER[name])


def driving_sections(sections: list[Section]) -> list[Section]:
    """The sections whose verdict is the overall one: the reasons it is what it is."""
    level = overall_level(sections)
    return [s for s in sections if s.verdict.level == level]


# --------------------------------------------------------------------------- HTML


def _esc(text) -> str:
    return html.escape(str(text))


def p(text: str) -> str:
    return f"<p>{text}</p>"


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def table(headers, rows) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def embedded_png(draw) -> str:
    """Run `draw(buffer)` and return an <img> whose source is inline base64 PNG.

    Nothing in the report is fetched from anywhere: the file has to work in an
    inbox, offline, years from now.
    """
    buffer = io.BytesIO()
    draw(buffer)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="figure" src="data:image/png;base64,{encoded}">'


STYLE = """
:root { --pass:#2F7D32; --caution:#B8860B; --stop:#B3261E; --ink:#1A1A1A; --rule:#DDD; }
* { box-sizing: border-box; }
body { margin: 0 auto; padding: 32px 20px 64px; max-width: 820px; color: var(--ink);
  background: #FFF; font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, sans-serif; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 36px 0 8px; padding-top: 14px; border-top: 1px solid var(--rule); }
p, li { margin: 8px 0; }
small, .meta { color: #555; font-size: 12.5px; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13.5px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--rule); }
th { background: #F6F6F6; font-weight: 600; }
td:first-child { white-space: nowrap; }
img { max-width: 100%; height: auto; margin: 12px 0; }
code { background: #F4F4F4; padding: 1px 4px; border-radius: 3px; font-size: 12.5px; }
.verdict { margin: 14px 0 4px; padding: 10px 12px; border-left: 4px solid var(--rule);
  background: #FAFAFA; font-size: 14px; }
.verdict.pass { border-color: var(--pass); }
.verdict.caution { border-color: var(--caution); }
.verdict.stop { border-color: var(--stop); }
.pill { display: inline-block; padding: 1px 8px; border-radius: 10px; color: #FFF;
  font-size: 11.5px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
.pill.pass { background: var(--pass); }
.pill.caution { background: var(--caution); }
.pill.stop { background: var(--stop); }
.banner { margin: 16px 0; padding: 14px 16px; border: 1px solid var(--rule); border-radius: 6px; }
.footer { margin-top: 40px; border-top: 1px solid var(--rule); padding-top: 12px; }
@media print { body { padding: 0; } h2 { page-break-after: avoid; } }
"""


def _verdict_html(verdict: Verdict) -> str:
    return (
        f'<div class="verdict {verdict.level}"><span class="pill {verdict.level}">'
        f"{verdict.level}</span> {_esc(verdict.reason)}</div>"
    )


def render_html(report: Report) -> str:
    """The whole report as one self-contained HTML document."""
    meta = "<br>".join(f"{_esc(k)}: {_esc(v)}" for k, v in report.meta.items())
    legend = ul(
        f"<strong>{level}</strong> — {_esc(meaning)}" for level, meaning in LEVEL_MEANING.items()
    )
    body = [
        f"<h1>{_esc(report.title)}</h1>",
        f'<p class="meta">{meta}</p>',
        f'<div class="banner"><strong>Overall: '
        f'<span class="pill {report.overall.level}">{report.overall.level}</span></strong>'
        f'<p class="meta">Set by the section{"" if len(report.overall_reasons) == 1 else "s"} '
        f"below. Each reason is about the data, not about the people who produced it.</p>"
        + ul(map(_esc, report.overall_reasons))
        + f'<p class="meta">What the three words mean:</p>{legend}'
        + f'<p class="meta">{_esc(THRESHOLDS)}</p></div>',
    ]
    for section in report.sections:
        body.append(f"<h2>{_esc(section.title)}</h2>")
        body.extend(section.blocks)
        body.append(_verdict_html(section.verdict))
    body.append(
        '<div class="footer"><p class="meta">Produced by baseline-first '
        f"{_esc(__version__)}. The effective-sample-size estimator, its assumptions and "
        "where it breaks: docs/effective-n-method.md in the baseline-first repository. "
        "Verdicts describe the dataset, not the work that produced it.</p></div>"
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(report.title)}</title><style>{STYLE}</style></head><body>"
        + "".join(body)
        + "</body></html>\n"
    )


# ----------------------------------------------------------------------- sections


def section_how_much(adata, n: EffectiveN, pert_key: str) -> Section:
    counts = adata.obs[pert_key].astype(str).value_counts()
    perturbed = counts.drop(index=CONTROL, errors="ignore")
    smallest = int(perturbed.min()) if len(perturbed) else 0
    median_cells = float(perturbed.median()) if len(perturbed) else 0.0
    rows = [
        ("cells", f"{adata.n_obs:,}"),
        ("genes", f"{adata.n_vars:,}"),
        (
            "distinct perturbations",
            f"{len(perturbed):,} (the cell count overstates them {n.inflation_conditions:,.0f}x)",
        ),
        ("cells per perturbation", f"median {median_cells:,.0f}, smallest {smallest:,}"),
        (
            "design-effect n_eff",
            f"{n.n_eff:,.0f} (median ICC {n.icc_median:.4g} "
            f"[IQR {n.icc_iqr[0]:.4g} to {n.icc_iqr[1]:.4g}]; "
            f"the cell count overstates it {n.inflation:,.1f}x)",
        ),
        ("control cells", f"{int(counts.get(CONTROL, 0)):,}"),
    ]
    blocks = [
        p(
            f"A model of perturbation effects learns from <strong>{len(perturbed):,}</strong> "
            f"examples here, not {adata.n_obs:,}. The design-effect estimate answers a "
            "different question — how many independent cells' worth of information the file "
            "holds for estimating gene means — and both are reported because neither is "
            "the whole answer."
        ),
        table(("", ""), rows),
    ]
    verdicts = []
    if len(perturbed) < MIN_PERTURBATIONS_STOP:
        verdicts.append(
            Verdict(
                STOP,
                f"{len(perturbed)} distinct perturbations is below this tool's floor of "
                f"{MIN_PERTURBATIONS_STOP}: held-out evaluation over perturbations cannot "
                "produce a usable interval, so a model trained here cannot be shown to work.",
            )
        )
    elif len(perturbed) < MIN_PERTURBATIONS_CAUTION:
        verdicts.append(
            Verdict(
                CAUTION,
                f"{len(perturbed)} distinct perturbations is few: intervals over "
                "perturbations will be wide, and small differences between methods will "
                "not be resolvable.",
            )
        )
    else:
        verdicts.append(
            Verdict(
                PASS,
                f"{len(perturbed):,} distinct perturbations supports held-out evaluation "
                "over perturbations.",
            )
        )
    if smallest < MIN_CELLS_PER_PERTURBATION_STOP:
        verdicts.append(
            Verdict(
                STOP,
                f"The smallest perturbation has {smallest} cells, below this tool's floor "
                f"of {MIN_CELLS_PER_PERTURBATION_STOP}: its mean profile is noise, and it "
                "cannot be split in half to measure the experiment's own repeatability.",
            )
        )
    elif median_cells < MIN_CELLS_PER_PERTURBATION_CAUTION:
        verdicts.append(
            Verdict(
                CAUTION,
                f"The median perturbation has {median_cells:,.0f} cells, so per-perturbation "
                "profiles carry substantial measurement noise.",
            )
        )
    return Section("How much is really here", blocks, worst(*verdicts))


def section_qc(adata) -> Section:
    found, missing = collect_qc(adata)
    note, integral = describe_matrix(adata)
    blocks = [
        p(
            "Nothing here is recomputed: these are the QC fields the file already carries, "
            "reported as they were written, plus the ones it does not carry."
        ),
        table(
            ("field", "column", "as recorded"),
            [(f.label, f.column, f.summary) for f in found],
        )
        if found
        else p("<em>No recognised per-cell QC column is present in <code>.obs</code>.</em>"),
        p(f"<strong>Expression matrix.</strong> {_esc(note)}."),
    ]
    if missing:
        blocks.append(
            p("<strong>Not recorded in this file:</strong> " + _esc(", ".join(missing)) + ".")
        )
    provenance = uns_provenance(adata)
    if provenance:
        blocks.append(
            p("<strong>What <code>.uns</code> records:</strong>") + ul(map(_esc, provenance))
        )
    core = {"counts per cell", "genes detected per cell", "mitochondrial fraction"}
    missing_core = sorted(core.intersection(missing))
    verdicts = []
    if missing_core:
        verdicts.append(
            Verdict(
                CAUTION,
                "The file does not record " + ", ".join(missing_core) + ", so whether these "
                "cells were filtered cannot be read from it; ask whoever produced the file.",
            )
        )
    else:
        verdicts.append(Verdict(PASS, "The core per-cell QC fields are present in the file."))
    if integral:
        verdicts.append(
            Verdict(
                CAUTION,
                "X holds raw integer counts. Every number in this report that assumes a "
                "variance-stabilised scale — the ICC, and so the design-effect n_eff — "
                "should be recomputed on log-normalised values before it is quoted.",
            )
        )
    return Section("What the file already records", blocks, worst(*verdicts))


def _split_columns(adata) -> list[str]:
    return [
        c
        for c in adata.obs.columns
        if c.lower() in SPLIT_COLUMNS and 2 <= adata.obs[c].astype(str).nunique() <= 10
    ]


def section_splits(adata, pert_key: str) -> Section:
    columns = _split_columns(adata)
    if not columns:
        return Section(
            "Can a supplied split be trusted",
            [
                p(
                    "No train/test column is present, so there is nothing to check. The "
                    "baseline scores below come from splits this report made itself, which "
                    "hold out whole perturbations. Columns inspected for a split: "
                    + _esc(", ".join(SPLIT_COLUMNS))
                    + "."
                )
            ],
            Verdict(
                CAUTION,
                "No split is recorded in this file, so any split used downstream is "
                "unchecked. Split by perturbation, never by cell, and re-run this check.",
            ),
        )
    blocks, failures = [], []
    for column in columns:
        values = sorted(adata.obs[column].astype(str).unique())
        rows = []
        for i, left in enumerate(values):
            for right in values[i + 1 :]:
                obs = adata.obs.astype({column: str})
                try:
                    assert_no_leakage(
                        obs[obs[column] == left], obs[obs[column] == right], [pert_key]
                    )
                    rows.append((f"{left} vs {right}", pert_key, "no shared value"))
                except LeakageError as err:
                    rows.append((f"{left} vs {right}", pert_key, str(err)))
                    failures.append(f"{column}: {left} vs {right}")
        shared = [
            c
            for c in GROUPISH_COLUMNS
            if c in adata.obs.columns
            and adata.obs.groupby(column, observed=True)[c].nunique().min() > 0
            and len(
                set.intersection(
                    *(
                        set(adata.obs.loc[adata.obs[column].astype(str) == v, c].astype(str))
                        for v in values
                    )
                )
            )
        ]
        blocks.append(p(f"<strong>Column <code>{_esc(column)}</code>:</strong>"))
        blocks.append(table(("sides", "key", "result"), rows))
        if shared:
            blocks.append(
                p(
                    "Shared across every side of this split, which is a design question "
                    "rather than leakage of the prediction target: " + _esc(", ".join(shared)) + "."
                )
            )
    if failures:
        verdict = Verdict(
            STOP,
            "The same perturbation appears on both sides of "
            + ", ".join(failures)
            + ". Scores computed on this split measure memorisation, not generalisation, so "
            "they cannot be used; split by perturbation instead.",
        )
    else:
        verdict = Verdict(
            PASS,
            "No perturbation appears on both sides of the supplied split, and no cell is "
            "repeated across it.",
        )
    return Section("Can a supplied split be trusted", blocks, verdict)


def section_baselines(summary: pd.DataFrame, split_description: str) -> Section:
    from baseline_first.evaluate import CEILING, FLOOR

    rows = summary[summary["subset"] == "all"]
    body = []
    for name, frame in rows.groupby("baseline", sort=False):
        mae = frame[frame["metric"] == "mae"].iloc[0]
        pearson = frame[frame["metric"] == "pearson_delta"].iloc[0]
        scaled = (
            "0 (the floor)"
            if name == FLOOR
            else "1 (the ceiling)"
            if name == CEILING
            else f"{mae['scaled']:.2f} [{mae['scaled_ci_low']:.2f}, {mae['scaled_ci_high']:.2f}]"
        )
        body.append(
            (
                name,
                f"{mae['mean']:.4f} [{mae['ci_low']:.4f}, {mae['ci_high']:.4f}]",
                f"{pearson['mean']:.3f} [{pearson['ci_low']:.3f}, {pearson['ci_high']:.3f}]",
                scaled,
                f"{int(mae['n_perturbations']):,}",
            )
        )
    blocks = [
        p(
            f"Split: {_esc(split_description)}. Intervals are 95% percentile bootstraps over "
            "perturbations, never over cells: cells within a perturbation are "
            "near-replicates, and resampling them would fake precision."
        ),
        table(
            ("method", "MAE [95% CI]", "Pearson delta [95% CI]", "scaled MAE [95% CI]", "n"),
            body,
        ),
        p(
            f"On the scaled axis, <code>{FLOOR}</code> — one average profile for every "
            f"perturbation — is 0, and <code>{CEILING}</code> — half of a perturbation's own "
            "cells predicting the other half — is 1. The second is what repeating the "
            "experiment would score, so it is the most any model can be asked for. MAE and "
            "Pearson delta are raw scores; only the scaled column is anchored."
        ),
    ]
    best = rows[(rows["metric"] == "mae") & (~rows["baseline"].isin([FLOOR, CEILING]))]
    if best.empty:
        return Section(
            "What trivial baselines already score",
            blocks,
            Verdict(
                CAUTION,
                "Only the floor and the ceiling were run, so there is no "
                "baseline score to compare a model against.",
            ),
        )
    top = best.loc[best["scaled"].idxmax()]
    headroom = 1 - float(top["scaled_ci_high"])
    if headroom < 0:
        verdict = Verdict(
            STOP,
            f"{top['baseline']} scores {top['scaled']:.2f}, but its interval reaches "
            f"{top['scaled_ci_high']:.2f} — past the repeat-of-the-experiment ceiling of 1.00. "
            "The spread over these perturbations is wider than the whole distance between a "
            "trivial baseline and repeating the experiment, so no score measured here "
            "separates a better model from noise.",
        )
    elif headroom < HEADROOM_STOP:
        verdict = Verdict(
            STOP,
            f"{top['baseline']} already reaches a scaled score of {top['scaled']:.2f} "
            f"(upper interval {top['scaled_ci_high']:.2f}), leaving {headroom:.0%} of the "
            "distance to a repeat of the experiment. There is no room here for a bigger "
            "model to demonstrate anything.",
        )
    elif headroom < HEADROOM_CAUTION:
        verdict = Verdict(
            CAUTION,
            f"{top['baseline']} reaches {top['scaled']:.2f} of the way to a repeat of the "
            f"experiment, so only {headroom:.0%} of that distance is left to win.",
        )
    else:
        verdict = Verdict(
            PASS,
            f"The best trivial baseline reaches {top['scaled']:.2f}, leaving {headroom:.0%} "
            "of the distance to a repeat of the experiment unclaimed.",
        )
    return Section("What trivial baselines already score", blocks, verdict)


def section_bar(summary: pd.DataFrame) -> Section:
    from baseline_first.evaluate import METRICS
    from baseline_first.verdict import METRIC_NAMES, the_bar

    bar = the_bar(summary)
    rows = [
        (
            METRIC_NAMES.get(r.metric, r.metric),
            r.baseline,
            f"{r.scaled:.2f}",
            f"above {r.scaled_ci_high:.2f}",
        )
        for r in bar.itertuples()
    ]
    blocks = [
        p(
            "Per metric: the best trivial baseline, and the scaled score a new model has to "
            "exceed to have earned itself on this dataset. The bar is the <em>upper</em> end "
            "of the baseline's interval, so clearing it is not explicable by the spread over "
            "perturbations."
        ),
        table(("metric", "best trivial baseline", "its scaled score", "the bar"), rows),
        p(
            "Clearing these bars says a model beats a ridge regression on this dataset, this "
            "split and these "
            + _esc(str(len(METRICS)))
            + " metrics. It says nothing about any other dataset."
        ),
    ]
    headroom = float((1 - bar["scaled_ci_high"]).min())
    if headroom < 0:
        unreachable = bar.loc[bar["scaled_ci_high"].idxmax()]
        verdict = Verdict(
            STOP,
            f"The {METRIC_NAMES.get(unreachable.metric, unreachable.metric)} bar sits at "
            f"{unreachable.scaled_ci_high:.2f}, above the repeat-of-the-experiment ceiling "
            "of 1.00. That bar is unreachable rather than demanding: this dataset's own "
            "spread over perturbations is wider than the distance a model could win.",
        )
    elif headroom < HEADROOM_STOP:
        verdict = Verdict(
            STOP,
            f"On at least one metric the bar sits {headroom:.0%} short of a repeat of the "
            "experiment. A model clearing it would be inside this dataset's own noise.",
        )
    elif headroom < HEADROOM_CAUTION:
        verdict = Verdict(
            CAUTION,
            f"The tightest bar leaves {headroom:.0%} of the distance to a repeat of the "
            "experiment, which is a narrow margin to demonstrate anything in.",
        )
    else:
        verdict = Verdict(
            PASS,
            f"The bars leave at least {headroom:.0%} of the distance to a repeat of "
            "the experiment for a model to win.",
        )
    return Section("The bar a bigger model must clear", blocks, verdict)


def section_cannot_support(statements: list[str], level: str, set_by: list[str]) -> Section:
    verdict = Verdict(
        level,
        "The most serious verdict in this report, set by: " + "; ".join(set_by) + ".",
    )
    blocks = [
        p(
            "Stated plainly, so this section can be forwarded on its own. Each line follows "
            "from a number above, and each is about the dataset, not about the work that "
            "produced it."
        ),
        ul(map(_esc, statements)),
    ]
    return Section("What this dataset cannot support", blocks, verdict)


def _cannot_support(adata, n: EffectiveN, pert_key: str, summary: pd.DataFrame | None) -> list[str]:
    counts = adata.obs[pert_key].astype(str).value_counts()
    perturbed = counts.drop(index=CONTROL, errors="ignore")
    lines = [
        f"Any statement about perturbations other than the {len(perturbed):,} in this file. "
        f"A model trained here has {len(perturbed):,} examples of what a perturbation does, "
        f"whatever the {adata.n_obs:,} cells suggest.",
    ]
    if CONTROL not in counts.index:
        lines.append(
            f"Anything expressed as a change from control: no cells are labelled "
            f"{CONTROL!r} in {pert_key!r}, so there is no reference profile in this file."
        )
    if len(perturbed) and int(perturbed.min()) < MIN_CELLS_PER_PERTURBATION_CAUTION:
        thin = int((perturbed < MIN_CELLS_PER_PERTURBATION_CAUTION).sum())
        lines.append(
            f"A reliable profile for every perturbation: {thin:,} of them "
            f"{'has' if thin == 1 else 'have'} fewer than "
            f"{MIN_CELLS_PER_PERTURBATION_CAUTION} cells (the smallest has "
            f"{int(perturbed.min()):,})."
        )
    contexts = (
        sorted(adata.obs["cell_line"].astype(str).unique()) if "cell_line" in adata.obs else []
    )
    if len(contexts) == 1:
        lines.append(
            f"Any claim about other cell contexts: every cell here is {contexts[0]}, so "
            "transfer to an unseen context cannot be measured in this file at all."
        )
    if summary is not None:
        rows = summary[(summary["subset"] == "all") & (summary["metric"] == "mae")]
        replicate = rows[rows["baseline"] == "Replicate"]
        if not replicate.empty:
            lines.append(
                "Effects smaller than this experiment's own repeatability: splitting a "
                "perturbation's cells in half changes its profile by MAE "
                f"{float(replicate.iloc[0]['mean']):.4f}, and no prediction can be judged "
                "below that."
            )
        scored = rows[~rows["baseline"].isin(["GlobalMean", "Replicate"])]
        if not scored.empty:
            width = float((scored["scaled_ci_high"] - scored["scaled_ci_low"]).min())
            lines.append(
                f"Resolving differences between methods smaller than about {width:.2f} on the "
                f"scaled score: that is the width of the interval over "
                f"{int(scored.iloc[0]['n_perturbations']):,} held-out perturbations."
            )
    lines.append(
        f"The design-effect figure as a learning-theoretic quantity: n_eff = {n.n_eff:,.0f} "
        "counts independent cells' worth of information for estimating gene means under a "
        "stated model, not examples available to a model of perturbation effects."
    )
    return lines


# ------------------------------------------------------------------------- driver


def build_report(
    adata,
    dataset: str,
    source: str,
    command: str,
    folds: int = 3,
    seed: int = 0,
    pert_key: str = "perturbation",
    baselines=None,
    n_top_genes: int = 2000,
) -> Report:
    """Run every section and return the assembled `Report`.

    Baselines are skipped, with a verdict saying so, when the file has no
    control cells to measure changes against or too few perturbations to split.
    """
    started = time.perf_counter()
    if pert_key not in adata.obs.columns:
        raise KeyError(
            f"no {pert_key!r} column in .obs; pass --perturbation-key with one of: "
            + ", ".join(map(str, adata.obs.columns[:20]))
        )
    n = effective_n(adata.X, adata.obs[pert_key].astype(str), n_top_genes=n_top_genes)
    sections = [section_how_much(adata, n, pert_key), section_qc(adata)]
    sections.append(section_splits(adata, pert_key))

    summary = None
    counts = adata.obs[pert_key].astype(str).value_counts()
    perturbed = counts.drop(index=CONTROL, errors="ignore")
    split_description = f"{folds}-fold cross-validation over perturbations, control in training"
    if CONTROL not in counts.index:
        sections.append(
            Section(
                "What trivial baselines already score",
                [
                    p(
                        f"Not run: no cells are labelled {_esc(CONTROL)!r} in "
                        f"<code>{_esc(pert_key)}</code>, and every metric here is a change "
                        "from the control profile."
                    )
                ],
                Verdict(
                    CAUTION,
                    "Without control cells this report cannot tell you what a trivial "
                    "baseline scores, which is the number a bigger model has to beat.",
                ),
            )
        )
    elif len(perturbed) < max(folds, 2) or int(perturbed.min()) < 2:
        sections.append(
            Section(
                "What trivial baselines already score",
                [
                    p(
                        f"Not run: {len(perturbed):,} perturbations with at least "
                        f"{int(perturbed.min()) if len(perturbed) else 0} cells each cannot be "
                        f"cross-validated over {folds} folds with a split-half ceiling."
                    )
                ],
                Verdict(
                    STOP,
                    "There is too little here to score a baseline on, let alone "
                    "to train and test a model.",
                ),
            )
        )
    else:
        from baseline_first.baselines import GlobalMean, HVGRidge
        from baseline_first.evaluate import evaluate, summarise
        from baseline_first.verdict import figure

        results = evaluate(
            adata,
            baselines if baselines is not None else [GlobalMean(), HVGRidge()],
            n_folds=folds,
            seed=seed,
        )
        summary = summarise(results, seed=seed)
        section = section_baselines(summary, split_description)
        section.blocks.append(
            embedded_png(lambda buffer: figure(summary, n, buffer, f"baseline-first: {dataset}"))
        )
        sections.append(section)
        sections.append(section_bar(summary))

    statements = _cannot_support(adata, n, pert_key, summary)
    driving = driving_sections(sections)
    overall = Verdict(
        overall_level(sections), " ".join(s.verdict.reason for s in driving if s.verdict.reason)
    )
    reasons = [f"{s.title} — {s.verdict.reason}" for s in driving if s.verdict.reason]
    sections.append(section_cannot_support(statements, overall.level, [s.title for s in driving]))
    elapsed = time.perf_counter() - started
    meta = {
        "dataset": dataset,
        "source": source,
        "cells x genes": f"{adata.n_obs:,} x {adata.n_vars:,}",
        "grouped by": pert_key,
        "produced": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "command": command,
        "baseline-first": f"{__version__} (python {platform.python_version()})",
        "runtime": f"{elapsed:.1f} s",
    }
    return Report(
        f"Dataset qualification report: {dataset}", meta, sections, overall, statements, reasons
    )


def write_report(report: Report, path: Path) -> Path:
    """Write the report as one self-contained HTML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path


def summarise_verdicts(report: Report) -> str:
    """One line per section, for the terminal."""
    lines = [f"{s.verdict.level.upper():>7}  {s.title}" for s in report.sections]
    lines.append(f"{report.overall.level.upper():>7}  overall")
    return "\n".join(lines)


__all__ = [
    "PASS",
    "CAUTION",
    "STOP",
    "Report",
    "Section",
    "Verdict",
    "build_report",
    "render_html",
    "summarise_verdicts",
    "worst",
    "write_report",
]
