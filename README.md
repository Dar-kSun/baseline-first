# baseline-first

[![CI](https://github.com/Dar-kSun/baseline-first/actions/workflows/ci.yml/badge.svg)](https://github.com/Dar-kSun/baseline-first/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-blue)](https://github.com/Dar-kSun/baseline-first/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

> **The first thing you run on a perturbation dataset, before any analysis.**

`baseline-first report data.h5ad` writes a single self-contained HTML page:
how much is really in the file, whether a supplied split can be trusted, what
trivial baselines already score under perturbation-held-out splits, the bar a
bigger model would have to clear — and, in a section written to be forwarded
on its own, what the dataset cannot support. On Norman 2019, **91,205 cells
hold 237 distinct perturbations: the cell count overstates the examples a
perturbation model learns from by 385x**, and a ridge regression already
closes two thirds of the gap between a trivial mean and a repeat of the
experiment.

**This repo does not claim to have found that simple baselines compete with
deep learning. That is now the consensus of the field**, established by the
work cited at the bottom of this page, and by community benchmarking
platforms such as [Open Problems](https://openproblems.bio/) (14 single-cell
tasks as of 1 December 2026). What those efforts evaluate is *methods*, on
*their* curated data. None of them tells you whether *your* dataset can
support any method, which is the question this tool answers.

**Status: v0.1, active development.** Every number below comes from a command
in this repo; the command is given next to it.

![Verdict card figure for Norman 2019](results/norman2019/verdict.png)

## Quickstart

```bash
git clone https://github.com/Dar-kSun/baseline-first && cd baseline-first
python -m venv .venv && .venv/Scripts/activate   # .venv/bin/activate on macOS/Linux
pip install -e ".[dev]"
baseline-first report --dataset fixture    # 440-cell bundled fixture, seconds, offline
baseline-first report data.h5ad            # your own file, any .h5ad with a perturbation column
baseline-first card --dataset norman2019   # downloads ~170 MB (CC0), a few minutes
```

- **`report`** writes one HTML file (`results/report/<name>.html` by default)
  with a pass / caution / stop verdict at the end of every section. It embeds
  its figure as base64 and fetches nothing, so it survives being emailed.
- **`plan`** sizes the *next* screen: `baseline-first plan --cells 100000
  --cost-ratio 500 --pilot data.h5ad --min-cells 50` returns the allocation
  that maximises effective sample size under a real cost model, the `K/ICC`
  ceiling above it, and a regret table saying which ICC percentile to follow —
  at the 25th, 50th and 75th percentiles of the pilot. It refuses to run
  without an ICC, or without a price for a perturbation, rather than assume
  either.
- **`card`** writes the shorter `results/<dataset>/verdict.md` and `verdict.png`.
- **`check-leakage data.h5ad --split-col split --key perturbation`** exits with
  an error if any perturbation appears in both train and test.

What `report` prints while it writes the page:

```console
$ baseline-first report --dataset norman2019 --folds 3
norman2019: 91,205 cells x 5,045 genes; qualifying...
   PASS  How much is really here
CAUTION  What the file already records
CAUTION  Can a supplied split be trusted
CAUTION  What trivial baselines already score
CAUTION  The bar a bigger model must clear
CAUTION  What this dataset cannot support
CAUTION  overall
wrote results/report/norman2019.html (71 KiB, no external assets)
```

## What a verdict card says

1. **How much data there is:** cells, distinct conditions, and a design-effect
   effective sample size, with how much the cell count overstates each.
2. **What trivial baselines score**, under splits that hold out whole
   perturbations, with 95% CIs bootstrapped over perturbations (never cells):
   - `GlobalMean`: the same average profile for every perturbation (score 0).
   - `HVGRidge`: each target gene described by its co-expression with the top
     variable genes, then ridge regression.
   - `Replicate`: half of each perturbation's cells predicting the other half
     (score 1): the noise ceiling.
3. **The bar a bigger model must clear:** the upper end of the best baseline's
   95% CI, per metric.

Example: [`results/norman2019/verdict.md`](results/norman2019/verdict.md).

## What the qualification report says

`baseline-first report` answers the question someone asks when data lands in
their inbox: *can this support the model I have been asked to train?* Six
sections, each ending in **pass**, **caution** or **stop** with the reason
stated:

1. **How much is really here** — cells, distinct perturbations, cells per
   perturbation, and the design-effect n_eff, with how much the cell count
   overstates each.
2. **What the file already records** — the per-cell QC fields scanpy, Seurat,
   CellRanger and the common Perturb-seq pipelines leave in `.obs`, summarised
   as they were written, plus the ones that are **absent, named one by one**.
   Nothing is recomputed; "this file does not record mitochondrial fraction"
   is itself a finding. The idea is MultiQC's.
3. **Can a supplied split be trusted** — every pair of sides checked with the
   same `assert_no_leakage` the evaluation loop uses. Leakage is a stop.
4. **What trivial baselines already score** — under splits that hold out whole
   perturbations, with CIs bootstrapped over perturbations.
5. **The bar a bigger model must clear** — the upper end of the best
   baseline's interval, per metric. If that bar sits above the replicate
   ceiling, the report says the bar is unreachable rather than quoting a
   percentage of a distance already overshot.
6. **What this dataset cannot support** — written to be forwarded on its own.
   Every line follows from a number above, and every line is about the data,
   never about the people who produced it.

The thresholds behind the verdicts are printed inside the report, so a reader
who disagrees with them can see exactly what they are disagreeing with.

Example, committed and reproducible with `baseline-first report --dataset
norman2019 --folds 3`:
[`results/report/norman2019.html`](results/report/norman2019.html) (71 KiB,
one file, no external assets). GitHub shows that file as source rather than
rendering it — download it, or run the command, and open it in a browser; it
needs no network. Norman 2019 comes out **caution** overall: it
is large enough for held-out evaluation over its 236 perturbations, but it
records no per-cell QC at all, carries no split to check, and a ridge
regression already covers 65% of the distance to a repeat of the experiment.

## Planning the next screen

`baseline-first plan` answers the other half: given a budget, how should it be
spent? Under the Kish (1965) design effect, `n_eff = K·m / (1 + (m−1)·ICC)`
for `K` perturbations at `m` cells each, effective sample size is linear in
perturbations and **saturating in depth**, approaching a ceiling of `K/ICC`.
Verified numerically at Norman 2019's own measured ICC
(`python scripts/03_saturation_check.py`):

| | |
|---|---|
| ceiling, `K/ICC` at ICC 0.0149 over 237 conditions | 15,931 |
| n_eff actually realised at 385 cells per condition | 13,592 (**85.3%** of it) |
| effect of doubling the depth — another 91,205 cells | **+7.9%** |
| effect of multiplying the depth by 100 | +17.0%, and no more ever |
| value of one more perturbation, solved exactly | **7.0x** its own cells spent on depth |

That last row is arithmetic about n_eff, and **it is not advice**, because it
prices the extra perturbation at zero. What it is worth paying for is the next
section.

### What a perturbation costs decides the answer

That is only half of it, and the half that is cheap to say. The other half is
that **a budget measured in cells prices a perturbation at zero**, and under
that assumption adding one is always worth it, so the optimum collapses onto
whatever depth floor you supplied and never depends on ICC. The real budget is
a cost, `C = K·(c_pert + m·c_cell)`, and then the optimum is a textbook result:

```
m* = sqrt( (c_pert/c_cell) · (1 − ICC)/ICC )
```

Moerbeek, Van Breukelen, Berger & Ausems (2003), Eq. 9, after Raudenbush
(1997). **This repo does not claim that result**, and budget-constrained design
for single-cell data is already done — [scPower](https://doi.org/10.1038/s41467-021-26779-7)
(Schmid et al. 2021) and [Mandric et al. 2020](https://doi.org/10.1038/s41467-020-19365-w),
the latter already optimising against effective sample size. What is this
repo's own is the **setting** (CRISPR perturbation screens, which neither
covers), the **ICC measured from your own pilot** rather than a literature
prior, and the **tooling**.

![The cost-aware planner: depth saturates, the same budget spent broadly or deeply with the cost-aware optimum marked, and m* against the cost ratio at three ICCs](results/plan/cost_aware.png)

`plan` therefore requires a cost model and refuses without one:

```bash
baseline-first plan --cells 100000 --cost-ratio 500 --pilot data.h5ad
baseline-first plan --money 50000 --cost-per-cell 0.55 --cost-per-perturbation 275 ...
baseline-first plan --cells 100000 --cells-only   # the old model, warned about every time
```

With the cost term the **recommendation itself moves with ICC** — 340, 182 and
103 cells per perturbation at Norman's three ICC percentiles, a 3.3x spread in
the advice. Three recommendations is not an answer, so `plan` prints a regret
table: following the median realises at worst **91.9%** of the achievable
n_eff, against 81.4% and 73.6% for the quartiles. The median is the minimax
choice, which turns a convention into a decision with a number behind it.

**And there is no headline multiple to quote.** Norman's own 385 cells per
perturbation is exactly optimal if a perturbation costs about 2,240 cells'
worth, which is a plausible price — so that screen may have been right. Same
money, a 59 × 385 default against the cost-aware optimum:

| a perturbation costs | cost-aware optimum | n_eff gain |
|---|---|---|
| 100 cells | 158 × 81 | **+72.7%** |
| 500 cells | 76 × 187 | +11.5% |
| 1,000 cells | 65 × 257 | +2.7% |
| 2,238 cells | 59 × 385 | **0.0%** |

How much you gain depends on what a perturbation costs you: up to about 70% if
constructs are cheap, **nothing if they are expensive**. The tool's job is to
tell you which regime you are in.

Three honesty rules are built in: it refuses to run without an ICC (there is no
universal default, so pass `--pilot` or a published estimate with its IQR), it
refuses to run without a cost model for the same reason, and it states that the
allocation is optimal for effective sample size, **not** for the performance of
any particular model. The ceiling is a bound on what depth can buy, not a
target.

### Does allocating this way buy model accuracy?

Everything above is about statistical power. Whether a dataset allocated for
effective sample size trains a *better model* is a separate claim, so it was
tested under a rule
[committed before any model was fitted](docs/PREREG_allocation_vs_quality.md):
twelve allocations of Norman's training pool, 10 seeds each, one fixed set of
60 held-out perturbations, one fixed pair of anchors.

![Scaled accuracy against predicted effective sample size across twelve allocations; a breadth sweep at a fixed cell budget; and the same scores against raw training cells, which do not order them](results/allocation_quality/allocation_quality.png)

The noise floor first, because no difference smaller than it is a difference:
pooled seed-to-seed sd **0.0345**. Against that, `score ~ log(n_eff)` across
all twelve arms gives **R² = 0.964**, while **raw cell count gives Spearman
−0.29** — these arms train on 8,750 to 26,400 cells and the cell count does not
order them. One arm learning from 8,750 cells beats another with 26,400.

The claim the rule permits, and no more: **on Norman 2019, with two linear
baselines, under perturbation-held-out splits, predicted effective sample size
ordered model accuracy and raw cell count did not.** One dataset. No foundation
model was run. And the one comparison that genuinely separates n_eff from "more
perturbations is better" returns *"inside the noise floor"* — a failure to
reject n_eff, not a demonstration of it. [`docs/findings.md`](docs/findings.md)
says what that leaves open, and records that the pre-registered expectation for
the third experiment was wrong in the direction that flatters the tool.

**How big a pilot does the ICC need?** At least 30 perturbations for the
estimate to be within a factor of two, and at least 50 before the bias is small
— and depth does not substitute for breadth: a 30 × 25 pilot beats a 10 × 200
one. Sequencing the pilot deeper also biases ICC *downward*, which raises `m*`,
so a deep pilot recommends a deep screen. Measured by
`python scripts/17_pilot_icc_convergence.py` over 400 subsampled pilots.
Detail: [`docs/findings.md`](docs/findings.md).

## Results

### Baselines and data size (Norman 2019, K562 CRISPRa, 5-fold CV over perturbations)

| method | MAE | Pearson delta | scaled MAE [95% CI] | scaled Pearson delta [95% CI] |
|---|---|---|---|---|
| GlobalMean | 0.0187 | 0.50 | 0 | 0 |
| HVGRidge | 0.0131 | 0.78 | **0.68** [0.62, 0.73] | **0.70** [0.64, 0.76] |
| Replicate (split-half) | 0.0104 | 0.89 | 1 | 1 |

| cells | distinct conditions | cells / condition | design-effect n_eff | cells / n_eff |
|---|---|---|---|---|
| 91,205 | 237 | **385x** | 13,678 | 6.7x |

Commands: `python scripts/01_run_baselines.py --dataset norman2019`,
`python scripts/02_effective_n_survey.py`. Details and the single-gene vs
pair breakdown: [`docs/findings.md`](docs/findings.md). Note that predicting one
profile for everything already reaches a Pearson delta of 0.50; a raw
correlation without a baseline means little.

### Predicting unseen genes in unseen cell types (the Virtual Cell Challenge setting)

On public CRISPRi screens (K562, RPE1, HepG2, Jurkat; 643,413 cells), holding
out a cell line **and** the perturbed genes at once
(`python scripts/13_unseen_gene_unseen_context.py`):

| | perturbation discrimination | expression error vs. predicting no change |
|---|---|---|
| a gene's own effect, measured in other cell types* (separate run, 53 genes) | 0.82 – 0.89 | 1.10 – 1.45x |
| co-expression ridge (no data on the gene's perturbation) | 0.52 – 0.54 | 0.89 – 1.15x |
| average response from other cell types | 0.50 | 0.90 – 1.11x |
| the held-out line's own average (the VCC "0", unreachable zero-shot) | 0.50 | 0.73 – 0.94x |

\* Only possible when the gene was perturbed elsewhere: true for 17 of the 300
VCC 2026 targets (`scripts/12_cross_context_transfer.py`; data coverage in
[`data/MANIFEST.md`](data/MANIFEST.md)).

Which genes a knockdown moves is substantially conserved across cell types,
but its size is not, and without data on the gene itself, co-expression gives
only a weak signal.

## Virtual Cell Challenge 2026

**Entered.** `arV1-MeanResponse` was submitted to the **final round** on
1 November 2026 (entry `Hu8TAlvVsGrmdmZt95Mo`, panel `vcc2026-test-1`,
contexts D, E and F; 360,000 cells over 18,533 genes, 120,000 per context).
The method is the scaled average response measured in other cell lines,
trained on four public CRISPRi screens (K562, RPE1, HepG2, Jurkat) over the
6,197 genes they share with the VCC gene axis. Target genes were never looked
up, only described by co-expression. Full build
provenance, including a power loss during the first `vcc prep` run and the
standalone re-run that replaced it, is in
[`results/vcc_submission/arV1-MeanResponse.json`](results/vcc_submission/arV1-MeanResponse.json).

**Result: 647th of 807 final entries, overall score −0.0626** (team `DarkSun`,
one submission). Winners were announced on 19 November 2026. The overall scale
sets 0 at the context's own mean response and 1 at a replicate experiment, so a
negative score is **below the trivial anchor**: this entry did worse than
predicting the average response for the context. Scaled components: PDS 0.009,
MSE 0.000, NMAE 0.077, REACH 0.029, JAC −0.090, FID −0.399. FID is what sank
the overall.

**The local rehearsal over-estimated this method by about 0.12**, scoring it
+0.06 against the official −0.06. That direction was predicted in
[`docs/findings.md`](docs/findings.md) before submission: the local 0-anchors
for direction fidelity and Jaccard sit at 0.017 against official bundles of
0.505–0.522, and the note there states that scaled scores "will not carry over
to the official contexts". They did not. The rehearsal is therefore not a
usable predictor of official standing, and no claim in this README should be
read as one.

**What the podium did.** The top three scored 0.4399 (BioInsight AI Lab,
Illumina), 0.3348 (FlowState) and 0.3263 (X-team, Xaira Therapeutics). The
organisers' [wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up)
reports that all three built on reference transfer across cell lines, the same
family as this entry, and that the balance "tipped further toward explicit
statistical transfer" versus 2025. Being in that family was therefore not the
differentiator; execution was, and this entry was far from it.

**Local rehearsal with the official metrics.** The challenge's own scorer
(`cell-eval2`, `vcc2026` preset) was run on a challenge-style reference built
from the public VCC 2025 H1 data, with methods trained only on four other cell
lines and never on the target genes
(`python scripts/15_local_vcc_score_h1.py`). Overall scaled score (0 = the
context's own mean response, 1 = a replicate experiment):

| prediction | overall |
|---|---|
| no change | −0.02 |
| average response from other cell lines | 0.06 |
| co-expression ridge | 0.06 |
| no change, but cells thinned to 30% of reads | **0.12** |

Zero-shot transfer from public screens barely moves the score. And thinning
the predicted cells' reads lifts even a prediction with no effect at all,
because thinned cells produce spurious differential-expression calls against
full-depth controls. That is not a better prediction, and submissions should
match the reference depth — but what the lift says about the challenge's own
metrics is a separate question, taken up below. Details and caveats are in
[`docs/findings.md`](docs/findings.md).

**The entry was submitted at full depth, deliberately, but the depth result
should not be read as a claim about the official scorer.** On this local
rehearsal a thinned entry scores twice what a full-depth one does, and a
thinned *no-change* entry scores the same as a thinned model. Both of those
gains run through direction fidelity and Jaccard, which are the same two
metrics whose local 0-anchors sit far from the official bundles (0.017 here
against 0.505-0.522 there). So the size of the effect, and possibly the effect
itself, may belong to this reference rather than to the challenge's. It was
treated as a reason to be conservative, not as a result: full depth was
entered. The mean response and the co-expression ridge tie at 0.06 here, and
the simpler of the two was entered.

## Limitations

- **Datasets.** Baseline results are on one CRISPRa dataset (Norman 2019,
  K562). Transfer results are on four CRISPRi cell lines' essential-gene
  screens and are computed on pseudobulks without the official metrics'
  finite-cell corrections.
- **Metrics.** This repo implements MAE, RMSE, Pearson delta and the VCC
  perturbation discrimination score. Its four differential-expression metrics
  are not reimplemented here: where they appear above, they come from the
  challenge's own `cell-eval2`, called by `scripts/15_local_vcc_score_h1.py`.
- **Splits.** Perturbation-level splits allow a held-out single gene to appear
  inside a training pair; Norman pair scores depend strongly on whether their
  single-gene perturbations were seen (see `docs/findings.md`).
- **Effective sample size.** The design-effect estimate depends on a per-gene
  ICC summarised by its median, assumes a normal random-effects model, and is
  depressed by single-cell noise. See
  [`docs/effective-n-method.md`](docs/effective-n-method.md).
- **Scope of the claim.** A baseline matching or beating a foundation model on
  these tasks, metrics and splits does not mean foundation models are useless
  elsewhere; no foundation model has been run in this repo.
- **The report's verdicts are this tool's conventions, not a standard.** The
  thresholds (20 and 100 perturbations, 10 and 50 cells per perturbation, 10%
  and 30% of the distance to a replicate) are judgement calls. They are
  printed in every report so they can be argued with.
- **The planner's model.** Kish's design effect assumes roughly balanced
  groups and approximately normal, homoscedastic condition effects. Batch,
  guide efficiency and cell cycle lie outside it, so a realised n_eff will be
  lower than a planned one. The power statement, when asked for, needs pilot
  data and an explicit effect-size model, and treats one perturbation's own
  cells as independent — which is a different question from the clustering
  between perturbations that the rest of this repo is about.

## Citations

- Elmarakeby H, Roman A, Johri S, Van Allen EM. Empirical evaluation of
  single-cell foundation models for predicting cancer outcomes. *bioRxiv*
  2025.10.31.685892 (2025). HVG baseline (4,096 genes) mean AUPRC ≈ 0.90 ±
  0.15 vs. scGPT [cancer] ≈ 0.89 ± 0.11.
- Turbine. [How did we get a regression model to the top of the Virtual Cell
  Challenge](https://turbine.ai/how-did-we-get-a-regression-model-to-the-top-of-the-virtual-cell-challenge/)
  (about 300 effective data points: one per condition).
- Arc Institute. [Virtual Cell Challenge 2025 wrap-up](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up);
  [the 2026 challenge](https://arcinstitute.org/news/virtual-cell-challenge-2026);
  scoring code and metric definitions: [cell-eval2](https://github.com/ArcInstitute/cell-eval2).
- Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation
  effect prediction does not yet outperform simple linear baselines.
  *Nature Methods* (2025). Together with the two entries above, this is the
  evidence that "run the baseline first" is now consensus rather than a claim
  this repo is making.
- Open Problems in Single-Cell Analysis, [openproblems.bio](https://openproblems.bio/):
  a community benchmarking platform, 14 tasks as of 1 December 2026. Cited as
  evidence that benchmarking *methods* is well served; qualifying a *dataset*
  before choosing a method is the gap this repo addresses.
- Kish L. *Survey Sampling*. Wiley (1965). The design effect behind both the
  effective-sample-size estimate and `baseline-first plan`.
- Ewels P et al. MultiQC: summarize analysis results for multiple tools and
  samples in a single report. *Bioinformatics* 32, 3047–3048 (2016). The model
  for the report's QC section: parse what the pipeline already wrote, and ask
  for nothing new.
- Norman TM et al. Exploring genetic interaction manifolds constructed from
  rich single-cell phenotypes. *Science* 365, 786–793 (2019).
- Replogle JM et al. Mapping information-rich genotype-phenotype landscapes
  with genome-scale Perturb-seq. *Cell* 185, 2559–2575 (2022).
- Nadig A et al. Transcriptome-wide analysis of differential expression in
  perturbation atlases. *Nature Genetics* (2025). doi:10.1038/s41588-025-02169-3.
- Roohani Y, Huang K, Leskovec J. Predicting transcriptional outcomes of novel
  multigene perturbations with GEARS. *Nature Biotechnology* (2024).
- Kish L. *Survey Sampling*. Wiley (1965).

## Licence

MIT. See [LICENSE](LICENSE). Data keep their own licences (see
`data/MANIFEST.md`); challenge data are not redistributed.
