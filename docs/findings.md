# Findings

Every number here comes from a command in this repo, and each section names it.
Claims are scoped to the dataset, split and metrics stated; nothing here says
how these baselines compare with any foundation model, because no foundation
model has been run yet.

## M3: GlobalMean and HVGRidge on Norman 2019

**Command:** `python scripts/01_run_baselines.py --dataset norman2019`
(about 2 minutes on a laptop). Output: `results/norman2019/`, with the exact
commit, seed and package versions in `run.json`. Two runs from the same commit
gave byte-identical CSVs.

**Setup.**
- Data: Norman et al. 2019, GEARS copy, 91,205 K562 cells × 5,045 genes,
  log-normalised (see `data/MANIFEST.md`).
- Task: predict the mean expression profile of a perturbation never seen in
  training.
- Split: 5-fold cross-validation over the 236 canonical perturbations (105
  single-gene, 131 two-gene), each held out exactly once. Control cells are
  always in training. `assert_no_leakage` runs on every fold.
- Observed profile: each held-out perturbation's cells are split at random into
  halves. Half B is the truth everything is scored against. Half A's mean is
  the **Replicate** ceiling: what repeating the experiment would give.
- Metrics: MAE and RMSE of the predicted profile; Pearson correlation of the
  predicted vs observed change from control ("Pearson delta"). The **scaled**
  score puts GlobalMean at 0 and Replicate at 1, the same anchors as the 2026
  Virtual Cell Challenge's reference-scaled metrics. It is not the VCC score:
  the VCC uses six metrics, which this repo does not implement yet.
- 95% CIs: percentile bootstrap over perturbations (2,000 resamples), never
  over cells.

**Results** (mean [95% CI]):

| subset | n | method | MAE | Pearson delta | scaled MAE | scaled Pearson delta |
|---|---|---|---|---|---|---|
| all | 236 | GlobalMean | 0.0187 [0.0177, 0.0198] | 0.50 [0.47, 0.54] | 0 | 0 |
| all | 236 | HVGRidge | 0.0131 [0.0125, 0.0138] | 0.78 [0.74, 0.80] | 0.68 [0.62, 0.73] | 0.70 [0.64, 0.76] |
| all | 236 | Replicate | 0.0104 [0.0098, 0.0111] | 0.89 [0.88, 0.91] | 1 | 1 |
| single | 105 | HVGRidge | 0.0121 [0.0112, 0.0130] | 0.65 [0.59, 0.70] | 0.46 [0.36, 0.55] | 0.48 [0.38, 0.58] |
| pair | 131 | HVGRidge | 0.0140 [0.0131, 0.0148] | 0.88 [0.86, 0.89] | 0.81 [0.75, 0.87] | 0.90 [0.86, 0.93] |

Full table, including RMSE: `results/norman2019/summary.md`.

**What this shows.**
1. **GlobalMean is a high floor on correlation.** Predicting the same profile
   for every perturbation already gives a Pearson delta of 0.50. A model
   reporting a Pearson delta of 0.6 on this data has not shown much. This is
   why the scaled score matters.
2. **HVGRidge closes about two thirds of the gap** between GlobalMean and a
   replicate experiment, overall. It uses no pretraining, only co-expression
   in the training cells.
3. **Unseen single-gene perturbations are the hard part.** HVGRidge closes
   under half the gap for them (0.46 scaled MAE).
4. **Pair scores are mostly the "seen singles" effect.** When a pair A+B is
   held out, A and B are usually still in training. Broken down:

   | singles of the pair in training | n pairs | scaled MAE | scaled Pearson delta |
   |---|---|---|---|
   | both | 68 | 0.91 [0.83, 0.99] | 0.96 [0.92, 1.01] |
   | one | 52 | 0.72 [0.62, 0.80] | 0.86 [0.82, 0.90] |
   | neither | 11 | 0.74 [0.45, 1.01] | 0.72 [0.48, 0.92] |

   With both singles seen, a linear model is close to replicate quality. The
   "neither" row is only 11 pairs, so its CI is too wide to conclude much.
   Any result on Norman pairs should be reported with this breakdown.

**Limitations.**
- One dataset and one cell line, with CRISPR *activation*; this says nothing
  about knockdown data or about new cell contexts (the VCC 2026 task).
- Half B has half the cells of a full profile, so all errors include more
  measurement noise than a full-profile evaluation would; the Replicate row
  measures exactly that noise level.
- Perturbation-level splits allow a held-out single gene to appear inside a
  training pair. A stricter split by target gene is not implemented yet.
- The 5,045 genes were preselected by GEARS as highly variable, so `k = 4096`
  in HVGRidge selects among already-variable genes.
- The HVGRidge penalty is chosen by leave-one-perturbation-out inside the
  training folds, which still lets a pair and its singles inform each other
  during that inner selection. The outer test sets are unaffected.

**Deviation from the spec.** `CLAUDE.md` §4.1 gives the baseline interface as
`fit(X_train, y_train, groups_train)` / `predict(X_test)`. For unseen
perturbations there is no test feature matrix (the only input is the
perturbation's label), so baselines implement `fit(X, perturbations, genes)` /
`predict(perturbations)`. See `baseline_first/baselines/base.py`.

## M5: effective sample size

**Command:** `python scripts/02_effective_n_survey.py` → `results/effective_n/`.
Method, assumptions and failure modes: `docs/effective-n-method.md`.

| dataset | cells | conditions | cells / condition | median ICC [IQR] | design-effect n_eff | cells / n_eff |
|---|---|---|---|---|---|---|
| Norman 2019 | 91,205 | 237 | **385x** | 0.015 [0.004, 0.045] | 13,678 | 6.7x |
| VCC 2026 controls A, by guide (negative control) | 18,400 | 46 guides | – | 0.000 [0.000, 0.001] | 16,603 | 1.1x |

A model of perturbation effects trained on Norman has 237 examples, not 91,205.
The design effect answers a different question (independent cells for
estimating gene means) and is far less dramatic, because single-cell noise
keeps per-gene ICC low. The negative control behaves: non-targeting guides do
not differ.

## Virtual Cell Challenge 2026: what public training data covers

Facts from the official challenge files and Arc's public data (sources and
checksums in `data/MANIFEST.md`):

- The task: predict single-cell responses to 300 CRISPRi knockdowns in each
  of three new cell contexts (validation round), given only each context's
  control cells. Scoring: six metrics from `cell-eval2`, each scaled so that
  0 = the context's own mean perturbation response and 1 = a split-half
  replicate of the real experiment.
- **Coverage of the 300 targets by public perturbation data:**

  | source | targets covered |
  |---|---|
  | Replogle 2022 + Nadig 2025 essential screens (K562, RPE1, HepG2, Jurkat; 2,024 genes) | 0 / 300 |
  | Arc VCC 2025 support set, K562 genome-wide subset (184 perturbations) | 17 / 300 |
  | VCC 2025 H1 training data (150 perturbations) | 13 / 300, all within the 17 |

  So "look up the gene's effect elsewhere" is unavailable for 94% of targets.
  Any method has to predict effects for genes that were never perturbed in
  public data, in cell types it has never seen.

## Does a gene's effect transfer to another cell type?

**Command:** `python scripts/12_cross_context_transfer.py` →
`results/cross_context/`. 53 perturbations measured in all of K562, RPE1,
Jurkat and HepG2 (VCC 2025 support set). Each line is held out and predicted
from the other three; the held-out line's controls are known. All 53 target
genes are removed from every vector. The error ratio is
sum‖pred − true‖² / sum‖true‖², without the finite-cell noise correction of
the official metric (it needs single cells), so every method's error is
overstated by the same noise term.

| method | PDS (range over 4 held-out lines) | expression error ratio |
|---|---|---|
| NoChange | 0.50 | 1.00 |
| MeanResponse (average effect in the other lines) | 0.50 | 0.95 – 1.03 |
| SameGene (this gene's effect in the other lines) | **0.82 – 0.89** | 1.10 – 1.45 |
| ContextMean* (VCC 0 point; reads the test line) | 0.50 | 0.85 – 0.95 |

Which genes a knockdown moves is substantially conserved across these cell
types: a gene's own effect elsewhere identifies the right perturbation 82–89%
of the way. Its magnitude is not: unshrunk, it has more error than predicting
no change. But this route exists for only 17 of the 300 VCC targets.

## Unseen genes in an unseen cell type (the VCC setting, on public data)

**Command:** `python scripts/13_unseen_gene_unseen_context.py` →
`results/unseen_gene_unseen_context/`. Run overnight at commit `f772ef2`;
`run.json` says `-dirty` only because an untracked local
`.claude/settings.json` existed (no tracked file differed).

Data: K562, RPE1, HepG2, Jurkat (643,413 cells streamed from Arc's
harmonised file; 2 cells skipped as unrecoverable; 6,546 genes). Perturbed
genes are split into 5 folds; testing fold F in line L trains only on the
other lines **and** the other folds, with `assert_no_leakage` on both keys.

| held out | n perts | CoexpressionRidge PDS [95% CI] | error ratio: ridge / MeanResponse / NoChange / ContextMean* |
|---|---|---|---|
| HepG2 | 1,340 | 0.531 [0.514, 0.546] | 0.901 / 0.902 / 1.000 / 0.853 |
| Jurkat | 1,537 | 0.540 [0.526, 0.555] | 1.100 / 1.077 / 1.000 / 0.933 |
| K562 | 1,383 | 0.538 [0.522, 0.553] | 1.147 / 1.110 / 1.000 / 0.944 |
| RPE1 | 1,499 | 0.520 [0.504, 0.534] | 0.885 / 0.897 / 1.000 / 0.727 |

1. Co-expression in the held-out cell type's own controls carries a weak but
   real gene-specific signal: PDS 0.52–0.54, every CI above 0.5.
2. It does not reduce expression error beyond the plain average response.
3. The average response itself transfers poorly: worse than predicting no
   change for Jurkat and K562, and every transfer method is clearly worse
   than the context's own mean (the VCC 0 point), which no zero-shot method
   can see. A zero-shot submission should therefore be expected to score
   below 0 on expression error and only slightly above 0 on discrimination.

## Shrinkage, and H1 as a fifth cell line

**Command:** `python scripts/14_transfer_with_shrinkage.py` →
`results/transfer_with_shrinkage/` (commit `f75bc3b`, clean). Same design as
above, with H1 (VCC 2025, CRISPRi, 10x Flex) added and all lines restricted to
the 6,118 genes the two sources share. Each method also has a version scaled
by one factor, fitted on held-out training lines and a gene fold outside the
test fold (factors 0.36–0.76 across folds).

| held out | ridge PDS [95% CI] | error ratio: ridge / ridge+shrink / mean / mean+shrink / no change / ContextMean* |
|---|---|---|
| **H1** | **0.490** [0.440, 0.542] | **1.878 / 1.408 / 1.545 / 1.204** / 1.000 / 0.950 |
| HepG2 | 0.521 [0.505, 0.536] | 0.911 / 0.935 / 0.901 / 0.941 / 1.000 / 0.851 |
| Jurkat | 0.522 [0.508, 0.537] | 1.062 / 1.003 / 1.074 / 1.010 / 1.000 / 0.934 |
| K562 | 0.524 [0.508, 0.539] | 1.076 / 1.001 / 1.105 / 1.016 / 1.000 / 0.945 |
| RPE1 | 0.512 [0.497, 0.527] | 0.880 / 0.919 / 0.898 / 0.932 / 1.000 / 0.725 |

- **H1 is the closest public analogue of a VCC 2026 context** (CRISPRi on 10x
  Flex, a cell type unlike the training lines, mostly non-essential targets).
  There, co-expression carries no detectable gene-specific signal and every
  transferred prediction has more expression error than predicting no change;
  shrinkage reduces but does not remove the excess.
- Shrinkage helps exactly where transferred effects overshoot (H1, Jurkat,
  K562) and costs a little where they do not (HepG2, RPE1). One global factor
  cannot do both.
- These are pseudobulk metrics. The VCC's four differential-expression metrics
  behave differently (a prediction calling no significant genes scores 0 on
  direction fidelity, about −1.7 on the scaled score), so they are measured
  directly in the next section.

## Local VCC 2026 scoring on H1, with the official metrics

**Command:** `python scripts/15_local_vcc_score_h1.py` → `results/local_vcc_h1/`.
H1 (VCC 2025, CRISPRi, 10x Flex) stands in for an unseen challenge context.
The reference mirrors the 2026 construction: 60 randomly chosen H1
perturbations x 400 cells plus 4,000 controls, downsampled to a median of
20,000 UMI per cell (memory limited it to this size; 100 perturbations with
8,000 controls needed ~12 GB). Predictions are built from those controls.
Methods train only on K562, RPE1, HepG2 and Jurkat with every H1 panel gene
removed from their perturbations (`assert_no_leakage`). Scoring: cell-eval2
0.18.0, `vcc2026` preset, DE engine pdex 0.3.0 (the one cell-eval2 pins);
anchors from cell-eval2's own `build_generic_baseline` (0) and
`compute_replicate_anchor`, 5 splits (1), on the same reference.

| run | PDS | MSE | FID | Reach | JAC | NMAE | overall |
|---|---|---|---|---|---|---|---|
| no change | 0.02 | 0.00 | −0.01 | −0.01 | 0.00 | −0.10 | **−0.02** |
| average response (shrunk) | 0.01 | 0.00 | 0.39 | −0.04 | 0.05 | −0.08 | **0.06** |
| co-expression ridge (shrunk) | 0.01 | 0.00 | 0.39 | −0.02 | 0.05 | −0.08 | **0.06** |
| ridge, cells at 0.3x depth | 0.03 | 0.00 | 0.59 | −0.04 | 0.22 | −0.10 | 0.12 |
| **no change, cells at 0.3x depth** | 0.04 | 0.00 | 0.58 | 0.01 | 0.22 | −0.12 | **0.12** |

Scaled scores (raw values in `results/local_vcc_h1/summary.md`). Expression
error (MSE) is clamped to [0, 1] by the spec, so every run's worse-than-
baseline error reads 0.

1. **Zero-shot transfer from public screens barely moves the score.** The
   ridge and the plain average response tie at 0.06 overall; gene-specific
   co-expression adds nothing measurable here. Predicting no change scores −0.02.
2. **Lowering sequencing depth games two metrics.** A prediction with no
   effect at all scores 0.12 when its cells are thinned to 30% of reads:
   thinned cells have more zeros than the full-depth control cells they are
   tested against, so the Wilcoxon test calls spurious "down" genes, some of
   which coincide with real ones (direction fidelity 0.58, Jaccard 0.22). Any
   score gained this way is an artefact of the metric, not a better
   prediction. Submissions should match the reference depth.
3. **The local anchors differ from the official ones on two metrics.** The
   0 point's direction fidelity here is 0.017 (official bundles 0.505–0.522)
   and its Jaccard 0.0002, so DE-metric scaled scores on H1 will not carry
   over to the official contexts; the other anchors fall in or near the
   official ranges.

## What `vcc prep` actually costs to package a full-size submission

The final-round entry is 360,000 cells x 18,533 genes with 1,989,779,692
stored entries, and whether a 24 GB laptop can package that at all decided
whether this project could enter. `vcc-cli` 0.3.0 answers it up front:
`sizing.prep_peak_gib(nnz, casts, reordered)` models the peak as
`copies * 8 bytes * nnz + 2 GiB`, with `copies` 1.3 when prep's `astype`
aliases (the input dtype already matches the float32 output encoding) and 2.2
when it makes a second full-matrix copy. Storing X as float32 rather than
int32 is therefore worth about 13 GiB on a file this size, which is why
`write_submission` does.

That model was checked rather than trusted. A 60,000-cell slice of the
submitted file (20,000 from each context, 331,761,889 stored entries) was
written twice, gzip-compressed and uncompressed, and `vcc prep --dry-run` run
on each while sampling peak working set across the process tree. Unlike every
other number in this file, this one comes from a one-off harness rather than a
script in `scripts/`: slice the file, run prep on each twin, and take the
maximum `PeakWorkingSet64` over the process tree.

| input | on disk | peak resident | peak commit | predicted |
|---|---|---|---|---|
| gzip | 0.63 GiB | 5.06 GiB | 5.64 GiB | 5.21 GiB |
| uncompressed | 2.48 GiB | 5.06 GiB | 5.64 GiB | 5.21 GiB |

Three things worth recording:

1. **The model is accurate, and conservative in the safe direction.** It
   over-predicts by 0.15 GiB (3%); the measured slope is 1.24x the matrix
   against the 1.3x it assumes. Scaled to the full file, that puts the real
   peak near 20 GiB, not the ~31 GB an earlier version of
   `results/vcc_submission/arV1-MeanResponse.json` claimed.
2. **Input compression costs runtime, not memory.** The two runs peak
   identically to the hundredth of a GiB; gzip cost 17s against 8s. HDF5
   decompresses chunk by chunk straight into the destination array, so there
   is no decompressed intermediate to pay for.
3. **Measure the right process.** `vcc.exe` is a launcher stub that spawns a
   python.exe that spawns the python.exe holding the matrix. Sampling the stub
   or its direct children reports a peak of roughly nothing, and a machine's
   system-wide commit charge counts every other process on it — the error that
   produced the retracted 31 GB figure.

## Does effective sample size saturate in depth? (the planner's one claim)

**Command:** `python scripts/03_saturation_check.py` →
`results/plan/saturation.csv`. It reads the ICC measured in M5 rather than
assuming one, and exits non-zero if any check below fails.

`baseline-first plan` rests on a single property of the Kish (1965) design
effect: with `n_eff = K·m / (1 + (m−1)·ICC)` for `K` perturbations at `m` cells
each, `n_eff → K/ICC` as `m` grows. Sequencing deeper approaches a ceiling set
entirely by how many perturbations there are. Checked numerically at Norman
2019's own measured median ICC of 0.0149 across 237 conditions:

| cells per perturbation | cells in total | n_eff | % of the K/ICC ceiling | n_eff bought by 1,000 more cells |
|---|---|---|---|---|
| 1 | 237 | 237 | 1.5% | 230,100 |
| 10 | 2,370 | 2,090 | 13.1% | 179,200 |
| 100 | 23,700 | 9,584 | 60.2% | 37,950 |
| **385 (Norman as run)** | **91,205** | **13,592** | **85.3%** | **5,240** |
| 1,000 | 237,000 | 14,940 | 93.8% | 927 |
| 10,000 | 2,370,000 | 15,830 | 99.3% | 10.4 |
| 1,000,000 | 237,000,000 | 15,930 | 99.99% | 0.001 |

The ceiling is `237 / 0.0149 = 15,931`. Norman was already at **85.3%** of it.

Three consequences, all checked by the script:

1. **Depth is nearly spent.** Doubling Norman's depth — another 91,205 cells —
   would raise n_eff by **7.9%**. Multiplying it by 100, to 9.1 million cells,
   raises it by **17.0%** and no further, because 17% is all the distance left.
2. **Breadth is not.** Solving `n_eff(K, m+d) = n_eff(K+1, m)` exactly, one
   more perturbation at Norman's depth is worth 11 extra cells in each of the
   237 existing conditions — **7.0x its own cells** spent on depth instead.
   This is an exchange rate in cells, and **it is not a recommendation**: it
   prices the extra perturbation itself at zero. Whether breadth is worth
   buying depends on what a perturbation costs, which is the next section.
3. **The ceiling is not a target.** `K/ICC` bounds what depth can buy under
   this model. It says nothing about whether that is enough data for any
   particular model, and the model excludes batch, guide efficiency and cell
   cycle, so a realised n_eff will be lower than a planned one.

This is a statement about the Kish estimator at a measured ICC, not a claim
about experiment design in general. ICC is a per-gene quantity with a wide
spread (Norman's IQR is 0.004 to 0.045, which moves the ceiling between 5,311
and 55,011), which is why `plan` refuses to run without one and reports every
allocation at three percentiles.

## What a perturbation costs decides the whole answer (and the old answer priced it at zero)

**Command:** `baseline-first plan --cells N --cost-ratio R --icc ... ` →
checked by `tests/test_plan.py`. Written up in full in the module docstring of
`baseline_first/plan.py`.

Everything in the section above holds a budget fixed **in cells**. Under that
constraint, `n_eff = n / (1 + (m-1)·ICC)` falls monotonically in `m`, so the
n_eff-maximising allocation always sits at whatever depth floor the user
supplied, and the allocation never depends on ICC. That is not a result about
experiment design. **It is what you get when a perturbation is priced at
zero**, which the cells-only budget does implicitly.

The budget is really a cost:

    C = K · (c_pert + m · c_cell)

where `c_pert` is what bringing one perturbation into the screen costs (guide
synthesis, cloning, library QC, a well) and `c_cell` is what one cell costs.
With that term, maximising n_eff is exactly minimising the variance of a mean
under a cost constraint, and the optimum is a textbook result:

    m* = sqrt( (c_pert/c_cell) · (1 − ICC)/ICC )

Moerbeek, Van Breukelen, Berger & Ausems (2003), *Understanding Statistics*
2(3), 151–175, Equation 9; the line runs back through Raudenbush (1997) to
Cochran and Kish. **This repo does not claim that result.** Budget-constrained
design for single-cell data is also already done: scPower (Schmid et al., *Nat.
Commun.* 12, 6625, 2021) and Mandric et al. (*Nat. Commun.* 11, 5504, 2020) —
and Mandric optimises against effective sample size, the same objective used
here. What is this repo's own is the **setting** (CRISPR perturbation screens,
which neither covers), the **ICC measured from the user's own pilot** rather
than a literature prior, and the **tooling**.

Three things follow, and the third is the uncomfortable one.

### 1. The recommendation now moves with ICC

At Norman's measured quartiles and a cost ratio of 500 cells per perturbation,
`m*` is **340, 182 and 103** cells per perturbation at the 25th, 50th and 75th
ICC percentiles — a **3.3x spread in the actual advice**, where the cells-only
model gave one number at all three. The test that asserted the allocation does
not depend on ICC was rewritten, not deleted: it now guards `--cells-only`.

### 2. Three recommendations is not an answer, so `plan` prints the regret

For a 52,215 cell-equivalent budget at cost ratio 500, what each choice
realises if another ICC turns out to be the truth, as a percentage of what the
planner would have advised had it known:

| you choose | true 25th | true median | true 75th | worst case |
|---|---|---|---|---|
| 25th pct (m = 342) | 100.0% | 92.5% | 81.4% | 81.4% |
| **median (m = 187)** | 91.9% | **100.0%** | 95.2% | **91.9%** |
| 75th pct (m = 107) | 73.6% | 94.7% | 100.0% | 73.6% |

**The median is the minimax choice**, at 91.9% worst case against 81.4% and
73.6%. So "follow the median" stops being a convention and becomes a decision
with a number behind it.

### 3. Norman's own 385 cells per perturbation is optimal at a plausible price

Inverting `m*`, 385 cells per perturbation is exactly optimal if a perturbation
costs about **2,240 cells' worth**. That is a plausible price. So the people
who designed that screen may simply have been in a different cost regime, and
were not making a mistake.

Which means the gain from re-allocating is **entirely a function of the cost
ratio**. Same money, a 59 × 385 default against the cost-aware optimum:

| a perturbation costs | cost-aware optimum | n_eff gain |
|---|---|---|
| 100 cells | 158 × 81 | **+72.7%** |
| 500 cells | 76 × 187 | +11.5% |
| 1,000 cells | 65 × 257 | +2.7% |
| 2,238 cells | 59 × 385 | **0.0%** |

So there is no headline multiple to quote, and any figure that was quoted from
the cells-only model was an artefact of pricing perturbations at zero. The
honest sentence is: **how much you gain depends on what a perturbation costs
you — up to about 70% if constructs are cheap, nothing if they are expensive.
The tool's job is to tell you which regime you are in.**

Two notes on reproducing the numbers above. The implementation is a grid
search, not the closed form, because the closed form stops applying the moment
a floor or a cap binds and because `K` and `m` are whole numbers; the closed
form is kept as the test oracle. The two agree to the integer rounding — at a
100,000 cell-equivalent budget and ratio 500 the closed form gives
`m* = 182, K* = 146.6, n_eff = 7,227` and the grid gives `K = 147, m = 180,
n_eff = 7,224`, a 0.04% difference — but the grid's `m` can sit a few cells
either side of `m*`, because buying a whole extra perturbation is sometimes
worth more than the last few cells of depth. And the allocation is optimal for
effective sample size, which is a statistical-power quantity; whether it buys
model accuracy is tested separately below.

## How big a pilot does the ICC need? At least 30 perturbations, and depth does not substitute

**Command:** `python scripts/17_pilot_icc_convergence.py` →
`results/pilot_icc/{summary.md,convergence.csv,pilot_icc.png}`.

`plan` refuses to run without an ICC and tells the user to measure one from a
pilot. That advice was unquantified until now, and it matters, because
`m* ∝ 1/sqrt(ICC)`: an ICC wrong by a factor of two moves the recommended depth
by about 1.4x.

400 pilots were drawn from Norman 2019 — 5 library sizes × 4 depths × 20 seeds
— with the 2,000 most variable genes re-selected inside each pilot, as a real
pilot would have to. Two separate problems came out.

**Precision needs perturbations, not cells.** The 10th–90th percentile of the
measured ICC lies inside a factor of two of the full-data 0.0149 only from
about **30 perturbations** upward. Depth does not substitute: a 30 × 25 pilot
(750 cells) passes where a 10 × 200 pilot (2,000 cells) fails.

**And the estimate is biased by the pilot's own design.** Few perturbations
biases ICC down hard — at 10 perturbations it lands at 0.32–0.63x of the truth.
Independently, sequencing the pilot deeper also biases it down, from 1.08x at
25 cells each to 0.86x at 200 (at 100 perturbations). That second one is
self-reinforcing, since a lower ICC raises `m*`: **a deep pilot recommends a
deep screen, and a shallow pilot recommends a shallow one.** The planner cannot
detect this from the pilot alone.

The practical advice, now with a number behind it: **at least 50 perturbations**
(where the bias is within a few percent), read the answer as a range, and run
the pilot at roughly the depth you intend to run the screen. The full table and
the assumptions are in [`effective-n-method.md`](effective-n-method.md).

## Does allocating for effective sample size buy model accuracy? Yes, on one dataset, for two linear baselines

**Command:** `python scripts/16_allocation_vs_quality.py` →
`results/allocation_quality/{results.json,per_arm.csv,per_seed.csv,allocation_quality.png}`.
**Rule fixed in advance:** [`PREREG_allocation_vs_quality.md`](PREREG_allocation_vs_quality.md),
committed before any model was fitted. The verdict below is computed from that
file by the script; `--rejudge` re-applies it to the saved scores without
refitting.

Everything above is about *statistical power*. `effective-n-method.md` says
plainly that n_eff "is not a learning-theoretic quantity", so whether a dataset
allocated for n_eff trains a better model is a separate and open question.

Twelve arms, each a `(K perturbations x m cells)` subsample of Norman's
176-perturbation training pool, 10 seeds each, scored on one fixed set of 60
held-out perturbations against one fixed pair of anchors. 500 control cells,
the same cells in every arm, so control cannot explain anything.
`assert_no_leakage` runs on every arm and every seed.

**The noise floor first, as the rule requires: pooled seed-to-seed
sd = 0.0345, so 2·sd = 0.069.** Nothing smaller than that is a difference.

### The result

| | |
|---|---|
| **A** — six arms, ~16,000 cells each, n_eff spread 2.8x | Spearman(predicted n_eff, score) = **1.000** [1.000, 1.000]; A1 − A6 = **+0.416**, six times the floor. **PASSES** |
| **B1 vs B2** — n_eff matched to 0.2%, B1 has 1.84x the perturbations, B2 has 2.71x the cells | difference **+0.034**, *inside* the floor. **Supports n_eff** |
| **B3 vs B4** — breadth and n_eff agree, cell count disagrees | **+0.111**; rules the cell-count explanation **out** |
| **C** — lab default 59×385 vs cost-aware optimum 76×187, same 52,215 cell-equivalents | **+0.112**, outside the floor |

Across all twelve arms, `score ~ log(n_eff)` gives **R² = 0.964**. Breadth alone
gives 0.917. **Raw cell count gives Spearman −0.29** — training cells range from
8,750 to 26,400 across these arms and do not order the scores at all. B1 learns
from 8,750 cells and beats B4's 26,400 by 0.080.

So under the pre-registered rule, A passes and B supports n_eff, and a
performance claim is permitted. The claim is: **on Norman 2019, with two linear
baselines, under perturbation-held-out splits, predicted effective sample size
ordered model accuracy and raw cell count did not.**

### What this does not say

- **One dataset, two linear baselines.** Norman 2019 is CRISPRa in K562. A
  second dataset is the obvious follow-up and its absence is a limit, not a
  footnote. No foundation model was run; none of this says anything about them.
- **n_eff and breadth are hard to separate, and only one comparison separates
  them here.** At a fixed cell budget n_eff is strictly increasing in K, so
  Experiment A cannot distinguish them at all — which is why it is not the
  evidence. B1 vs B2 is the only pair that can, and its result is "the gap is
  inside the noise floor", which is a failure to reject n_eff rather than a
  demonstration of it. Its point estimate (+0.034) leans slightly toward
  breadth. A properly powered version of that single comparison is the
  experiment this section most needs.
- **The bridge is empirical.** n_eff is still not a learning-theoretic
  quantity. What was shown is that it predicted accuracy here, not that it must.

### The pre-registered expectation for C was wrong, in the flattering direction

§2.6 of the brief said of Experiment C: *"Pre-registered expectation: this is
probably too small to detect."* It was detectable, at +0.112 against a floor of
0.069. Being wrong in the direction that favours the tool deserves more
scepticism than being wrong the other way, so:

The measured gap is **larger than the n_eff trend alone predicts**. A +11.5%
n_eff gain should move the score by about +0.044 on the fitted curve; the
measured +0.112 comes from `C_default` sitting 0.041 *below* its n_eff
prediction and `C_optimum` 0.026 above. Both residuals are within the fit's
scatter (sd 0.024), so this is not a second finding — but it does mean C's
**magnitude** should be read as "detectable and in the predicted direction",
not as a calibrated effect size. Note also that C_optimum and C_default differ
in breadth (76 vs 59) as well as n_eff, so C is not a clean test of n_eff
either; it is a test of the *recommendation*, which is what a user actually
faces.

What C does establish cleanly is the practical point: **at the same cost, the
cost-aware allocation scored higher while buying 37% fewer cells** (14,212
against 22,715).
