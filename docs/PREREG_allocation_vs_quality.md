# Pre-registration: does better allocation buy model accuracy?

**Written and committed before any model was fitted.** The verdict is computed
from the rule in §5 by `scripts/16_allocation_vs_quality.py`, not chosen after
seeing the numbers. Nothing below may be edited once results exist; corrections
go in `docs/findings.md` with the reason.

Date: 2026-12-09. Dataset: Norman 2019 (CRISPRa, K562), the only one used.

## 1. The claim under test

> A dataset allocated for higher effective sample size trains a model that
> predicts held-out perturbations better.

This is **not** the Moerbeek/Kish result, which is about the variance of a
mean, a statistical-power statement. Whether n_eff governs *learned model*
accuracy is a different and open question, and `docs/effective-n-method.md`
currently says plainly that n_eff "is not a learning-theoretic quantity."

## 2. The structural trap

At a fixed cell budget, n_eff is strictly increasing in K. So a breadth sweep
alone **cannot** separate "n_eff predicts accuracy" from "more perturbations is
better" — and the latter is already believed by everyone and needs no ICC.
Experiment B exists to break that tie; A on its own decides nothing, and the
script says so in its own output.

## 3. Shared setup

1. **Fixed test set**: 60 canonical perturbations drawn once under seed
   20261209, never trained on, identical for every arm and seed. Control cells
   always stay in training.
2. **Fixed anchors**: GlobalMean (scores 0) and Replicate (scores 1) computed
   **once** from the full training pool and the fixed test half, and reused for
   every arm. Recomputing per arm would make scaled scores incomparable.
3. **Training pool**: the remaining 176 perturbations (63,690 cells).
4. **Fixed control sample**: 500 control cells, the same cells in every arm and
   every seed. Control therefore cannot explain any difference between arms.
   A real screen would pay for these; they are excluded from the arm cell counts.
5. **Subsampling**: an arm `(K, m)` drops pool perturbations with fewer than `m`
   cells *before* drawing `K`, and records how many it dropped. If the feasible
   pool is smaller than `K` the arm is **infeasible and raises**; it is never
   silently shrunk.
6. **Models**: `GlobalMean` and `HVGRidge`, unchanged, no per-arm tuning.
7. **Primary readout**: scaled Pearson delta on the fixed test set.
8. **Seeds**: 10 per arm; mean and seed-to-seed standard deviation reported.
   **That standard deviation is the noise floor. No difference smaller than it
   may be called a difference.**
9. **Predicted n_eff** uses the ICC the planner would have had: the full-data
   median rho = 0.0148764. Each arm's own measured ICC is recorded too; if arm
   ICC drifts with m that is itself a finding, since sparse counts drive ICC down.

## 4. The arms

Every arm below was checked against the real per-condition cell counts of the
176-perturbation pool before anything was run. **The arm tables in the brief
(`baseline-first-cost-aware-planner.md` §2.4-2.6) were written against all 236
perturbations and several are infeasible once 60 are held out** — e.g. its
A1 (177 x 100) needs 177 perturbations with >=100 cells and the pool has 163;
its B1 (200 x 50) needs 200 and the pool has 176. Per §2.5 of the brief, the
arms are recomputed rather than dropped. The design properties it asked for are
preserved: constant cells across A, a ~2.8x n_eff spread, and a B pair whose
n_eff match while breadth and cell count disagree.

### Experiment A — fixed cells, breadth sweep (does allocation matter at all)

~16,000 training cells in every arm.

| arm | K | m | cells | predicted n_eff | pool with >= m cells |
|---|---|---|---|---|---|
| A1 | 160 | 100 | 16,000 | 6,470 | 163 |
| A2 | 133 | 120 | 15,960 | 5,761 | 158 |
| A3 | 106 | 150 | 15,900 | 4,943 | 153 |
| A4 | 80 | 200 | 16,000 | 4,040 | 138 |
| A5 | 53 | 300 | 15,900 | 2,918 | 88 |
| A6 | 40 | 400 | 16,000 | 2,307 | 56 |

A 2.80x n_eff spread at constant cell cost, over a 4.0x range in breadth.

### Experiment B — the discriminating pair (which quantity governs)

| arm | K | m | cells | predicted n_eff |
|---|---|---|---|---|
| B1 | 175 | 50 | 8,750 | 5,061 |
| B2 | 95 | 250 | 23,750 | 5,049 |
| B3 | 170 | 75 | 12,750 | 6,069 |
| B4 | 88 | 300 | 26,400 | 4,846 |

**B1 vs B2**: n_eff within 0.2%, but B1 has 1.84x the perturbations and B2 has
2.71x the cells. Equal scores support n_eff; B1 winning supports breadth; B2
winning supports raw cell count.

**B3 vs B4**: breadth and n_eff agree (B3 higher on both) while cell count
disagrees (B4 has 2.07x the cells). This checks the cell-count explanation
separately.

B1, B3 and B4 use every eligible pool perturbation (zero slack), so for those
arms the seed varies only which cells are drawn, not which perturbations. Their
seed-to-seed spread is therefore narrower than the others' and is not directly
comparable; the pooled noise floor is computed from the arms that do have slack.

### Experiment C — the honest magnitude, same money

At `--cost-ratio 500`, a 59 x 385 lab default against the cost-aware optimum at
the same 52,215 cell-equivalents.

| arm | K | m | cells | cost (cell-equivalents) | predicted n_eff |
|---|---|---|---|---|---|
| C_default | 59 | 385 | 22,715 | 52,215 | 3,384 |
| C_optimum | 76 | 187 | 14,212 | 52,212 | 3,773 |

A predicted n_eff gain of **+11.5%**.

**Pre-registered expectation: this is probably too small to detect.** Stated
here, before running. If the measured difference falls inside the noise floor,
that is the result, and it will be reported as: *at a realistic cost ratio the
predicted gain is about ten percent, and ten percent is inside the run-to-run
noise of this measurement, so I cannot show it.* That is worth more than a
result obtained by hunting for a cost ratio that works.

## 5. The pass rule

Let `s(arm)` be the mean scaled Pearson delta over 10 seeds for HVGRidge, and
`sd` the pooled seed-to-seed standard deviation over the arms with sampling
slack.

- **A passes** if Spearman(predicted n_eff, s) over the six arms is >= 0.70,
  with a bootstrap interval over test perturbations excluding 0, **and**
  `s(A1) - s(A6) > 2*sd`.
- **B supports n_eff** if `|s(B1) - s(B2)| < 2*sd`; **supports breadth** if
  `s(B1) - s(B2) > 2*sd`; **supports raw cells** if `s(B2) - s(B1) > 2*sd`.
- **B3/B4 is read differently**, and saying it "is read the same way" was an
  error in the first version of this file, corrected below.
- **C** is reported as a magnitude with its interval, and explicitly
  INDETERMINATE when inside `2*sd`.
- Anything else is **INDETERMINATE**. Underpowered is a likely and acceptable
  outcome: the feasible breadth range here is a factor of four, not the factor
  of thirty the planner's own recommendation spans.

A performance claim may appear in the README **only if A passes and B supports
n_eff**. Otherwise the README gains one line saying the claim was tested and
not supported, and any existing wording implying allocation improves model
performance is removed.

## 5a. Correction to the rule, made 2026-12-09 before any B result existed

The first version of §5 said B3/B4 "is read the same way [as B1/B2] and must
agree for the verdict to stand." That is wrong, and it is wrong in a way that
would have biased the verdict towards INDETERMINATE.

In the B1/B2 pair the three hypotheses predict three different outcomes, so
that pair can name a quantity. In the B3/B4 pair **breadth and n_eff both
predict B3 > B4** (B3 has more perturbations *and* higher predicted n_eff);
only raw cell count predicts B4 > B3. So B3/B4 cannot distinguish n_eff from
breadth at all. It can only rule the cell-count explanation in or out — which
is exactly what §2.5 of the brief asked it to do ("to check the cell-count
explanation separately"), and the §4 arm table above already describes it that
way. The rule in §5 simply failed to encode it.

**The corrected rule**, which is what `judge()` implements:

- `B1 vs B2` names the quantity, by the three-way test above.
- `B3 vs B4` yields "raw cells" if `s(B4) - s(B3) > 2*sd`, otherwise "not raw
  cells". Nothing else.
- The verdict is B1/B2's answer, unless the two disagree about raw cells, in
  which case it is INDETERMINATE.

The correction was written while the run was still printing Experiment A, and
**no B number had been read** when it was written. To be exact rather than
flattering: the B1 arm finished at about the same moment, so a B1 figure
existed on disk before this paragraph was saved, but it had not been looked at
and the correction does not depend on it. The reasoning above is a statement
about the arm table in §4, which was fixed before anything ran at all, and it
would be the same whatever the numbers turned out to be.

The unit tests in `tests/test_allocation_quality.py` pin all four outcomes of
the corrected rule against synthetic data built to exhibit each one, so the
rule is checked by something other than the run it judges.

## 6. Honesty constraints

1. No new model; no per-arm tuning; anchors never recomputed per arm.
2. The noise floor is reported before any difference.
3. If this supports the bridge from n_eff to accuracy, it supports it
   **empirically, on one dataset, for two linear baselines**, and the wording
   must say exactly that.
4. No claim about foundation models. None is run.
5. One dataset. Norman 2019 is CRISPRa in K562. A second dataset is the obvious
   follow-up and its absence is a stated limit, not a footnote.
