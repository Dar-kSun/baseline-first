# SPEC — make the planner cost-aware, then test whether allocation buys accuracy

Status: not implemented. This document is the brief. Written 2026-12-09, replacing
`baseline-first-does-allocation-help.md` (which had the right second half and the
wrong objective in its first half — read this one).

Target repo: `baseline-first` (HEAD `bbd4fd1`). Laptop, no GPU, no new data.
Part 1 is arithmetic and a CLI change. Part 2 uses Norman 2019, already bundled.

## 0. Context for the implementing agent

Read `CLAUDE.md`, `docs/effective-n-method.md`, `docs/findings.md` and
`baseline_first/plan.py` in full first.

**The repo currently has a missing term, not a finding.** `plan` maximises Kish
effective sample size subject to a budget measured in **cells only**:
`C = K*m`. Under that cost model the optimum always collapses onto the depth
floor, which is why `tests/test_plan.py` contains
`test_the_optimum_sits_at_the_depth_floor_you_supply`. That is an artefact of
pricing a perturbation at zero, and it makes the tool unable to answer the
question users actually ask: **how many cells per perturbation?**

**The answer is a known result and must be cited, not claimed.** Minimising the
variance of the mean under a cost constraint is exactly maximising Kish n_eff
(`Var = sigma_total^2 / n_eff`), and the optimum is:

    m* = sqrt( (c_pert / c_cell) * (1 - rho) / rho )

Moerbeek, M., Van Breukelen, G. J. P., Berger, M. P. F., & Ausems, M. (2003).
*Optimal Sample Sizes in Experimental Designs With Individuals Nested Within
Clusters.* Understanding Statistics, 2(3), 151-175, Equation 9. The line goes back
to Raudenbush (1997) and to Cochran and Kish before that. The paper also notes
that **the budget does not affect m\*; it only sets the number of clusters.**

Related prior art that must also be cited: **scPower** (Schmid et al., Nature
Communications 12, 2021) optimises samples, cells per sample and reads per cell
under a budget for single-cell DE and eQTL, and reports that shallow sequencing of
many cells beats deep sequencing of few. It does **not** cover CRISPR perturbation
screens and says so: "other applications might result in very different optimal
experimental designs."

So the repo's contribution is the **setting** (perturbation screens), the **ICC
measured from the user's own pilot** rather than literature priors, and the
**tooling**. Say exactly that in the README and nothing wider.

Honest beats impressive. Pre-register §2.6 and §3.5 before fitting anything.
Report a null as loudly as a win.

---

# PART 1 — the cost-aware planner

## 1.1 The cost model

Replace the cells-only budget with:

    C = K * (c_pert + m * c_cell)

- `c_pert` — cost of bringing one perturbation into the screen: guide synthesis,
  cloning, library QC, a well. Everything paid once per condition.
- `c_cell` — cost of one cell: capture, library, sequencing.

Then `m* = sqrt((c_pert/c_cell) * (1-rho)/rho)` and
`K* = C / (c_pert + m* * c_cell)`.

## 1.2 CLI

Three ways to express the cost, and **no default**:

```
baseline-first plan --money 50000 --cost-per-cell 0.55 --cost-per-perturbation 275
baseline-first plan --cells 100000 --cost-ratio 500
baseline-first plan --cells 100000 --cells-only
```

- `--cost-per-perturbation` pairs with the existing `--money`/`--cost-per-cell`.
- `--cost-ratio R` is unit-free: a perturbation costs as much as R cells. Labs
  know this more readily than two absolute prices.
- `--cells-only` is the current behaviour, kept for reproducing published numbers.
  It must print, every time: *"a perturbation is priced at zero, so the optimum is
  your depth floor by construction. Give --cost-ratio for a real optimum."*
- **Refuse** if none of the three is given. Message in the repo's existing voice:
  *"the optimal cells per perturbation depends on what a perturbation costs
  relative to a cell. There is no universal value, so give --cost-ratio, or
  --cost-per-perturbation with --cost-per-cell, or --cells-only to reproduce the
  old cells-only model."*

## 1.3 Implementation

Keep the grid search as the implementation and use the closed form only as a
**test oracle** — the same pattern as the existing
`test_matches_brute_force_grid_search`. The closed form stops applying the moment
any constraint binds (`--min-cells-per-perturbation`, `--max-perturbations`,
`--max-cells-per-perturbation`), and constraints bind often.

Round m to integers by evaluating `floor(m*)` and `ceil(m*)` and keeping the
better. Clamp to the floor and any caps, and say in the output when a constraint
is what chose the answer rather than the optimum.

## 1.4 A consequence worth noticing

Today the allocation is identical at all three ICC percentiles — there is a test
saying so (`test_the_allocation_does_not_depend_on_icc_but_n_eff_does`). **With
the cost term, the recommendation itself moves with ICC.** At `--cost-ratio 500`:

| ICC percentile | ICC | optimal cells/perturbation |
|---|---|---|
| 25th | 0.00431 | 340 |
| median | 0.01488 | 182 |
| 75th | 0.04463 | 103 |

A 3.3x spread in the actual advice. That test must be rewritten, not deleted, and
the change recorded in `docs/findings.md`.

## 1.5 So which percentile does the user follow? Compute the regret.

Three different recommendations is not an answer. Add a **regret table**: for each
candidate depth, the n_eff it would realise if each ICC were the true one, as a
percentage of the best achievable under that ICC.

Worked example to assert against — budget 52,215 cell-equivalents,
`--cost-ratio 500`, Norman's ICC quartiles:

|  choose m from | true ICC 25th | true median | true 75th |
|---|---|---|---|
| 25th (m=340) | 100.0% | 93.1% | 81.9% |
| **median (m=182)** | 90.7% | **100.0%** | 95.5% |
| 75th (m=103) | 71.8% | 93.9% | 100.0% |

**The median choice is the minimax choice:** worst case 90.7%, against 81.9% and
71.8%. So "follow the median" stops being convention and becomes a decision with
a number behind it. Print the worst-case column and name the minimax row.

## 1.6 Pre-registered checks for Part 1

Commit these before implementing:

- `c_pert = 0` reproduces today's answer exactly (the depth floor). Non-negotiable
  backwards-compatibility test.
- Grid search equals the closed form, to the rounding, whenever no constraint
  binds. At rho = 0.0148764 and ratio 500, both give **m = 182**; at budget
  100,000 cell-equivalents, **K = 147**, **n_eff = 7,227**.
- `rho -> 0` drives m* to the depth cap (with no clustering, depth is free
  information); `rho -> 1` drives it to the floor. Both must be tested, and the
  degenerate cases must not divide by zero.
- `sqrt((1-rho)/rho) = 8.1376` at Norman's median ICC, so
  **m\* = 8.14 * sqrt(cost ratio)**. Spot-check: ratio 100 -> 81, ratio 1,000 ->
  257, ratio 2,238 -> 385.
- The regret table in §1.5 reproduces to one decimal place.

## 1.7 The uncomfortable number this produces, and it goes in findings.md

**Norman's actual 385 cells per perturbation is optimal if a perturbation costs
about 2,240 cells' worth.** That is a plausible price. So the people who designed
that screen may have been right, and the repo's current "3.9x more effective
sample size for the same budget" headline is an artefact of pricing perturbations
at zero.

Recompute the headline honestly at several cost ratios, same money, against a
59 x 385 default:

| c_pert (in cells) | cost-aware optimum | n_eff gain |
|---|---|---|
| 100 | 158 x 81 | +72.7% |
| 500 | 76 x 182 | +10.7% |
| 1,000 | 65 x 257 | +2.7% |
| 2,238 | 59 x 385 | 0.0% |

**The gain is entirely a function of the cost ratio, and vanishes at Norman's
implied ratio.** This must replace the 3.9x figure in the README, on the site and
in any pitch. The honest sentence is: *"how much you gain depends on what a
perturbation costs you — up to 70% if constructs are cheap, nothing if they are
expensive. The tool's job is to tell you which regime you are in."*

That is a better product sentence than 3.9x, because it is survivable.

## 1.8 Also update

- `--export-methods` must state the cost model, both cost inputs, the ICC and its
  source, and cite Moerbeek et al. 2003.
- The saturation figure gains the cost-aware optimum marked, and a second panel of
  m* against cost ratio at the three ICCs.
- `docs/effective-n-method.md` gains a sixth entry under "Where it breaks": **how
  large a pilot must be for the ICC estimate to be stable.** It is currently
  absent and it is load-bearing for the pilot pitch. Settle it with a subsampling
  experiment: draw pilots of (10, 20, 30, 50, 100) perturbations x (25, 50, 100,
  200) cells from Norman, re-measure the median ICC at 20 seeds each, and report
  the smallest pilot whose ICC interval excludes a factor-of-two error against the
  full-data 0.0148764. Report it even if the answer is "bigger than anyone would
  run as a pilot", because then the pilot pitch has to change.

---

# PART 2 — does better allocation buy model accuracy?

Neither Moerbeek nor scPower tests this: both are about statistical power, not
learned models. This half is genuinely open and genuinely his.

## 2.1 The claim under test

> "A dataset allocated for higher effective sample size trains a model that
> predicts held-out perturbations better."

## 2.2 The structural trap — read before designing

**At a fixed cell budget, n_eff is strictly increasing in K.** So a breadth sweep
cannot distinguish "n_eff predicts accuracy" from "more perturbations is better",
and the second is something everyone already believes and that needs no ICC. The
spec therefore runs three experiments, and C is the one that decides anything.

## 2.3 Shared setup

1. **Fixed test set, chosen once:** 60 of Norman's canonical perturbations held
   out under a fixed seed, never trained on, identical for every arm. Control
   cells stay in training, as `evaluate.py` already enforces.
2. **Fixed anchors:** GlobalMean (0) and Replicate (1) computed once from the full
   data and reused everywhere. Recomputing per arm makes scaled scores
   incomparable.
3. **Training pool:** the remaining ~177 perturbations.
4. **Subsampling:** an arm `(K, m)` drops perturbations with fewer than m cells
   *before* drawing K, and records how many were dropped. If the feasible pool is
   under K the arm is infeasible and is reported as such, never silently shrunk.
5. **Models:** `GlobalMean` and `HVGRidge`, unchanged, no per-arm tuning.
6. **Primary readout:** scaled Pearson delta on the fixed test set.
7. **Seeds:** 10 per arm. Report the mean and the seed-to-seed standard
   deviation. **That standard deviation is the noise floor, and no difference
   smaller than it may be called a difference.**
8. **Predicted n_eff** uses the ICC the planner would have had: the full-data
   median, rho = 0.0148764. Record each arm's own measured ICC too — if arm ICC
   drifts with m, that is itself a finding, since sparse counts drive ICC down.

## 2.4 Experiment A — fixed cells, breadth sweep (does allocation matter at all)

~17,700 training cells in every arm:

| arm | K | m | cells | predicted n_eff |
|---|---|---|---|---|
| A1 | 177 | 100 | 17,700 | 7,158 |
| A2 | 150 | 118 | 17,700 | 6,480 |
| A3 | 118 | 150 | 17,700 | 5,503 |
| A4 | 88 | 200 | 17,600 | 4,444 |
| A5 | 59 | 300 | 17,700 | 3,249 |
| A6 | 44 | 400 | 17,600 | 2,538 |

A 2.8x n_eff spread at constant cell cost. Report scaled Pearson delta against
n_eff with the seed band. State in the output, not only in a comment, that A
cannot establish that n_eff is the governing quantity.

## 2.5 Experiment B — the discriminating pair (which quantity governs)

| arm | K | m | cells | predicted n_eff |
|---|---|---|---|---|
| B1 | 200 | 50 | 10,000 | 5,784 |
| B2 | 110 | 350 | 38,500 | 6,218 |

B1 has 1.8x the perturbations, B2 has 3.9x the cells, and their n_eff differ by
7.5%. So: **equal scores support n_eff; B1 winning supports breadth; B2 winning
supports raw cell count.** Add a second pair, `(237, 75)` n_eff 8,461 against
`(100, 300)` n_eff 5,507, where breadth and n_eff agree and cell count disagrees,
to check the cell-count explanation separately.

Verify from the real per-condition cell counts that B1 (200 conditions with >=50
cells) and B2 (110 with >=350) are feasible **before** running. If B2 is not,
lower m until it is and recompute the table rather than dropping the arm.

## 2.6 Experiment C — the honest magnitude, same money

The comparison a user faces: a lab default against the cost-aware optimum at the
same **cost**, not the same cells. At `--cost-ratio 500`, from §1.7: default
59 x 385 against optimum 76 x 182, a predicted n_eff gain of **+10.7%**.

**Pre-registered expectation: this is probably too small to detect.** Say so
before running. Report the measured difference against the noise floor whatever it
is, and if it is inside the floor, that is the result: *"at a realistic cost ratio
the predicted gain is about ten percent, and ten percent is inside the run-to-run
noise of this measurement, so I cannot show it."* That sentence is worth more than
a result obtained by hunting for a ratio that works.

## 2.7 Pre-registered pass rule — commit before fitting

Let `s(arm)` be the mean scaled Pearson delta over 10 seeds and `sd` the pooled
seed-to-seed standard deviation.

- **A passes** if Spearman(predicted n_eff, s) across the six arms is >= 0.70 with
  a bootstrap interval over test perturbations excluding 0, **and**
  `s(A1) - s(A6) > 2*sd`.
- **B supports n_eff** if `|s(B1) - s(B2)| < 2*sd`; **supports breadth** if
  `s(B1) - s(B2) > 2*sd`; **supports raw cells** if `s(B2) - s(B1) > 2*sd`.
- **C is reported as a magnitude with its interval**, and explicitly as
  INDETERMINATE when inside `2*sd`.
- Anything else is **INDETERMINATE**. Underpowered is a likely and acceptable
  outcome; the available breadth range is a factor of four, not the factor of
  thirty the planner's own recommendation implies.

The verdict is computed by code from this rule, with the rule committed first —
the pattern that made binderkit's Study 4 credible.

## 2.8 What to write where

- `scripts/16_allocation_vs_quality.py` — all three experiments, writing
  `results/allocation_quality/{results.json,per_arm.csv,per_seed.csv}` and a
  figure of scaled score against n_eff with the noise band drawn.
- `docs/findings.md` — the verdict, the pre-registered rule, the limits. If
  INDETERMINATE or refuted, say so **in the section title**.
- `tests/test_allocation_quality.py` — no test perturbation ever enters training
  (assert via the existing `assert_no_leakage`); an infeasible arm raises rather
  than shrinks; anchors identical across arms.
- `README.md` — a performance claim appears only if A passes **and** B supports
  n_eff. Otherwise add one line saying the claim was tested and not supported, and
  **remove any existing wording implying allocation improves model performance.**

## 2.9 Honesty constraints

1. No new model; no per-arm tuning; anchors never recomputed per arm.
2. Report the noise floor before any difference.
3. `effective-n-method.md` already says n_eff "is not a learning-theoretic
   quantity." If this experiment supports the bridge, it supports it
   **empirically, on one dataset, for two linear baselines** — the wording must
   say exactly that.
4. No claim about foundation models. None is run.
5. One dataset. Norman 2019 is CRISPRa in K562. A second dataset is the obvious
   follow-up and its absence is a stated limit, not a footnote.
6. Do not claim the optimal-allocation result. Cite Moerbeek et al. 2003 and
   scPower, and state the contribution as setting, measured ICC and tooling.

## 3. Order of work

1. Part 1 §1.1-1.3 — the cost term and the CLI. Everything else depends on it.
2. §1.6 — the pre-registered checks, including the `c_pert = 0` regression.
3. §1.7 — recompute the headline and **replace the 3.9x figure everywhere**,
   including the site copy if it is in this repo.
4. §1.5 — the regret table.
5. §1.8 — the pilot-size ICC convergence experiment. This gates the pilot pitch.
6. Part 2 — the accuracy experiments, last, because they are the most likely to
   come back INDETERMINATE and the least likely to change the product.
