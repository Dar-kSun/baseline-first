# How large must a pilot be for its ICC to be stable?

Command: `python scripts/17_pilot_icc_convergence.py`. 400 pilots drawn from Norman 2019.

Reference: the full dataset, 91,205 cells in 237 conditions, median per-gene ICC over 2,000 genes = **0.0148764**.

Criterion fixed before looking: the 10th-90th percentile of the median ICC across seeds must lie inside a factor of two of that reference.

| pilot | cells | mean ICC | mean / full | 10th-90th pct | as a ratio | within 2x |
|---|---|---|---|---|---|---|
| 10 x 25 | 250 | 0.00472 | 0.32x | 0.00000 - 0.00838 | 0.00x - 0.56x | no |
| 10 x 50 | 500 | 0.00936 | 0.63x | 0.00494 - 0.01386 | 0.33x - 0.93x | no |
| 20 x 25 | 500 | 0.01098 | 0.74x | 0.00707 - 0.01663 | 0.48x - 1.12x | no |
| 30 x 25 | 750 | 0.01325 | 0.89x | 0.00942 - 0.01663 | 0.63x - 1.12x | yes |
| 20 x 50 | 1,000 | 0.01183 | 0.80x | 0.00764 - 0.01540 | 0.51x - 1.03x | yes |
| 10 x 100 | 1,000 | 0.00784 | 0.53x | 0.00496 - 0.01359 | 0.33x - 0.91x | no |
| 50 x 25 | 1,250 | 0.01524 | 1.02x | 0.01196 - 0.01891 | 0.80x - 1.27x | yes |
| 30 x 50 | 1,500 | 0.01283 | 0.86x | 0.00822 - 0.01600 | 0.55x - 1.08x | yes |
| 10 x 200 | 2,000 | 0.00690 | 0.46x | 0.00376 - 0.01007 | 0.25x - 0.68x | no |
| 20 x 100 | 2,000 | 0.01062 | 0.71x | 0.00752 - 0.01466 | 0.51x - 0.99x | yes |
| 50 x 50 | 2,500 | 0.01528 | 1.03x | 0.01285 - 0.01814 | 0.86x - 1.22x | yes |
| 100 x 25 | 2,500 | 0.01610 | 1.08x | 0.01428 - 0.01754 | 0.96x - 1.18x | yes |
| 30 x 100 | 3,000 | 0.01243 | 0.84x | 0.00991 - 0.01602 | 0.67x - 1.08x | yes |
| 20 x 200 | 4,000 | 0.00934 | 0.63x | 0.00607 - 0.01303 | 0.41x - 0.88x | no |
| 100 x 50 | 5,000 | 0.01603 | 1.08x | 0.01487 - 0.01717 | 1.00x - 1.15x | yes |
| 50 x 100 | 5,000 | 0.01327 | 0.89x | 0.00949 - 0.01639 | 0.64x - 1.10x | yes |
| 30 x 200 | 6,000 | 0.01019 | 0.68x | 0.00781 - 0.01303 | 0.52x - 0.88x | yes |
| 50 x 200 | 10,000 | 0.01082 | 0.73x | 0.00853 - 0.01296 | 0.57x - 0.87x | yes |
| 100 x 100 | 10,000 | 0.01513 | 1.02x | 0.01374 - 0.01662 | 0.92x - 1.12x | yes |
| 100 x 200 | 20,000 | 0.01285 | 0.86x | 0.01101 - 0.01415 | 0.74x - 0.95x | yes |

## What this says

The smallest pilot meeting the criterion is **30 perturbations x 25 cells = 750 cells**.
