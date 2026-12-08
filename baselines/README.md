# Baselines: five published ways to pick the model size when text is scarce

The test: for every setting (step budget, unique tokens) whose best width d* lies inside the tested widths, each rule predicts d*; the score is the mean error in octaves, |log2(predicted / measured)|. Measured d* is the vertex of a parabola in log width through the best width and its two neighbours, each width at its own best learning rate. Numbers come from runs/rules.json (analysis/rules.py).

| # | Rule | Source | What it predicts here | How it is scored |
|---|---|---|---|---|
| 1 | Data-constrained scaling law: repeated tokens and excess parameters lose value but never hurt | Muennighoff et al. 2023 (arXiv:2305.16264) | at a fixed step budget, the widest model is best | predicted d* = widest tested width |
| 2 | Compute-optimal 20 tokens per parameter, applied to unique tokens | Hoffmann et al. 2022 (arXiv:2203.15556) | non-embedding parameters = unique tokens / 20 | d* from 36.4 d^2 = U / 20 |
| 3 | Repeated-token cost law: extra loss 0.0203 z^1.07 bits per byte, z = (R-1) N / U | What Is a Repeated Token Worth? 2026 (arXiv:2610.05591) | each width's fresh-data loss plus the cost term; d* = its minimum | published coefficient, N = non-embedding parameters, our fresh-data loss at the same step budget |
| 4 | Additive overfitting penalty on top of a Chinchilla law | Lovelace et al. 2026 (arXiv:2605.01640) | a finite best size under repetition | same form as rule 3 with the coefficient refit on our losses (one number); the exact published form is not reproduced here |
| 5 | Hyperparameters retuned per size and epoch count before choosing the size | Baron et al. 2026 (arXiv:2610.37842) | comparisons are fair only at each width's own tuned learning rate | used as the protocol: every width is compared at its best learning rate, and cells whose best rate sits at the grid edge are flagged |

Plain extra row: the epochs-only rule fitted here, d* = a R^b, fit on the 488-step budget and applied to the 122-, 244- and 1,464-step budgets.

Measured scores are in Table 2 of the paper.
