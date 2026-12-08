# Research direction

- Question (one sentence): At a fixed number of unique tokens, which width gives the lowest loss, and how does that width grow with unique tokens?
- One-sentence result: at a fixed step budget the best width grows faster than the unique tokens (23 at 62k, 39 at 125k, 116 at 250k unique tokens for 1M tokens seen), and across a 12-fold range of step budgets it depends mainly on the epoch count.
- Findings (numbers from runs/best_width.json and runs/rules.json; 761 reused runs plus 12 new; every width at its own best learning rate):
  - 488 steps (1M tokens seen): d* = 23.0 at 62k unique tokens (16 epochs), 38.7 at 125k (8), 115.9 at 250k (4, flat from width 64 to 128 within 0.006), widest tested (192) at 500k and 1M.
  - Fixed 8 epochs: d* = 58 (122 steps), 39 (244), 39 (488), 67 (1,464). Fixed 16 epochs: 28 (244), 23 (488), at most 32 at 122 and 1,464 steps. Fixed 4 epochs: 70 (122), 116 (488), at least 96 and 128 at 244 and 1,464 steps.
  - Rule scores, mean |log2(predicted / measured d*)| on the 5 settings outside the 488-step budget: epochs only d* = 531 R^-1.17 0.42; published repeated-token cost law of arXiv 2610.05591 0.51; same law refit 0.60; Muennighoff et al. 2023 (widest wins) 1.04; 20 unique tokens per parameter 2.36.
  - Repeat check: one existing cell rerun on the server matched its loss to 5 decimals.
- Who it is for (one sentence): anyone training a small model on a small fixed corpus who must choose the width before training.
- What is not shown yet: weight decay (all runs use none), an Adam-only comparison (all runs use Muon on block matrices), depth other than 3 layers, sizes above 1.7M parameters, widths above 192 at 500k and 1M unique tokens, GPU runs.
