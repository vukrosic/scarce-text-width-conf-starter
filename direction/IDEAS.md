# Open questions

Each can start the same day on a CPU. All commands run from the pack root; add `--data data/fineweb_v1024 --layers 3 --seq 128 --batch 16 --eval_tokens 65536 --heads <d/16, at least 1>` to every train.py call.

1. **Where is the best width at 1M unique tokens and 2M tokens seen?** At 488 steps the best width is the widest tested (192) for 0.5M and 1M unique tokens. Run widths 256 and 384 at 488 steps with unique tokens 499712 and 999424, 5 learning rates each from 0.002 to 0.016. A best width below 256 at 0.5M would contradict the epochs-only fit (which predicts about 240 at 2 epochs).
   `python3 testbed/train.py --d 256 --steps 488 --unique_tokens 499712 --lr 0.004 --tag w256`
2. **Does weight decay move the best width up?** Lovelace et al. 2026 and Baron et al. 2026 find that strong weight decay cuts the repetition penalty. Repeat the 125k and 250k rows of Table 1 with --wd 0.1 and 1.0. If d* doubles, the narrow-width advice is a no-weight-decay effect.
3. **Is the epoch count the right variable?** Hold epochs at 8 and vary the step budget from 61 to 2,928 steps (unique tokens = steps x 2048 / 8), widths 16-192. A flat d* across step budgets supports the epochs-only rule; a rising d* means tokens seen also count.
4. **Does an Adam-only model give the same best width?** No run here uses Adam on the block matrices, so nothing here is specific to Muon. Rerun the 488-step rows at 125k and 250k unique tokens with Adam on every matrix.
5. **Depth instead of width.** At 62k unique tokens and 488 steps, is a 1- or 2-layer model at width 32 better than 3 layers at width 24? Same non-embedding budget, different shape.
6. **Does the best width follow the train-validation gap?** The rows already log the gap between seen-token and validation loss. Check whether d* is the widest width whose gap stays under a fixed value (for example 0.3), which would give a rule that needs no sweep.
7. **Embedding share.** At width 24 the embeddings and head hold 70% of the parameters. Repeat Table 1 with a 256-token vocabulary to see whether the best width is set by block parameters or all parameters.
8. **GPU check.** Repeat the 125k and 250k rows at 4x the step budget and 4x the unique tokens on one GPU (same epochs). The epochs-only rule predicts the same d*; the cost law of arXiv 2610.05591 predicts a larger one.
