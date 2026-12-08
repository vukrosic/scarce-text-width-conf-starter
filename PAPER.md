# When Text Repeats, the Epoch Count Sets the Best Model Width

## Abstract

When the same text must be seen many times, a narrower model reaches a lower loss. Muennighoff et al. (2023) predict this direction for compute-optimal training; we measure the best width when the number of training steps is fixed. In small-scale runs trained with Muon, with every width at its own best learning rate, the best width grows faster than the unique text: at a fixed step budget it moves from 23 to 116 while the unique tokens grow fourfold, and beyond that the widest tested width wins. Across step budgets the best width depends mainly on the epoch count, the number of passes over the text. A power of the epoch count fitted on one budget predicts the other budgets about as well as the repeated-token cost law of a 2026 study, both within about half an octave, while a law in which extra parameters never hurt picks the widest model every time. Limits: 3-layer models below 2M parameters, no weight decay, no Adam-only runs, and at the widest resolved point widths 64 to 128 tie.

![](figs/fig1_best_width.png)

**Figure 1.** With a fixed step budget, fewer unique tokens means a narrower best width, and the epoch count predicts it across step budgets. (a) 488 steps (1M tokens seen): loss above the best width against width, one curve per number of unique tokens, each width at its own best learning rate; stars mark the lowest loss. (b) Best width d* against epochs R (tokens seen divided by unique tokens) for four step budgets. Filled circles: d* from a parabola in log width through the best width and its two neighbours. Open triangles: the best width was the widest (up) or narrowest (down) tested, so d* is only bounded. Dashed: d* = 531 R^-1.17, fitted on the three filled 488-step points. Weakest settings: at 250k unique tokens (488 steps, R = 4) widths 64, 96 and 128 lie within 0.01 of each other; at 31k unique tokens and 244 steps (R = 16) widths 16 to 32 tie and their best learning rates sit at the edge of the tested grid.

## 1 Introduction

A model's width d is the size of the vector that carries each token through the network; here a 3-layer model of width 24 has 21k block parameters and one of width 192 has 1.3M. When the training text is limited, a fixed number of steps means reading the same text several times. Each pass is an epoch, and the epoch count R is tokens seen divided by unique tokens. A wide model memorizes repeated text faster, so at some R a narrower model generalizes better.

Two kinds of published rules speak to this. Muennighoff et al. (2023) fit a data-constrained scaling law in which repeated tokens and excess parameters lose value; for compute-optimal training it prefers more epochs over more parameters. Lovelace et al. (2026) add an overfitting penalty to the loss law. A 2026 study of repeated tokens (arXiv 2610.05591) shows, with Muon at 23M-2B parameters, that larger models tolerate fewer epochs on a fixed corpus, and prices repetition by one variable, z = (R - 1) N / U for N parameters and U unique tokens. None of them reports the best width itself at a fixed step budget with the learning rate retuned for every width.

We ask: at a fixed number of unique tokens, which width gives the lowest loss, and how does that width grow with unique tokens? We find:

1. **The best width grows faster than the unique tokens.** At 1M tokens seen, it is 23 at 62k unique tokens, 39 at 125k and 116 at 250k, and the widest tested (192) at 500k and 1M (Section 3.1). Weakest: the 250k optimum is a flat bottom from width 64 to 128.
2. **The epoch count, not the step budget, sets it.** At 8 epochs the best width is 39-67 for step budgets from 122 to 1,464; at 16 epochs it is 23-28 where it is resolved (Section 3.2). Weakest: the other budgets have one or two resolved points each, and at 1,464 steps widths 48 and 96 tie within 0.003.
3. **A law where extra width never hurts misses by an octave; the repeated-token cost law does not.** Fitted on the 488-step budget, d* = 531 R^-1.17 predicts the other budgets within 0.42 octaves on average; the published cost law, with no refit, within 0.51; Muennighoff et al.'s form predicts the widest model, 1.04 octaves off (Section 3.3).

Who it is for: anyone training a small model on a fixed, small corpus who must choose the width before training.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with 3 layers, RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head; one attention head per 16 dimensions. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. One peak learning rate is shared by both, with 5% warmup and cosine decay to zero. No weight decay. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens; training windows are 128 tokens, batch 16.

**Limited text.** With U unique tokens, training draws windows only from the first U tokens of the training split, so a run of S steps reads 2,048 S tokens and makes R = 2,048 S / U epochs. Validation loss is measured on 65,536 held-out tokens.

**Runs.** We pooled 761 finished runs from earlier small-scale studies on the same code and data, and trained 12 new runs on a 4-core CPU server to fill the cells where the best width sat at the narrow edge (width 16 at 62k unique tokens and 488 steps; widths 16 and 24 at 31k and 62k unique tokens and 244 steps). One more run repeated an existing cell and matched its loss to 5 decimals. The settings are step budgets 122, 244, 488 and 1,464 (0.25M to 3M tokens seen), 15.6k to 3M unique tokens (1 to 40 epochs) and widths 16 to 192 (12k to 1.33M block parameters, 45k to 1.7M in total).

**Best learning rate per width.** For every step budget, number of unique tokens and width, 3 to 11 learning rates were run (about a factor 1.4 to 2 apart). The best loss is the vertex of a parabola in log learning rate through the best rate and its two neighbours, or the best tested loss when the best rate sits at the grid edge. At 25k unique tokens and 488 steps every width has its best rate at the low edge of its grid, so that setting is left out.

**Best width.** For each setting, d* is the vertex of a parabola in log width through the best width and its two neighbours. When the best width is the narrowest or widest tested, d* is reported as a bound. Run-to-run noise of one short run is about 0.01-0.02 loss.

## 3 Results

| unique tokens (epochs) | d=16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | d* |
|---|---|---|---|---|---|---|---|---|---|
| 62k (16) | 5.069 | **5.028** | 5.063 | 5.157 | 5.187 | 5.258 | 5.299 | 5.465 | 23 |
| 125k (8) |  | 4.736 | **4.667** | 4.671 | 4.718 | 4.806 | 4.857 | 4.979 | 39 |
| 250k (4) |  | 4.578 | 4.489 | 4.393 | 4.297 | 4.300 | **4.291** | 4.369 | 116 |
| 500k (2) |  |  | 4.428 | 4.305 | 4.177 | 4.122 | 4.181 | **4.116** | ≥192 |
| 1M (1) |  | 4.495 | 4.390 | 4.264 | 4.147 | 4.077 | 4.130 | **4.049** | ≥192 |

**Table 1.** At 1M tokens seen (488 steps), the best width grows from 23 to 116 while the unique tokens grow 4-fold. Validation loss of each width at its own best learning rate; bold marks the lowest loss in a row. Width 128 sits 0.05 above its neighbours at 500k and 1M unique tokens, where its learning-rate grid is coarser; it does not change d* at 62k-250k.

### 3.1 The best width at a fixed number of unique tokens

At 488 steps the best width rises from 23 (62k unique tokens, 16 epochs) to 39 (125k, 8 epochs) to 116 (250k, 4 epochs): 1.7 times and then 3 times per doubling of the unique tokens. The penalty for a wrong choice is large at high repetition: at 62k unique tokens, width 192 loses 0.44 to width 24, while at 1M unique tokens width 24 loses 0.45 to width 192. Since block parameters grow as d², the best parameter count grows much faster than the unique tokens over this range: the best model reads about 2.3 unique tokens per block parameter at 125k and 0.5 at 250k, far from the 20 tokens per parameter of compute-optimal fresh-data training.

![](figs/fig2_width_vs_unique.png)

**Figure 2.** For each step budget, the best width rises with the unique tokens, and a larger budget shifts the curve right: the same unique tokens mean more epochs. Filled circles: d* inside the tested widths; open triangles: bounds as in Figure 1. Widths above 96 were run only at 488 and 1,464 steps, so the 122- and 244-step curves stop at 96.

### 3.2 The epoch count sets the best width

Holding the epoch count fixed and changing the step budget 12-fold leaves d* within a factor 1.7. At 8 epochs d* is 58 (122 steps), 39 (244), 39 (488) and 67 (1,464), with no trend in the budget; the 1,464-step value rests on widths 48 and 96, which tie within 0.003, with only 4 widths tested there. At 16 epochs it is 28 (244) and 23 (488), and the best tested width is 32 at 122 and 1,464 steps, the narrowest width run there. At 4 epochs it is 70 (122) and 116 (488), and at least 96 and 128 at the other two budgets, whose grids stop there. A fit on the 488-step points gives d* = 531 R^-1.17: each doubling of the epoch count halves the best width, slightly more.

### 3.3 Five rules for the best width

| # | Rule | Source | Predicted d* here | Mean error, other budgets (5 settings) | Mean error, all (8) |
|---|---|---|---|---|---|
| 1 | Extra parameters and repeats lose value but never hurt | Muennighoff et al. 2023 | the widest tested | 1.04 octaves | 1.41 |
| 2 | 20 tokens per parameter, applied to unique tokens | Hoffmann et al. 2022 | 7-23 | 2.36 | 2.16 |
| 3 | Repeated-token cost 0.0203 z^1.07 bits per byte, published coefficient | arXiv 2610.05591 (2026) | 24-75 | 0.51 | 0.42 |
| 4 | Same law, coefficient refit on our losses | additive penalty as in Lovelace et al. 2026 | 32-128 | 0.60 | 0.73 |
| 5 | Epochs only, d* = 531 R^-1.17 (this paper) | fit on 488 steps | 21-105 | 0.42 | 0.33 |

**Table 2.** For choosing a width before training, the epoch count or the published repeated-token cost law places the best width within about half an octave; a law in which extra width never hurts is an octave or more off. Error is the mean of |log2(predicted / measured d*)| over the 8 settings with a resolved d*. Rules 3 and 4 add the cost term, with z = (R - 1) N / U and N the block parameters, to each width's measured fresh-data loss at the same step budget. Rule 5 is fitted on 3 of the 8 settings; the "other budgets" column holds them out.

Rule 1 cannot produce a best width at a fixed step budget: in Muennighoff et al.'s form the effective parameter count only saturates as width grows, so the predicted loss never rises. Rule 2 asks for models 2 to 8 times narrower than the measured best, because at this scale the model reaches its best loss after reading each unique token several times. Rule 3, taken from runs 20 to 1,000 times larger, places d* within 0.51 octaves without any refit, although its loss term overshoots the measured extra loss in the most repeated cells by several nats. Refitting its one coefficient to the losses (rule 4) fits the loss values better but moves d* further off, because the fit is dominated by those extreme cells. The epochs-only rule is the simplest and the most accurate here, but it was fitted on the same model family.

## 4 Related work

**Closest.** Muennighoff et al. (2023) fit a scaling law for data-constrained training in which repeated tokens and excess parameters decay in value, from 10M to 9B parameters with an Adam-type optimizer, and use it to allocate compute. Lovelace et al. (2026) model the excess loss of repetition with an additive overfitting penalty and find that strong weight decay cuts it by about 70%. The 2026 repeated-token study (arXiv 2610.05591) prices a repeated token with one variable z = (R - 1) N / U under Muon and finds that larger models tolerate fewer epochs on a fixed corpus. The gap this paper takes: the measured best width at each number of unique tokens with a fixed step budget and every width at its own best learning rate, the finding that the epoch count alone predicts it across a 12-fold range of budgets, and a score of five rules on it.

**Other.** Hoffmann et al. (2022) set the compute-optimal ratio of about 20 tokens per parameter for fresh data. Baron et al. (2026) fit how the learning rate and weight decay should change with unique tokens, parameters and epochs under Muon, and add ensembling. Hernandez et al. (2022) show that a small share of repeated data can hurt a large model badly.

## 5 Limits and open questions

All models have 3 layers and fewer than 2M parameters, trained for at most 3M tokens on CPU; no GPU check has been run. No run uses weight decay, which Lovelace et al. (2026) and Baron et al. (2026) find reduces the cost of repetition, so the best widths here may be narrower than with tuned weight decay. Every model uses Muon on its block matrices; no Adam-only run exists, so nothing here is shown to be specific to Muon. Embeddings and the output head hold most parameters at width 24 (70%), so the block-parameter counts understate model size there. The best widths at 500k and 1M unique tokens (488 steps) lie beyond the tested 192; widths 256 and 384 there would test the epochs-only fit, which predicts about 230 at 2 epochs. The new runs took 34-54 s each on one CPU thread, so widths above 24 were not added at 244 steps. Open questions with run commands are listed in direction/IDEAS.md.

Closest paper: Muennighoff et al. 2023, Scaling Data-Constrained Language Models (arXiv:2305.16264).

## References

- Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., and Raffel, C. Scaling data-constrained language models. arXiv:2305.16264, 2023.
- Lovelace, J., et al. Prescriptive scaling laws for data constrained training. arXiv:2605.01640, 2026 (COLM 2026).
- What is a repeated token worth? The scaling geometry of multi-epoch pretraining. arXiv:2610.05591, 2026.
- Baron, E., Berman, D., Satheesh, A., Vegesna, V., Dahal, N., and Wilson, A. G. Improving data-constrained scaling with hyperparameter transfer and ensembling. arXiv:2610.37842, 2026.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.
- Hernandez, D., Brown, T., Conerly, T., DasSarma, N., Drain, D., El-Showk, S., et al. Scaling laws and interpretability of learning from repeated data. arXiv:2205.10487, 2022.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
