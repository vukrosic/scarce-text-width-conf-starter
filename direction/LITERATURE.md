# Closest published work

Closest paper: Muennighoff et al. 2023 (arXiv 2305.16264): with a fixed amount of unique text, fit a data-constrained scaling law in which repeated tokens and extra parameters both lose value; it implies smaller models when text is scarce, at 10M-9B parameters, Adam-type optimizer.

Gap this starter takes: the measured best width d* at each unique-token count and epoch count, with every width at its own best learning rate, in Muon-trained models of 12k-1.33M non-embedding parameters, and a check of which variable sets d*: unique tokens, tokens seen, or epochs (their ratio).
