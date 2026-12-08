<!-- starter-top:start -->
# When Text Repeats, the Epoch Count Sets the Best Model Width

**Paper starter** · Training data: repeated text, tokens per parameter · no GPU needed · reproduce check: 6 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_best_width.png)

**Question:** At a fixed number of unique tokens, which width gives the lowest loss, and how does that width grow with unique tokens?

**Result:** At a fixed step budget the best width grows faster than the unique tokens (23 at 62k, 39 at 125k, 116 at 250k unique tokens for 1M tokens seen), and across a 12-fold range of step budgets it depends mainly on the epoch count.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/scarce-text-width-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/scarce-text-width-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/scarce-text-width-conf-starter
cd scarce-text-width-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day on a CPU. All commands run from the pack root; add `--data data/fineweb_v1024 --layers 3 --seq 128 --batch 16 --eval_tokens 65536 --heads <d/16, at least 1>` to every train.py call.

**Where is the best width at 1M unique tokens and 2M tokens seen?** At 488 steps the best width is the widest tested (192) for 0.5M and 1M unique tokens. Run widths 256 and 384 at 488 steps with unique tokens 499712 and 999424, 5 learning rates each from 0.002 to 0.016. A best width below 256 at 0.5M would contradict the epochs-only fit (which predicts about 240 at 2 epochs).
   `python3 testbed/train.py --d 256 --steps 488 --unique_tokens 499712 --lr 0.004 --tag w256`

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "When Text Repeats, the Epoch Count Sets the Best Model Width".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter with environment, code, experiments and direction by Vuk Rosić.

Result: with the step budget fixed and every width at its own best learning rate, the best width of a 3-layer model grows faster than the number of unique tokens: at 1M tokens seen it is 23 at 62k unique tokens (16 epochs), 39 at 125k and 116 at 250k, and the widest tested (192) beyond that. Across step budgets from 122 to 1,464 the best width depends mainly on the epoch count; a power of the epoch count fitted on one budget predicts the others within 0.42 octaves, the published repeated-token cost law within 0.51, while a law in which extra width never hurts picks the widest model. Closest paper: Muennighoff et al. 2023 (arXiv 2305.16264), data-constrained scaling laws.

What a one-GPU reader can use: before training on a small fixed corpus, compute the epoch count and shrink the width roughly in proportion to it; at 16 epochs the best model here is at least 8 times narrower than at 2 epochs.

## What is inside

| Folder or file | What it is |
|---|---|
| PAPER.pdf | The paper draft, two-column ICML preprint; arXiv source in paper-conf |
| runs | 773 run rows (761 reused, 12 new), the best width per setting, the rule scores |
| analysis | Merge of reused and new rows, best width per setting, rule scores, figures, grid runner |
| figs | Figure 1 (loss against width at 1M tokens seen; best width against epochs) and Figure 2 (best width against unique tokens) |
| testbed | The model and training code every run came from (RMSNorm, rotary positions, QK-norm, SwiGLU, Muon on block matrices, Adam elsewhere) |
| baselines | Five published rules for model size under repeated text and how each is scored |
| direction | Question, result, literature with verdict, open questions |
| reproduce script and run grid | Refit every number from the run rows (a few seconds, no training); with TRAIN=1 also rerun 6 runs of 9-14 s at 122 steps |

## Reproduce

Run ./reproduce.sh from this folder. Expected output: d* 23.0, 38.7 and 115.9 at 488 steps for 62k, 125k and 250k unique tokens, and the epochs rule d* = 531 R^-1.17. The optional training rerun needs the FineWeb-Edu token files (see data/README.md); it was not rerun on a laptop for this pack.

## Build the paper

Run the build script in the paper folder with this folder as its argument; it writes PAPER.pdf and the arXiv source package.

## Source of the runs

761 runs come from earlier small-scale studies on the same model, code and data. 12 new runs (plus one repeat of an existing cell) were trained on a 4-core CPU server to fill the narrow-width cells. Scale: small scale, CPU only, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
