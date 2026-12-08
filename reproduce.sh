#!/bin/sh
# Main protocol: refit the best width per setting and the five rules from the 773 run rows (a few
# seconds, no training). With TRAIN=1 also rerun grid.jsonl: 6 runs of about 9-14 s on a laptop CPU
# at 122 steps; width 48 beats width 32 at 31k and 62k unique tokens but not at 15.6k.
set -e
cd "$(dirname "$0")"
python3 analysis/merge_new.py
python3 analysis/best_width.py
python3 analysis/rules.py
python3 analysis/figs.py
if [ "${TRAIN:-0}" = "1" ]; then
  [ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
  rm -f runs/repro.jsonl
  python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
  python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
fi
