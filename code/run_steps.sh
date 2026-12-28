#!/bin/bash
# Training-step analyses and teacher-student test on one GPU (ANALYSIS_PLAN.md, rows 17-19). usage (from code/): bash run_steps.sh
# Needs the folders of the main experiments in .. (cache/, models/, fsmaps/, sam3maps/, sam3promptsel_full/). Restart = same command.
set -euo pipefail
cd "$(dirname "$0")"
P=${PYTHON:-python}; ALL="5 10 20 50"
# row 17: teacher-student test on PB; its 1600-step networks are re-used below
$P sam3_ts.py --out ../sam3ts
# row 18: 1600 steps, five draws
S="0 1 2 3 4"
$P sam3_steps.py --out ../sam3steps --ks 5 10 --seeds $S --picks-name picks_k5_10.json
$P sam3_steps.py --out ../sam3steps --ks 20 --seeds $S --picks-name picks_k20.json
$P sam3_steps.py --out ../sam3steps --ks 50 --seeds $S --picks-name picks_k50.json --sets rf_valid gf_test va_test pb_val
$P sam3_steps.py --out ../sam3steps --ks 1 --seeds $S --picks-name picks_k1.json
$P sam3_steps_score.py .. ../sam3steps ../sam3steps/per_image.csv.gz
# row 19: 3200 steps, three draws
$P sam3_steps3200.py --out ../sam3steps3200 --base ../sam3steps --steps 3200 --ks $ALL --seeds 0 1 2 --picks-name picks.json
$P sam3_steps3200_score.py .. ../sam3steps ../sam3steps3200 ../sam3steps3200/per_image.csv.gz
