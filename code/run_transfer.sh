#!/bin/bash
# FT runs of the comparison with the k labels only that did not exist yet (ANALYSIS_PLAN.md, row 21), one GPU. usage (from code/): bash run_transfer.sh
# Needs the folders of the main experiments in .. (cache/, models/). The configurations come from transfer_select.py.
# Output: ../transfer/lr<lr>/<eval split>/sam3ft_per_image.csv; results/<eval split>/ft_transfer_lr<lr>.csv.gz holds its columns k, seed, stem, variant, iou_code.
set -euo pipefail
cd "$(dirname "$0")"
P=${PYTHON:-python}
for J in irf_tune:irf_test:3e-6:5 irf_tune:irf_test:3e-5:10,20 pb_tune:pb_val:1e-6:1 pb_tune:pb_val:3e-6:5 pb_tune:pb_val:1e-5:50; do
  IFS=: read TR EV LR KS <<< "$J"
  $P sam3_ftfuse.py --cache ../cache --model ../models/sam3 --out ../transfer/lr$LR --train-split $TR --eval-split $EV --ks ${KS//,/ } --seeds 0 1 2 3 4 --lrs $LR
done
