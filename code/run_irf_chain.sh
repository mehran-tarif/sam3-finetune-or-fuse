#!/bin/bash
# irf experiment queue (PLAN 2026-12-19 15:20). usage: run_irf_chain.sh <A|B> [smoke]
# Chain A: cache, zero-shot, TUNEVAR, promptsel, e2e, support_fg, (wait picks) run0 ftfuse+maps, supcv.
# Chain B: (wait cache) FT tune selection, picks, rep1, rep2, kpick reps, UB.
# Every GPU job first waits for a GPU with enough free memory (need + 1 GB margin). Any failure stops the chain.
CH=$1; SMOKE=$2
cd "$(dirname "$0")"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=../env/bin/python; S=../irf_runs; mkdir -p $S ../logs
if [ "$SMOKE" = smoke ]; then
  R=../irf_smoke; LIM="--limit 12"; KS="1 5"; SEEDS="0"; FTLRS="1e-5"; STEPS="--steps 5"; UBG="--grid 20"; UBS="--seeds 0"; S=$R/runs
  mkdir -p $S; CACHE=$R/cache; MAPS=$R/fsmaps; PS=$R/promptsel; E2E=$R/e2e; SEL=$R/ftsel; FF=$R/ftfuse; R1D=$R/rep1; R2D=$R/rep2
  KP=$R/kpick; SC=$R/supcv; UB=$R/ub; ZS=$R/sam3; FGJ=$R/support_fg.json
else
  LIM=""; KS="1 5 10 20"; SEEDS="0 1 2 3 4"; FTLRS="1e-6 3e-6 1e-5 3e-5 1e-4"; STEPS=""; UBG=""; UBS=""
  CACHE=../cache; MAPS=../fsmaps; PS=../sam3promptsel_full; E2E=../sam3e2e_full; SEL=../sam3ft_sel_irf; FF=../sam3ftfuse
  R1D=../sam3ft_rep1; R2D=../sam3ft_rep2; KP=../sam3ft_kpick; SC=../sam3supcv; UB=../ub; ZS=../sam3; FGJ=support_fg.json
fi
LOCKS=../irf_locks; mkdir -p $LOCKS
log() { echo "[$CH $(date '+%m-%d %H:%M:%S')] $*" >> $S/queue_$CH.log; }
gpu_for() {  # $1 = MB needed; picks a GPU with need+1024 MB free and no other job of mine (lock dir), echoes cuda:N
  local need=$(( $1 + 1024 ))
  while true; do
    for line in $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k2 -nr); do
      idx=${line%%,*}; free=${line##*,}
      [ "$free" -ge "$need" ] || continue
      mkdir $LOCKS/cuda$idx 2>/dev/null || continue
      sleep 20; free2=$(nvidia-smi -i $idx --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
      if [ "$free2" -ge "$need" ]; then echo cuda:$idx; return; fi
      rmdir $LOCKS/cuda$idx
    done
    sleep 60
  done
}
run() {  # run <name> <MBneed> <cmd...> ; the literal DEV in cmd is replaced by the chosen device
  local name=$1 need=$2; shift 2; local dev=$(gpu_for $need); local cmd="${*//DEV/$dev}"
  log "start $name on $dev (need ${need}MB): $cmd"
  eval "$cmd" > ../logs/irf_${CH}_${name}${SMOKE:+_smoke}.log 2>&1 < /dev/null; local rc=$?
  rmdir $LOCKS/${dev/:/} 2>/dev/null
  log "end $name rc=$rc"; [ $rc -eq 0 ] || { log "FAILED $name -> chain stops"; exit 1; }
}
waitfile() { while [ ! -f "$1" ]; do [ -f $S/FAILED_A ] || [ -f $S/FAILED_B ] && { log "other chain failed, stop"; exit 1; }; sleep 60; done; }
trap '[ $? -ne 0 ] && touch $S/FAILED_$CH' EXIT
SPL="--train-split irf_tune --eval-split irf_test"; M="--model ../models/sam3"
if [ $CH = A ]; then
  run cache 12000 "$P cache_features.py --out $CACHE --splits irf_tune irf_test --device DEV $LIM"; touch $S/cache.done
  run zs_tune 10000 "$P sam3_zeroshot.py --cache $CACHE $M --out $ZS --split irf_tune --device DEV $LIM"
  run zs_test 10000 "$P sam3_zeroshot.py --cache $CACHE $M --out $ZS --split irf_test --device DEV $LIM"
  TV=$($P -c "
import csv,numpy as np
from collections import defaultdict
d=defaultdict(list)
for r in csv.DictReader(open('$ZS/irf_tune/sam3_per_image.csv')): d[r['variant']].append(float(r['iou_code']))
print(max(d,key=lambda k:np.mean(d[k])))"); echo $TV > $S/tunevar.txt; log "TUNEVAR=$TV"
  run promptsel 19000 "$P sam3_promptsel.py --cache $CACHE $M --out $PS --maps $MAPS $SPL --ks $KS --seeds $SEEDS --device DEV $LIM"
  run e2e 10000 "$P sam3_e2e.py --cache $CACHE $M --out $E2E --maps $MAPS --promptsel $PS $SPL --tune-variant $TV --device DEV $LIM"
  touch $S/promptsel.done
  if [ "$SMOKE" != smoke ]; then cp support_fg.json $S/support_fg.before.json; $P support_fg.py $PS support_fg.json >> $S/queue_A.log 2>&1 || exit 1
    $P -c "
import json; a=json.load(open('$S/support_fg.before.json')); b=json.load(open('support_fg.json'))
assert all(a[k]==b[k] for k in a), 'support_fg changed for an old dataset'; print('support_fg ok, irf draws', len(b['irf_test']))" >> $S/queue_A.log 2>&1 || exit 1; fi
  waitfile $S/picks.json; LR=$($P -c "import json;print(json.load(open('$S/picks.json'))['single'][0])")
  run ftfuse_run0 16000 "$P sam3_ftfuse.py --cache $CACHE $M --out $FF $SPL --ks $KS --seeds $SEEDS --lrs $LR --maps seg=$MAPS --device DEV $LIM $STEPS"
  run supcv 19000 "$P sam3_supcv.py --cache $CACHE $M --promptsel $PS --out $SC $SPL --lr $LR --tune-variant $TV --ks $( [ "$SMOKE" = smoke ] && echo 5 || echo 5 10 20) --seeds $SEEDS --device DEV $STEPS"
  log "CHAIN A DONE"
else
  waitfile $S/cache.done
  run ftsel 16000 "$P sam3_ft.py --cache $CACHE $M --out $SEL --train-split irf_tune --eval-split irf_tune --limit $( [ "$SMOKE" = smoke ] && echo 12 || echo 100) --ks $KS $( [ "$SMOKE" = smoke ] && echo 10) --seeds $( [ "$SMOKE" = smoke ] && echo 0 || echo 0 1 2) --lrs $FTLRS $( [ "$SMOKE" = smoke ] && echo 3e-6) --device DEV $STEPS"
  $P irf_select.py $SEL $S/picks.json >> $S/queue_B.log 2>&1 || exit 1; log "picks: $(cat $S/picks.json | tr -d '\n ' | cut -c1-200)"
  LR=$($P -c "import json;print(json.load(open('$S/picks.json'))['single'][0])")
  run rep1 16000 "$P sam3_ftfuse.py --cache $CACHE $M --out $R1D $SPL --ks $KS --seeds $SEEDS --lrs $LR --device DEV $LIM $STEPS"
  run rep2 16000 "$P sam3_ftfuse.py --cache $CACHE $M --out $R2D $SPL --ks $KS --seeds $SEEDS --lrs $LR --device DEV $LIM $STEPS"
  for LK in $($P -c "
import json; p=json.load(open('$S/picks.json')); s=p['single'][0]; g={}
for k,(lr,md) in p['perk'].items():
    if lr!=s: g.setdefault(lr,[]).append(k)
print(' '.join(lr+':'+','.join(ks) for lr,ks in g.items()))"); do
    KLR=${LK%%:*}; KK=${LK##*:}
    for REP in 0 1 2; do mkdir -p $KP/rep$REP/lr$KLR
      run kpick_r${REP}_$KLR 16000 "$P sam3_ftfuse.py --cache $CACHE $M --out $KP/rep$REP/lr$KLR $SPL --ks ${KK//,/ } --seeds $SEEDS --lrs $KLR --device DEV $LIM $STEPS"
    done
  done
  run ub 19000 "$P seg_upper.py --cache $CACHE --out $UB $SPL --device DEV $UBG $UBS $LIM"
  log "CHAIN B DONE"
fi
