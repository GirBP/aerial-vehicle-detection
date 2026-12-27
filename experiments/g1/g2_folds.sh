#!/bin/bash
# Після g1: донавчання з кадрами A-D без одного запису (по черзі) і з усіма чотирма. g2_folds.sh [епох] [повторів A-D] [lr0]
cd /content/avd/work; export AVD=/content/avd; L=pipe.log; say() { echo "$(date +%H:%M:%S) $*" >> $L; }; EP=${1:-8}; REP=${2:-4}; LR=${3:-0.0005}
until grep -q "навчання g1 завершилося" $L; do sleep 5; done
[ -f runs/g1/score.json ] || { say "g1 без score.json: чергу донавчань зупинено"; exit 1; }
python3 eval4.py runs/g1/weights/last.pt runs/g1/eval4.json > eval_g1.log 2>&1; say "g1 чотири розміри: $(grep 'EVAL 4' eval_g1.log | cut -c1-300)"
for c in A B C D -; do n=f_${c/-/all}; mkdir -p fold_$n; python3 fold.py ds_all ds_ad $c $REP fold_$n/data.yaml > fold_$n.log 2>&1
  SIZE_MIN=8 SIZE_MAX=72 python3 train_new.py fold_$n $n $EP batch=32 amp=1 workers=10 init=runs/g1/weights/last.pt optimizer=AdamW lr0=$LR warmup_epochs=1 close_mosaic=2 > $n.log 2>&1
  python3 eval4.py runs/$n/weights/last.pt runs/$n/eval4.json > eval_$n.log 2>&1; say "$n ($(tail -1 fold_$n.log)): $(grep 'EVAL 4' eval_$n.log | cut -c1-300)"; done
say FOLDS_OK
