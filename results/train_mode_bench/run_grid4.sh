#!/bin/zsh
# Usage: run_grid4.sh <logdir>; chosen mode: full-length run of the heaviest model, then the remaining architectures.
D=${0:a:h}; L=$1; cd $D/../../src
run() { local n=$1 j=$2; shift 2; [ -f $D/res2/$n.json ] && return; echo "$(date +%T) $n"
  env "$@" caffeinate -i ../.venv/bin/python $D/bench_two.py "$j" $D/res2/$n.json > $L/$n.log 2>&1; echo "   exit $?"; sleep 30; }
WM=(PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15)
G='"batch":16,"workers":2,"guard_swap_gb":1.5'
run long_p2p3_b16_w2_wm050 "{\"cfg\":\"p2p3\",\"epochs\":40,$G}" $WM
for c in ctx_p5 wide; do run ${c}_b16_w2_wm050 "{\"cfg\":\"$c\",$G}" $WM; done
echo DONE
