#!/bin/zsh
# Usage: run_grid5.sh <logdir>; batch 12 under 0.5 against batch 16 under 0.6 on the two heaviest models, 4 epochs each.
D=${0:a:h}; L=$1; cd $D/../../src
run() { local n=$1 j=$2; shift 2; [ -f $D/res2/$n.json ] && return; echo "$(date +%T) $n"
  env "$@" caffeinate -i ../.venv/bin/python $D/bench_two.py "$j" $D/res2/$n.json > $L/$n.log 2>&1; echo "   exit $?"; sleep 30; }
H=PYTORCH_MPS_HIGH_WATERMARK_RATIO; W=PYTORCH_MPS_LOW_WATERMARK_RATIO
G='"workers":2,"epochs":4,"guard_swap_gb":1.5'
for c in p2p3 wide; do
  run ${c}_b12_w2_wm050 "{\"cfg\":\"$c\",\"batch\":12,$G}" $H=0.5 $W=0.15
  run ${c}_b16_w2_wm060 "{\"cfg\":\"$c\",\"batch\":16,$G}" $H=0.6 $W=0.15
done
echo DONE
