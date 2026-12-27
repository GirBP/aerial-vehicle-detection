#!/bin/zsh
B=scratch/bench
cd "./src"
run() { local n=$1 j=$2; shift 2; [ -f $B/res/$n.json ] && return; echo "$(date +%T) $n"
  env "$@" caffeinate -i ../.venv/bin/python $B/bench_one.py "$j" $B/res/$n.json > $B/log/$n.log 2>&1; echo "   exit $?"; sleep 20; }
WM=(PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15)
run b12_w2 '{"cfg":"ctx","batch":12,"workers":2,"empty":"none"}'
run b16_w2_emptyepoch '{"cfg":"ctx","batch":16,"workers":2,"empty":"epoch"}'
for b in 16 24 32; do run b${b}_w2_wm "{\"cfg\":\"ctx\",\"batch\":$b,\"workers\":2,\"empty\":\"none\"}" $WM; done
run b16_w2_wm_amp '{"cfg":"ctx","batch":16,"workers":2,"empty":"none","amp":true}' $WM
run p2p3_b16_w2_wm '{"cfg":"p2p3","batch":16,"workers":2,"empty":"none"}' $WM
run p2p3_b16_w0 '{"cfg":"p2p3","batch":16,"workers":0,"empty":"none"}'
echo DONE
