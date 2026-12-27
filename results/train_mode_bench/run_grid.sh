#!/bin/zsh
# Each configuration in a fresh process; 20 s pause so the allocator and compressor settle between runs.
B=scratch/bench
cd "./src"
run() { # name json [env...]
  local n=$1 j=$2; shift 2
  [ -f $B/res/$n.json ] && return
  echo "$(date +%T) $n"
  env "$@" caffeinate -i ../.venv/bin/python $B/bench_one.py "$j" $B/res/$n.json > $B/log/$n.log 2>&1
  echo "   exit $?"; sleep 20
}
mkdir -p $B/res $B/log
for b in 4 8 12 16 24 32; do run b${b}_w0 "{\"cfg\":\"ctx\",\"batch\":$b,\"workers\":0,\"empty\":\"none\"}"; done
for b in 8 16; do run b${b}_w0_emptystep "{\"cfg\":\"ctx\",\"batch\":$b,\"workers\":0,\"empty\":\"step\"}"; done
for b in 8 16; do for w in 2 4; do run b${b}_w$w "{\"cfg\":\"ctx\",\"batch\":$b,\"workers\":$w,\"empty\":\"none\"}"; done; done
run b16_w0_nodet '{"cfg":"ctx","batch":16,"workers":0,"empty":"none","deterministic":false}'
run b16_w0_amp '{"cfg":"ctx","batch":16,"workers":0,"empty":"none","amp":true}'
run b32_w0_wm06 '{"cfg":"ctx","batch":32,"workers":0,"empty":"none"}' PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6
echo DONE
