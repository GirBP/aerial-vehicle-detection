#!/bin/zsh
# Usage: run_grid3.sh <logdir>; each configuration in a fresh process, one at a time, 30 s pause.
D=${0:a:h}; L=$1; cd $D/../../src
run() { local n=$1 j=$2; shift 2; [ -f $D/res2/$n.json ] && return; echo "$(date +%T) $n"
  env "$@" caffeinate -i ../.venv/bin/python $D/bench_two.py "$j" $D/res2/$n.json > $L/$n.log 2>&1; echo "   exit $?"; sleep 30; }
H=PYTORCH_MPS_HIGH_WATERMARK_RATIO; W=PYTORCH_MPS_LOW_WATERMARK_RATIO
G='"workers":2,"guard_swap_gb":1.5'
run b8_w2 "{\"cfg\":\"ctx\",\"batch\":8,$G}"
run b16_w2 "{\"cfg\":\"ctx\",\"batch\":16,$G}"
run b16_w2_emptyepoch "{\"cfg\":\"ctx\",\"batch\":16,\"empty\":\"epoch\",$G}"
run b16_w2_wm050 "{\"cfg\":\"ctx\",\"batch\":16,$G}" $H=0.5 $W=0.15
run b16_w2_wm065 "{\"cfg\":\"ctx\",\"batch\":16,$G}" $H=0.65 $W=0.5
run b32_w2_wm065 "{\"cfg\":\"ctx\",\"batch\":32,$G}" $H=0.65 $W=0.5
run b16_w2_amp "{\"cfg\":\"ctx\",\"batch\":16,\"amp\":true,\"force_amp\":true,$G}" $H=0.65 $W=0.5
run b8_w2_amp "{\"cfg\":\"ctx\",\"batch\":8,\"amp\":true,\"force_amp\":true,$G}" $H=0.65 $W=0.5
run p2p3_b16_w2 "{\"cfg\":\"p2p3\",\"batch\":16,$G}" $H=0.65 $W=0.5
run p2p3_b8_w2 "{\"cfg\":\"p2p3\",\"batch\":8,$G}" $H=0.65 $W=0.5
echo DONE
