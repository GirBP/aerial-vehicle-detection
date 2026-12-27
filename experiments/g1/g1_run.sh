#!/bin/bash
# Черга на GPU Colab: розмітка всіх фото кількома процесами, ортофото, набір, навчання. g1_run.sh <назва> <епох> <пакет> [ключ=значення …]
cd /content/avd/work; export AVD=/content/avd; L=pipe.log; say() { echo "$(date +%H:%M:%S) $*" >> $L; }; N=$1; EP=$2; B=$3; shift 3; K=${SHARDS:-3}
until grep -q BOOT_OK ../boot.log; do sleep 2; done; say "розгорнуто: фото $(ls ../oi/img | wc -l), кадрів A-D $(ls ../data/frames/*/*.jpg | wc -l)"
([ -d ../ortho ] || python3 ortho_fetch.py ../ortho 3 > ortho.log 2>&1; rm -f ../ortho/CZ*; say "ортофото: $(ls ../ortho/*.jpg | wc -l)") &
python3 -c "from ultralytics import YOLO; YOLO('yolo26x.pt')" > weights.log 2>&1; say "ваги вчителя: $(stat -c %s yolo26x.pt) байтів"
for k in $(seq 0 $((K - 1))); do awk -v k=$k -v n=$K 'NR % n == k' ../oi/s3_all.txt > part_$k.txt; python3 label_yolo.py ../oi/img oi_$k.json 100000 part_$k.txt > label_$k.log 2>&1 & done; wait
say "Open Images розмічено: $(for k in $(seq 0 $((K - 1))); do tail -2 label_$k.log | head -1; done | tr '\n' ';')"
python3 -c "
import json, glob
d = {}
for f in sorted(glob.glob('oi_[0-9]*.json')): d.update(json.load(open(f)))
json.dump(d, open('oi_yolo.json', 'w')); print(len(d))" > merge.log 2>&1; say "розмічених фото: $(cat merge.log)"
python3 label_yolo.py ../ortho ortho3_yolo.json 1000 > label_ortho.log 2>&1; say "ортофото розмічено: $(tail -2 label_ortho.log | head -1)"
python3 tiles_new.py ds_all 0.3 0.08 "../oi/img=oi_yolo.json" "../ortho=ortho3_yolo.json!0.4-0.05@1:6,0.5:1" > ds_all.log 2>&1; say "ds_all: $(tail -1 ds_all.log)"
say PREP_OK
SIZE_MIN=${SIZE_MIN:-8} SIZE_MAX=${SIZE_MAX:-72} python3 train_new.py ds_all $N $EP batch=$B amp=1 workers=${WORKERS:-10} "$@" > $N.log 2>&1; say "навчання $N завершилося: $(tail -1 $N.log | cut -c1-300)"
