#!/bin/bash
# Phase 1 extension: waits for overnight.sh (DONE_ALL), then CIFAR-10 to N=250 and larger LIME/SHAP subsets.
cd /content/adv || exit 1
OUT=/content/phase1_out; LOG=/content/logs
M="resnet50 densenet121 efficientnet_b0 vit_b_16 vgg16"
say() { echo "$(date '+%F %T') == $1" | tee -a $LOG/overnight.log; }
until [ -f $OUT/DONE_ALL ]; do sleep 60; done
say "extend C3: CIFAR-10 cheap tier N=250"
for m in $M; do python phase1/run_phase1.py cheap --dataset cifar10 --model $m --n 250 --out $OUT >> $LOG/C3_$m.log 2>&1; touch $OUT/DONE_C3_$m; say "C3 done $m"; done
say "extend B2: ImageNet LIME/SHAP N=30"
for m in $M; do python phase1/run_phase1.py expensive --dataset imagenet --model $m --n 30 --chunk 10 --out $OUT >> $LOG/B2_$m.log 2>&1; touch $OUT/DONE_B2_$m; say "B2 done $m"; done
say "extend BC: CIFAR-10 LIME/SHAP N=10"
for m in $M; do python phase1/run_phase1.py expensive --dataset cifar10 --model $m --n 10 --chunk 10 --out $OUT >> $LOG/BC_$m.log 2>&1; touch $OUT/DONE_BC_$m; say "BC done $m"; done
say "EXTENSION FINISHED"; touch $OUT/DONE_ALL2
