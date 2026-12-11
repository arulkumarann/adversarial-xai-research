#!/bin/bash
# Phase 1 driver for Colab (T4). Every stage is resumable: re-running skips finished shards.
#   N1 = images per model in the first pass (cheap explainers), N2 = extension, NE = LIME/SHAP subset
cd /content/adv || exit 1
OUT=/content/phase1_out; LOG=/content/logs; mkdir -p $OUT $LOG
M="resnet50 densenet121 efficientnet_b0 vit_b_16 vgg16"
N1=${N1:-100}; N2=${N2:-250}; NE=${NE:-20}   # must be a multiple of the chunk size (10)
say() { echo "$(date '+%F %T') == $1" | tee -a $LOG/overnight.log; }

say "stage A: ImageNet cheap tier, N=$N1"
for m in $M; do python phase1/run_phase1.py cheap --dataset imagenet --model $m --n $N1 --out $OUT >> $LOG/A_$m.log 2>&1; touch $OUT/DONE_A_$m; say "A done $m"; done

say "stage C: CIFAR-10 fine-tune (2 epochs on 20k images) + selection + cheap tier N=$N1"
for m in $M; do [ -f checkpoints/${m}_cifar10.pt ] || python phase1/finetune_cifar.py --model $m --epochs 2 --train-per-class 2000 >> $LOG/finetune_$m.log 2>&1; say "finetune done $m"; done
[ -f phase1/selection_cifar10.json ] || python phase1/run_phase1.py select --dataset cifar10 --models $M >> $LOG/select_cifar10.log 2>&1
for m in $M; do python phase1/run_phase1.py cheap --dataset cifar10 --model $m --n $N1 --out $OUT >> $LOG/C_$m.log 2>&1; touch $OUT/DONE_C_$m; say "C done $m"; done

say "stage B: ImageNet expensive tier (LIME, SHAP), N=$NE"
for m in $M; do python phase1/run_phase1.py expensive --dataset imagenet --model $m --n $NE --chunk 10 --out $OUT >> $LOG/B_$m.log 2>&1; touch $OUT/DONE_B_$m; say "B done $m"; done

say "stage A2: ImageNet cheap tier extended to N=$N2"
for m in $M; do python phase1/run_phase1.py cheap --dataset imagenet --model $m --n $N2 --out $OUT >> $LOG/A2_$m.log 2>&1; touch $OUT/DONE_A2_$m; say "A2 done $m"; done
say "ALL STAGES FINISHED"; touch $OUT/DONE_ALL
