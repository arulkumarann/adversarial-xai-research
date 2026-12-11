#!/bin/bash
# Phase 1 driver for Colab (T4). Breadth first: the whole model x dataset grid at a small N, then extend N.
# Every stage is resumable: re-running skips finished shards. Sizes are multiples of the chunk size (10).
cd /content/adv || exit 1
OUT=/content/phase1_out; LOG=/content/logs; mkdir -p $OUT $LOG
M="resnet50 densenet121 efficientnet_b0 vit_b_16 vgg16"
N1=${N1:-50}; N2=${N2:-100}; N3=${N3:-250}; NE=${NE:-10}
say() { echo "$(date '+%F %T') == $1" | tee -a $LOG/overnight.log; }
cheap() { # dataset n tag
  for m in $M; do python phase1/run_phase1.py cheap --dataset $1 --model $m --n $2 --out $OUT >> $LOG/$3_$m.log 2>&1; touch $OUT/DONE_$3_$m; say "$3 done $m"; done; }

say "stage A: ImageNet cheap tier, N=$N1"; cheap imagenet $N1 A
say "stage C0: CIFAR-10 fine-tune (2 epochs, 20k images) + common-correct selection"
for m in $M; do [ -f checkpoints/${m}_cifar10.pt ] || python phase1/finetune_cifar.py --model $m --epochs 2 --train-per-class 2000 >> $LOG/finetune_$m.log 2>&1; say "finetune done $m"; done
[ -f phase1/selection_cifar10.json ] || python phase1/run_phase1.py select --dataset cifar10 --models $M >> $LOG/select_cifar10.log 2>&1
say "stage C: CIFAR-10 cheap tier, N=$N1"; cheap cifar10 $N1 C
say "stage B: ImageNet expensive tier (LIME, SHAP), N=$NE"
for m in $M; do python phase1/run_phase1.py expensive --dataset imagenet --model $m --n $NE --chunk 10 --out $OUT >> $LOG/B_$m.log 2>&1; touch $OUT/DONE_B_$m; say "B done $m"; done
say "stage A2: ImageNet cheap tier extended to N=$N2"; cheap imagenet $N2 A2
say "stage C2: CIFAR-10 cheap tier extended to N=$N2"; cheap cifar10 $N2 C2
say "stage A3: ImageNet cheap tier extended to N=$N3"; cheap imagenet $N3 A3
say "ALL STAGES FINISHED"; touch $OUT/DONE_ALL
