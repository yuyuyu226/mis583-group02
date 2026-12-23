#!/bin/bash
# 環境建置（若尚未安裝 mammoth）
# git clone https://github.com/aimagelab/mammoth.git
# cp cifar100_ua_gradmix.py mammoth/models/ua_gradmix.py
# cd mammoth && pip install -r requirements.txt open-clip-torch

# 0. ER Baseline
python main.py --model er --dataset seq-cifar100 --buffer_size 500 \
  --lr 0.03 --n_epochs 50 --batch_size 32 --num_workers 2 --seed 0 \
  --enable_other_metrics 1 > er_50ep_s0.log 2>&1

# 1. Pure GradMix (v5, 真正零不確定性介入)
python main.py --model ua_gradmix --dataset seq-cifar100 --buffer_size 500 \
  --alpha_g 1.0 --alpha_u 0.0 --lambda_mix 0.5 --weight_tau 0.55 \
  --use_weighting --lr 0.03 --n_epochs 50 --batch_size 32 --num_workers 2 \
  --seed 0 --enable_other_metrics 1 > gradmix_v5_s0.log 2>&1

# 2. UA-GradMix (v5, 尺度對齊 + 10 epoch warmup + 8:2 融合)
python main.py --model ua_gradmix --dataset seq-cifar100 --buffer_size 500 \
  --alpha_g 0.8 --alpha_u 0.2 --lambda_mix 0.5 --weight_tau 0.55 \
  --warmup_epochs 10 --use_weighting --lr 0.03 --n_epochs 50 --batch_size 32 \
  --num_workers 2 --seed 0 --enable_other_metrics 1 > uagradmix_v5_s0.log 2>&1
