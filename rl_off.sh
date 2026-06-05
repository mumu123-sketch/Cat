#!/bin/bash

export NCCL_IB_DISABLE=1
# 防止卡在 P2P 通信错误上
export NCCL_P2P_DISABLE=1 
# 使用最空闲的 GPU 1 和 2
export CUDA_VISIBLE_DEVICES=1,2
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200

# 输出目录改为 office 专属
output_dir="./outputs/rl_office_beat_sft_nodiv"

HF_ENDPOINT=https://hf-mirror.com accelerate launch \
    --config_file ./config/zero2_opt.yaml \
    --num_processes 2 \
    --main_process_port 29506 \
    rl_gpr.py \
    --model_path ./outputs/minionerec_Office_cat_v3/final_checkpoint \
    --train_batch_size 16 \
    --eval_batch_size 16 \
    --max_steps 4000 \
    --gradient_accumulation_steps 1 \
    --max_completion_length 32 \
    --train_file ./data/Amazon/train/Office_cat_aware.csv \
    --eval_file ./data/Amazon/valid/Office_cat_aware.csv \
    --info_file ./data/Amazon/info/Office_Products_5_2016-10-2018-11.txt \
    --category Office_Products \
    --sample_train False \
    --eval_step 0.0999 \
    --reward_type sasrec \
    --num_generations 8 \
    --mask_all_zero False \
    --dynamic_sampling False \
    --sync_ref_model False \
    --beam_search False \
    --test_during_training False \
    --temperature 1.0 \
    --learning_rate 1e-7 \
    --beta 0.1 \
    --output_dir $output_dir \
    --sid_index_path ./data/Amazon/index/Office_Products.index.json \
    --item_meta_path ./data/Amazon/index/Office_Products.item.json \
    --cf_path ./data/Amazon/cf_weights/office_sasrec.pth \
    --optim adamw_torch \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 10 \
    --load_best_model_at_end False \
    --gradient_checkpointing True