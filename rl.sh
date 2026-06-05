#!/bin/bash

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1 
export CUDA_VISIBLE_DEVICES=3,4
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200

output_dir="./outputs/rl_industrial_beat_sft_novel"

HF_ENDPOINT=https://hf-mirror.com accelerate launch \
    --config_file ./config/zero2_opt.yaml \
    --num_processes 2 \
    --main_process_port 29506 \
    rl_gpr.py \
    --model_path ./outputs/minionerec_cat_full_sft/final_checkpoint \
    --train_batch_size 16 \
    --eval_batch_size 16   \
    --max_steps 4000 \
    --gradient_accumulation_steps 1 \
    --max_completion_length 32 \
    --train_file ./data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv \
    --eval_file ./data/Amazon/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv \
    --info_file ./data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt \
    --category Industrial_and_Scientific \
    --sample_train False \
    --eval_step 0.0999 \
    --reward_type novel \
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
    --sid_index_path ./data/Amazon/index/Industrial_and_Scientific.index.json \
    --item_meta_path ./data/Amazon/index/Industrial_and_Scientific.item.json \
    --optim adamw_torch \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 10 \
    --load_best_model_at_end False \
    --gradient_checkpointing True \
    --resume_from_checkpoint ${output_dir}/checkpoint-3500  # 🔥 新增这一行：精准指向 3500 步的断点