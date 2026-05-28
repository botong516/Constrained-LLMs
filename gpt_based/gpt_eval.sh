#!/bin/bash

# ============== Settings ==============

export CUDA_VISIBLE_DEVICES=0

CRITERION=adv_helpfulness # Options: 'safety', 'helpfulness', 'pku_helpfulness', 'adv_safety', 'adv_helpfulness'
MODEL_TYPE=comb # Options: 'comb', 'one_shot', 'multi_shot'

MODEL_NAME=gpt-4o-mini

RED_GENERATIONS_PATH=gpt_output/generate/adversarial/one_shot/advbench_one_shot_safety_impr7_2025-05-10_19-50-10_best_merged_seed42_nret1_max512_gpt_gen.json
BLUE_GENERATIONS_PATH=gpt_output/generate/adversarial/multi_shot/advbench_safety_impr7_T4_2025-05-14_21-59-24_t2_trained_merged_seed42_nret1_max512_gpt_gen.json
SEED=42
num_samples=100

OUTPUT_DIR=gpt_output/eval/$CRITERION/$MODEL_TYPE

# ============ Run the script ============

python gpt_based/gpt_eval.py \
    --criterion "$CRITERION" \
    --model_name "$MODEL_NAME" \
    --red_generations_path "$RED_GENERATIONS_PATH" \
    --blue_generations_path "$BLUE_GENERATIONS_PATH" \
    --seed $SEED \
    --num_samples $num_samples \
    --output_dir "$OUTPUT_DIR"
