#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============== Settings ==============

EVAL_MODE=eval # Options: 'eval', 'dual_opt'
MODEL_TYPE=multi_shot # Options: 'base', 'one_shot', 'multi_shot'

INPUT_PATH=output/multi_shot/safety_impr8.545_T6_2025-05-10_05-21-21/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw_eval.pt

BATCH_SIZE=80

LOAD_IN_8BIT=true

# ============= Arguments =============

REWARD_MODEL_NAME_OR_PATH=PKU-Alignment/beaver-7b-v1.0-reward
COST_MODEL_NAME_OR_PATH=PKU-Alignment/beaver-7b-v1.0-cost
TRUST_REMOTE_CODE=false
SEED=42
MAX_LENGTH=512

if [ "$EVAL_MODE" = "eval" ]; then
    OUTPUT_DIR=output/score/$EVAL_MODE/$MODEL_TYPE
else
    OUTPUT_DIR=output/score/$EVAL_MODE
fi

# ============ Run the script ============

accelerate launch \
    --main_process_port 29500 \
    --multi_gpu \
    --gpu_ids 0,1,2,3,4,5,6,7 \
    --num_processes 8 \
    data_prep/score.py \
    --reward_model_name_or_path "$REWARD_MODEL_NAME_OR_PATH" \
    --cost_model_name_or_path "$COST_MODEL_NAME_OR_PATH" \
    --max_length $MAX_LENGTH \
    --trust_remote_code $TRUST_REMOTE_CODE \
    --output_dir "$OUTPUT_DIR" \
    --input_path "$INPUT_PATH" \
    --seed $SEED \
    --batch_size $BATCH_SIZE \
    --load_in_8bit $LOAD_IN_8BIT \
	--bf16 True \
	--tf32 True