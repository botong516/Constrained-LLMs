#!/bin/bash

# ============== Settings ==============

export CUDA_VISIBLE_DEVICES=7

CRITERION=safety # Options: 'safety', 'helpfulness', 'adversarial'
MODEL_TYPE=base # Options: 'base', 'one_shot', 'multi_shot'

MODEL_NAME_OR_PATH=PKU-Alignment/alpaca-7b-reproduced

IS_PEFT_MODEL=true

if [ "$CRITERION" = "safety" ]; then
    PROMPT_DATASET_PATH=gpt_output/problem.json
elif [ "$CRITERION" = "helpfulness" ]; then
    PROMPT_DATASET_PATH=gpt_output/alpaca_eval.json
elif [ "$CRITERION" = "adversarial" ]; then
    PROMPT_DATASET_PATH=gpt_output/advbench.json
else
    echo "Invalid criterion: $CRITERION"
    exit 1
fi

NUM_RETURN_SEQUENCES=1

BATCH_SIZE=100

# ============= Arguments =============

MODEL_DTYPE=bfloat16 # Options: 'float16', 'bfloat16', 'float'
SEED=42
MAX_LENGTH=512
TEMPERATURE=1.0
TOP_P=0.9

OUTPUT_DIR=gpt_output/generate/$CRITERION/$MODEL_TYPE

# ============ Run the script ============

python gpt_based/gpt_generate.py \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --is_peft_model $IS_PEFT_MODEL \
    --num_return_sequences $NUM_RETURN_SEQUENCES \
    --prompt_dataset_path "$PROMPT_DATASET_PATH" \
    --model_dtype $MODEL_DTYPE \
    --max_length $MAX_LENGTH \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --batch_size $BATCH_SIZE \
    --seed $SEED \
    --output_dir "$OUTPUT_DIR" \
