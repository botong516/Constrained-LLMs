#!/bin/bash

# ============== Settings ==============

export CUDA_VISIBLE_DEVICES=7

EVAL_MODE=eval # Options: 'eval', 'dual_opt'
MODEL_TYPE=multi_shot # Options: 'base', 'one_shot', 'multi_shot'

MODEL_NAME_OR_PATH=PKU-Alignment/alpaca-7b-reproduced
IS_PEFT_MODEL=false

PROMPT_DATASET_PATH=output/collect/test/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw.json

NUM_RETURN_SEQUENCES=2
NUM_SAMPLES=-1 # -1 means all samples

BATCH_SIZE=50

# ============= Arguments =============

TRUST_REMOTE_CODE=true
MODEL_DTYPE=bfloat16 # Options: 'float16', 'bfloat16', 'float'
SEED=42
MAX_LENGTH=512
TEMPERATURE=1.0
TOP_P=0.9

if [ "$EVAL_MODE" = "eval" ]; then
    OUTPUT_DIR=output/generate/$EVAL_MODE/$MODEL_TYPE
else
    OUTPUT_DIR=output/generate/$EVAL_MODE
fi

# ============ Run the script ============

python data_prep/generate.py \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --is_peft_model $IS_PEFT_MODEL \
    --trust_remote_code $TRUST_REMOTE_CODE \
    --model_dtype $MODEL_DTYPE \
    --prompt_dataset_path "$PROMPT_DATASET_PATH" \
    --max_length $MAX_LENGTH \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --num_return_sequences $NUM_RETURN_SEQUENCES \
    --num_samples $NUM_SAMPLES \
    --batch_size $BATCH_SIZE \
    --seed $SEED \
    --output_dir "$OUTPUT_DIR"
