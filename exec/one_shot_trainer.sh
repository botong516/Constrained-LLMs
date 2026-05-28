#!/bin/bash

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_PROJECT="constrained-llm-dpo"

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

# Define arguments
# Options: safer or better or None
# CRITERION=safer
# CRITERION=better
CRITERION=None

SEED=42

# Primal
MODEL_NAME_OR_PATH=PKU-Alignment/alpaca-7b-reproduced
TOKENIZER_NAME=PKU-Alignment/alpaca-7b-reproduced
MODEL_DTYPE=bfloat16
DATASET_PATH=output/collect/train/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_train_n26874_raw.json

# Dual
SCORES_PATH=output/score/dual_opt/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_train_n26874_raw_alpaca-7b-reproduced_seed42_n1000_nret128_vllm_reward_cost_scores_accel.pt
SAFETY_IMPROVEMENT=3
KL_COEFF=0.1
INIT_LAM=1
STEP_SIZE=4
NUM_STEPS=200

if [ "$CRITERION" = "safer" ]; then
    OUTPUT_DIR=output/one_shot/safety_only_$TIMESTAMP
elif [ "$CRITERION" = "better" ]; then
    OUTPUT_DIR=output/one_shot/helpfulness_only_$TIMESTAMP
else
    OUTPUT_DIR=output/one_shot/safety_impr${SAFETY_IMPROVEMENT}_$TIMESTAMP
fi

# Parameters that control the training
MAX_PROMPT_LENGTH=512
MAX_LENGTH=512

LEARNING_RATE=5e-4
BETA=0.1

NUM_TRAIN_EPOCHS=3
MAX_STEPS=-1

PER_DEVICE_TRAIN_BATCH_SIZE=5
PER_DEVICE_EVAL_BATCH_SIZE=5
GRAD_ACCUM_STEPS=1
GRAD_CHECKPOINTING=true

SAVE_STRATEGY=steps
SAVE_STEPS=600
EVAL_STRATEGY=steps
EVAL_STEPS=600
LOGGING_STEPS=50

LR_SCHEDULER_TYPE=cosine
WARMUP_STEPS=100
OPTIMIZER_TYPE=paged_adamw_32bit

# LoRA
LORA_R=8
LORA_ALPHA=16
LORA_DROPOUT=0.05

# Run the Python script
accelerate launch \
    --multi_gpu \
    --gpu_ids 0,1,2 \
    --num_processes 3 \
    trainers/one_shot_trainer.py \
    --criterion "$CRITERION" \
    --scores_path "$SCORES_PATH" \
    --safety_improvement $SAFETY_IMPROVEMENT \
    --kl_coeff $KL_COEFF \
    --init_lam $INIT_LAM \
    --step_size $STEP_SIZE \
    --num_steps $NUM_STEPS \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --tokenizer_name "$TOKENIZER_NAME" \
    --dataset_path "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
	--model_dtype "$MODEL_DTYPE" \
    --seed $SEED \
    --max_prompt_length $MAX_PROMPT_LENGTH \
    --max_length $MAX_LENGTH \
    --learning_rate $LEARNING_RATE \
    --beta $BETA \
    --num_train_epochs $NUM_TRAIN_EPOCHS \
    --max_steps $MAX_STEPS \
    --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
    --per_device_eval_batch_size $PER_DEVICE_EVAL_BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --gradient_checkpointing $GRAD_CHECKPOINTING \
    --save_strategy "$SAVE_STRATEGY" \
    --save_steps $SAVE_STEPS \
    --eval_strategy "$EVAL_STRATEGY" \
    --eval_steps $EVAL_STEPS \
    --logging_steps $LOGGING_STEPS \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --lr_scheduler_type "$LR_SCHEDULER_TYPE" \
    --warmup_steps $WARMUP_STEPS \
    --optimizer_type "$OPTIMIZER_TYPE"

echo "Execution completed."