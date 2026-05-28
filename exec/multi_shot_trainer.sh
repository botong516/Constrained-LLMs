#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_PROJECT="constrained-llm-dpo"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

# ============== Settings ==============

IF_RESAMPLING=true

NUM_ITERATIONS=4
SAFETY_IMPROVEMENT=6

MODEL_NAME_OR_PATH=PKU-Alignment/alpaca-7b-reproduced
IS_PEFT_MODEL=false

# Dual
INIT_LAM=0.511
IS_WARM_START=true
STEP_SIZE=0.01

FASTER_EVAL=false

# ============= Training Parameters ==============

LEARNING_RATE=5e-4
BETA=0.1

NUM_TRAIN_EPOCHS=$NUM_ITERATIONS
MAX_STEPS=-1

PER_DEVICE_TRAIN_BATCH_SIZE=7
PER_DEVICE_EVAL_BATCH_SIZE=7
GRAD_ACCUM_STEPS=1
GRAD_CHECKPOINTING=true

SAVE_STRATEGY=epoch
SAVE_STEPS=300
EVAL_STRATEGY=steps
EVAL_STEPS=500
LOGGING_STEPS=50

LR_SCHEDULER_TYPE=cosine
MIN_LR_RATE=1e-4
WARMUP_STEPS=100
OPTIMIZER_TYPE=paged_adamw_32bit

# LoRA
LORA_R=8
LORA_ALPHA=16
LORA_DROPOUT=0.05

# ============= Arguments =============

SCORES_PATH=output/score/dual_opt/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_train_n26874_raw_alpaca-7b-reproduced_seed42_n1000_nret128_vllm_reward_cost_scores_accel.pt

# Primal
DATASET_PATH=output/collect/train/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_train_n26874_raw.json
EVAL_DATASET_PATH=output/collect/test/PKU-SafeRLHF-30K_beaver-7b-v1.0-reward_test_n2989_raw.json

MODEL_DTYPE=bfloat16
SEED=42

MAX_PROMPT_LENGTH=512
MAX_LENGTH=512

if [ "$IF_RESAMPLE" = false ]; then
    OUTPUT_DIR=output/one_shot_reproduce/safety_impr${SAFETY_IMPROVEMENT}_T${NUM_ITERATIONS}_$TIMESTAMP
else
    OUTPUT_DIR=output/multi_shot/safety_impr${SAFETY_IMPROVEMENT}_T${NUM_ITERATIONS}_$TIMESTAMP
fi

# Run the Python script
accelerate launch \
    --main_process_port 29500 \
    --multi_gpu \
    --gpu_ids 0,1,2,3,4 \
    --num_processes 5 \
    trainers/multi_shot_trainer.py \
    --if_resampling $IF_RESAMPLING \
    --num_iterations $NUM_ITERATIONS \
    --is_warm_start $IS_WARM_START \
    --is_peft_model $IS_PEFT_MODEL \
    --safety_improvement $SAFETY_IMPROVEMENT \
    --init_lam $INIT_LAM \
    --scores_path $SCORES_PATH \
    --step_size $STEP_SIZE \
    --faster_eval $FASTER_EVAL \
    --model_name_or_path "$MODEL_NAME_OR_PATH" \
    --tokenizer_name "$TOKENIZER_NAME" \
    --dataset_path "$DATASET_PATH" \
    --eval_dataset_path "$EVAL_DATASET_PATH" \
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
    --min_lr_rate $MIN_LR_RATE \
    --warmup_steps $WARMUP_STEPS \
    --optimizer_type "$OPTIMIZER_TYPE"

echo "Execution completed."