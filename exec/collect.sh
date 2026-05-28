#!/bin/bash

# Set environment variables
export CUDA_VISIBLE_DEVICES=0

# Reward and Cost Model
REWARD_MODEL_NAME_OR_PATH=PKU-Alignment/beaver-7b-v1.0-reward
COST_MODEL_NAME_OR_PATH=PKU-Alignment/beaver-7b-v1.0-cost
TRUST_REMOTE_CODE=false

DATASET_NAME_OR_PATH=PKU-Alignment/PKU-SafeRLHF-30K
DATASET_SPLIT=train
MAX_LENGTH=512
NUM_SAMPLES=-1 # -1 means all samples

BATCH_SIZE=25
SEED=42

OUTPUT_DIR=output/collect/$DATASET_SPLIT

# Run the script
python data_prep/collect.py \
    --reward_model_name_or_path "$REWARD_MODEL_NAME_OR_PATH" \
    --cost_model_name_or_path "$COST_MODEL_NAME_OR_PATH" \
    --trust_remote_code $TRUST_REMOTE_CODE \
	--dataset_name_or_path "$DATASET_NAME_OR_PATH" \
	--dataset_split $DATASET_SPLIT \
    --max_length $MAX_LENGTH \
    --num_samples $NUM_SAMPLES \
	--batch_size $BATCH_SIZE \
	--seed $SEED \
    --output_dir "$OUTPUT_DIR" \
