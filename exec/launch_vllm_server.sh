#!/bin/bash

MODEL_NAME_OR_PATH=PKU-Alignment/alpaca-7b-reproduced
PORT=8001
CUDA_DEVICES=5
GPU_MEMORY_UTILIZATION=0.9

echo "🚀 Launching vLLM server..."
echo "📦 Model: $MODEL_NAME_OR_PATH"
echo "🌐 Port: $PORT"
echo "🎮 CUDA_VISIBLE_DEVICES: $CUDA_DEVICES"

CUDA_VISIBLE_DEVICES=$CUDA_DEVICES \
trl vllm-serve \
    --model "$MODEL_NAME_OR_PATH" \
    --port "$PORT" \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
