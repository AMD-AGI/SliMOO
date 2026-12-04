#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

: "${MODEL:?Set MODEL to a local Llama-3.1-70B model directory or a Hugging Face model ID.}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

python main.py \
    --model_name_or_path "$MODEL" \
    --drop_config_dir drop_configs/llama3-70b-25 \
    --sparsity 0.25 \
    --keep_edge 4 \
    --generations 30 \
    --population_size 4 \
    --offspring 64 \
    --initially_generated 128 \
    --crossover_rate 0.3 \
    --mutation_temperature 1.0 \
    --calibration_datasets fineweb_edu commonsense math code \
    --calibration_tokens 65536 \
    --calibration_sequence_length 8192 \
    --profiling_tokens 8192 \
    --survivors_per_selection 16 8 4 \
    --tokens_per_selection 2048 4096 16384
