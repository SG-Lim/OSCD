#!/bin/bash

# --- Environment Setup ---
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# --- Directory Setup ---
BASE_OUT_DIR="tmp/oscd"
OUT_DIR="${BASE_OUT_DIR}"
LOG_FILE="${OUT_DIR}/train.log"
mkdir -p "$OUT_DIR"

# --- Training Launch ---
nohup uv run main.py \
    --output_dir "$OUT_DIR" \
    --gradient_accumulation_steps 64 >> "$LOG_FILE" 2>&1 &

MAIN_PID=$!
disown $MAIN_PID 
