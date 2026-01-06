#!/bin/bash

# ==============================================================================
# ActionFormer Training Script for Perception Test Dataset
# Optimized for the current environment (/home/abyss/ActionFormer)
# ==============================================================================

# Exit on error
set -e

# Parse arguments
SKIP_TRAIN=false
SKIP_INFER=false

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --skip-train) SKIP_TRAIN=true ;;
        --skip-inference) SKIP_INFER=true ;;
        --eval-only) SKIP_TRAIN=true; SKIP_INFER=true ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Determine the absolute path of the project root
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ACTIONFORMER_DIR="${PROJECT_ROOT}/actionformer_release"
EVAL_DIR="${PROJECT_ROOT}/evaluation"
DATASET_DIR="${PROJECT_ROOT}/dataset"
VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python3"

# Workaround for CUDA JIT compilation errors (nvrtc compilation failed)
export PYTORCH_JIT=0
export PYTORCH_FUSER=fuser0

echo "------------------------------------------------------------"
echo "🚀 Starting ActionFormer Pipeline"
echo "Project Root: ${PROJECT_ROOT}"
echo "Skip Train: ${SKIP_TRAIN}, Skip Inference: ${SKIP_INFER}"
echo "------------------------------------------------------------"

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Use venv python if it exists, otherwise fallback to system python3
if [ -f "$VENV_PYTHON" ]; then
    PYTHON_CMD="$VENV_PYTHON"
    echo "Using VENV Python: ${PYTHON_CMD}"
else
    PYTHON_CMD="python3"
    if ! command_exists python3; then
        PYTHON_CMD="python"
    fi
    echo "Using System Python: ${PYTHON_CMD}"
fi

# Step 1: Check Dependencies
echo "📦 [Step 1/4] Checking dependencies..."
$PYTHON_CMD -c "import torch; import yaml; import pandas; print('✅ Core dependencies found.')" || {
    echo "❌ Error: Missing dependencies in ${PYTHON_CMD}."
    echo "Please ensure you have activated your environment or installed requirements."
    exit 1
}

# Step 2: Compile NMS (C++ extension)
echo "🛠️ [Step 2/4] Checking/Compiling NMS extension..."
cd "${ACTIONFORMER_DIR}/libs/utils"

# Check if compiled .so exists and is importable
SHOULD_COMPILE=false
if [ -z "$(ls nms_1d_cpu*.so 2>/dev/null)" ]; then
    echo "NMS extension (.so) not found. Attempting to compile..."
    SHOULD_COMPILE=true
else
    # Try to import it (must import torch first to load shared libraries)
    if ! $PYTHON_CMD -c "import torch; import nms_1d_cpu" >/dev/null 2>&1; then
        echo "NMS extension found but failed to import (likely environment mismatch). Recompiling..."
        SHOULD_COMPILE=true
        # Clean up old build and so files to ensure a fresh build
        rm -rf build nms_1d_cpu*.so
    else
        echo "✅ NMS extension found and verified."
    fi
fi

if [ "$SHOULD_COMPILE" = true ]; then
    $PYTHON_CMD setup.py build_ext --inplace || {
        echo "❌ Error: Compilation failed. NMS is required for this project."
        exit 1
    }
    echo "✅ Compilation successful."
fi

# Step 3: Training
if [ "$SKIP_TRAIN" = false ]; then
    echo "🏋️ [Step 3/4] Starting training..."
    cd "${ACTIONFORMER_DIR}"
    $PYTHON_CMD ./train.py ./configs/perception_test.yaml --output perception_test_full_training
    echo "✅ Training completed!"
else
    echo "⏩ [Step 3/4] Skipping training."
fi

# Step 4: Inference & Evaluation
echo "🔍 [Step 4/4] Running inference & evaluation..."
cd "${ACTIONFORMER_DIR}"
LATEST_CKPT=$(ls -t "${PROJECT_ROOT}/ckpt/perception_test_perception_test_full_training/"epoch_*.pth.tar 2>/dev/null | head -n 1 || true)

if [ "$SKIP_INFER" = false ]; then
    if [ -n "$LATEST_CKPT" ]; then
        echo "Using latest checkpoint: ${LATEST_CKPT}"
        $PYTHON_CMD ./inference.py ./configs/perception_test.yaml "${LATEST_CKPT}"
    else
        echo "❌ Error: No checkpoint found to run inference. Please train first or use --skip-inference if submission.json exists."
        exit 1
    fi
else
    echo "⏩ Skipping inference."
fi

echo "📊 Running evaluation..."
cd "${EVAL_DIR}"
if [ -f "${DATASET_DIR}/submission.json" ]; then
    $PYTHON_CMD evaluation.py -r "${DATASET_DIR}/submission.json" --config test_data_paths.yaml
else
    echo "❌ Error: submission.json not found at ${DATASET_DIR}/submission.json"
    exit 1
fi

echo "------------------------------------------------------------"
echo "✨ All tasks finished!"
echo "------------------------------------------------------------"