#!/bin/bash

# ==============================================================================
# ActionFormer Test Set Inference Script
# ==============================================================================

# Exit on error
set -e

# Determine the absolute path of the project root
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ACTIONFORMER_DIR="${PROJECT_ROOT}/actionformer_release"
DATASET_DIR="${PROJECT_ROOT}/dataset"
EVAL_DIR="${PROJECT_ROOT}/evaluation"
VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python3"
CKPT_DIR="${PROJECT_ROOT}/ckpt/perception_test_perception_test_full_training"

# Workaround for CUDA JIT errors
export PYTORCH_JIT=0
export PYTORCH_FUSER=fuser0

# Use venv python if it exists
if [ -f "$VENV_PYTHON" ]; then
    PYTHON_CMD="$VENV_PYTHON"
    echo "Using VENV Python: ${PYTHON_CMD}"
else
    PYTHON_CMD="python3"
    echo "Using System Python: ${PYTHON_CMD}"
fi

echo "------------------------------------------------------------"
echo "🚀 Starting ActionFormer Inference on TEST Set"
echo "------------------------------------------------------------"

# Find the latest checkpoint
LATEST_CKPT=$(ls -t "${CKPT_DIR}/"epoch_*.pth.tar 2>/dev/null | head -n 1 || true)

if [ -z "$LATEST_CKPT" ]; then
    echo "❌ Error: No checkpoint found in ${CKPT_DIR}."
    echo "Please train the model first."
    exit 1
fi

echo "Using checkpoint: ${LATEST_CKPT}"

# Create a temporary config file for test set
CONFIG_FILE="${ACTIONFORMER_DIR}/configs/perception_test.yaml"
TEST_CONFIG_FILE="${ACTIONFORMER_DIR}/configs/perception_test_testset_tmp.yaml"

echo "Creating temporary test config: ${TEST_CONFIG_FILE}"
cp "${CONFIG_FILE}" "${TEST_CONFIG_FILE}"

# Modify the config to point to the TEST set
# We use sed to replace validation paths with test paths
# 1. Update verification json
sed -i 's|dataset/raw/challenge_action_localisation_valid.json|dataset/raw/challenge_action_localisation_test.json|g' "${TEST_CONFIG_FILE}"
# 2. Update verification features folder
sed -i 's|dataset/raw/action_localisation_valid_video_features|dataset/raw/action_localisation_test_video_features|g' "${TEST_CONFIG_FILE}"
# 3. Update split name from validation to test (if the dataset loader supports it, otherwise 'validation' is often used as a placeholder key in config)
# But for safety, let's keep the key structure but ensure the paths are correct.
# The inference.py script uses 'val_dataset' key by default if it exists.

echo "📋 Modified Config Content (Validation Section):"
grep -A 10 "val_dataset:" "${TEST_CONFIG_FILE}"

# Run Inference
echo "🔍 Running inference..."
cd "${ACTIONFORMER_DIR}"
$PYTHON_CMD ./inference.py "${TEST_CONFIG_FILE}" "${LATEST_CKPT}" --output "${PROJECT_ROOT}/dataset/submission_test.json"

# Clean up
rm "${TEST_CONFIG_FILE}"

echo "------------------------------------------------------------"
echo "✅ Inference finished!"
echo "📄 Results saved to: ${PROJECT_ROOT}/dataset/submission.json"

echo "📊 Running evaluation on TEST set (using provided local labels)..."
cd "${EVAL_DIR}"
$PYTHON_CMD evaluation.py -r "${PROJECT_ROOT}/dataset/submission.json" --config test_set_evaluation.yaml

echo "------------------------------------------------------------"
echo "✨ All tasks finished!"
echo "------------------------------------------------------------"
