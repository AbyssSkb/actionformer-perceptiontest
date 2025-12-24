# ActionFormer for Perception Test (TAL)

ActionFormer is a powerful framework for **Temporal Action Localization (TAL)**. This repository contains an adapted version of ActionFormer specifically tailored for the **Perception Test** dataset, including optimized training pipelines and evaluation scripts.

## 🛠️ Installation & Setup

### 1. Prerequisites

- **Linux** (Tested on Ubuntu 22.04)
- **NVIDIA GPU** + CUDA 11.3+
- **GCC** (for C++ NMS extension compilation)

### 2. Environment Setup

We recommend using [uv](https://github.com/astral-sh/uv) for dependency management.

```bash

# Create and sync the environment (Automatically handles PyTorch CUDA index)
uv sync
source .venv/bin/activate
```

---

## 🚀 How to Run

### The "One-Step" Script

The included `run_actionformer.sh` is the easiest way to run the pipeline.

```bash
# Run the full pipeline (Train -> Infer -> Evaluate)
./run_actionformer.sh

# Skip training and inference, just run evaluation (requires submission.json)
./run_actionformer.sh --eval-only

# Skip training, run inference on existing checkpoint
./run_actionformer.sh --skip-train
```

### Manual Commands

- **Training**:
  ```bash
  python actionformer_release/train.py actionformer_release/configs/perception_test.yaml --output experiments
  ```
- **Inference**:
  ```bash
  python actionformer_release/inference.py actionformer_release/configs/perception_test.yaml ckpt/your_model.pth.tar
  ```
- **Evaluation**:
  ```bash
  python evaluation/evaluation.py -v -r dataset/submission.json --config evaluation/test_data_paths.yaml
  ```

---

## 📁 Repository Structure

```text
.
├── actionformer_release/    # Core logic, model, and training scripts
├── evaluation/              # Evaluation tools
├── dataset/                 # (LOCAL ONLY) Place data/features here
├── pyproject.toml           # Project dependencies (uv managed)
├── uv.lock                  # Locked dependency versions
├── run_actionformer.sh      # All-in-one automation script
└── README.md                # Project documentation
```

---

## 📊 Evaluation Metrics

The evaluation script calculates the interpolated **Mean Average Precision (mAP)** across multiple tIoU thresholds (0.1 to 0.9).

Current baseline (1 epoch quick run):

- **Avg mAP**: 2.71%
- **tIoU=0.10**: 6.79%

---

## 🛡️ License & Acknowledgements

This project is based on the original [ActionFormer](https://github.com/happyharrycn/actionformer_release) repository. We thank the authors for their excellent work.
