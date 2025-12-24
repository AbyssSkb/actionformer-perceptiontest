import os
import sys

# Add the main project directory to path to use its libs
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(os.path.join(project_root, "actionformer_release"))

import argparse
import json
import os

import numpy as np
from libs.core import load_config
from libs.datasets import make_dataset
from libs.utils import ANETdetection


def get_score(cfg, results_file):
    """Calculate mAP score from saved results

    Args:
        cfg: Configuration dictionary
        results_file: Path to the results JSON file

    Returns:
        float: Average mAP score
    """
    # Load results file
    if not os.path.exists(results_file):
        print(f"No results file found at {results_file}")
        return 0.0

    with open(results_file, "r") as f:
        results_dict = json.load(f)

    # Transform into flat format with numpy arrays
    flat_results = {
        "video-id": [],
        "t-start": [],
        "t-end": [],
        "label": [],
        "score": [],
    }

    for vid_id, vid_data in results_dict.items():
        if "action_localisation" in vid_data:
            for action in vid_data["action_localisation"]:
                flat_results["video-id"].append(vid_id)
                flat_results["t-start"].append(float(action["timestamps"][0]))
                flat_results["t-end"].append(float(action["timestamps"][1]))
                flat_results["label"].append(int(action["label"]))
                flat_results["score"].append(float(action["score"]))

    print(
        f"Loaded {len(flat_results['video-id'])} action localizations from {results_file}"
    )

    # Convert lists to numpy arrays
    flat_results["t-start"] = np.array(flat_results["t-start"])
    flat_results["t-end"] = np.array(flat_results["t-end"])
    flat_results["label"] = np.array(flat_results["label"])
    flat_results["score"] = np.array(flat_results["score"])

    # Create dataset to get ground truth info
    dataset = make_dataset(
        cfg["dataset_name"], False, cfg["val_split"], **cfg["dataset"]
    )
    print(f"Created evaluation dataset with {len(dataset)} videos")

    # Setup evaluator
    db_vars = dataset.get_attributes()
    evaluator = ANETdetection(
        dataset.json_file,
        split=dataset.split[0],
        tiou_thresholds=db_vars["tiou_thresholds"],
    )

    # Load results and calculate mAP
    _, average_mAP, _ = evaluator.evaluate(flat_results, verbose=True)

    print("\nEvaluation Results for my_method on test set:")
    print(f"Average mAP: {average_mAP * 100:.2f}%")

    return average_mAP


import traceback


def main():
    try:
        print("Starting main evaluation...")
        parser = argparse.ArgumentParser(description="评估模型性能")
        parser.add_argument(
            "--config",
            "-c",
            type=str,
            default="test_data_paths.yaml",
            help="配置文件路径 (默认: test_data_paths.yaml)",
        )
        parser.add_argument(
            "--results",
            "-r",
            type=str,
            default="sample_submission.json",
            help="结果文件路径 (默认: sample_submission.json)",
        )
        parser.add_argument("--verbose", "-v", action="store_true", help="显示详细输出")

        args = parser.parse_args()

        # 加载配置
        print(f"Loading config from {args.config}...")
        cfg = load_config(args.config)
        print("Config loaded successfully.")

        # 计算分数
        print(f"Calculating score using results from {args.results}...")
        score = get_score(cfg, args.results)
        print(f"Score calculation finished. Average mAP: {score * 100:.2f}%")

        if args.verbose:
            print(f"最终mAP分数: {score * 100:.2f}%")
    except Exception:
        print("An error occurred during evaluation:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
