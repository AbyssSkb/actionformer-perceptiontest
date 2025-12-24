#!/usr/bin/env python3

import argparse
import json
import os

# Add the libs directory to the path
import sys

import torch
import torch.nn as nn

sys.path.append(".")

from libs.core import load_config
from libs.datasets import make_data_loader, make_dataset
from libs.modeling import make_meta_arch


def main(args):
    """main function that handles inference"""

    """1. setup parameters / folders"""
    # parse args
    args.start_epoch = 0
    args.save_cache = False

    # load config
    cfg = load_config(args.config)

    # re-scale learning rate / # workers based on number of GPUs
    cfg["opt"]["learning_rate"] *= len(cfg["devices"])
    cfg["loader"]["num_workers"] *= len(cfg["devices"])

    # main folder for results
    cfg["output_folder"] = args.output

    """2. create dataset / dataloader"""
    # First create training dataset to get the label mapping
    train_dataset = make_dataset(
        cfg["dataset_name"],
        is_training=False,  # Don't need training augmentations
        split=["training"],
        **cfg["dataset"],
    )

    # Get the label mapping from training dataset
    train_label_dict = train_dataset.label_dict
    reverse_label_dict = train_dataset.reverse_label_dict
    print(f"Using training label mapping with {len(train_label_dict)} classes")

    # Create test dataset for inference with the same label mapping
    # Check if we should use val_dataset from config or fall back
    if "val_dataset" in cfg:
        dataset_cfg = cfg["val_dataset"]
        split = cfg.get("val_split", ["validation"])
        print(f"Using validation split from config: {split}")
    else:
        dataset_cfg = cfg["dataset"]
        split = cfg.get("val_split", ["validation"])
        print(f"Using default dataset config with split: {split}")

    test_dataset_kwargs = {
        k: v for k, v in dataset_cfg.items() if k not in ["json_file", "feat_folder"]
    }
    test_dataset_kwargs["label_dict"] = train_label_dict

    # Determine project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))

    test_dataset = make_dataset(
        cfg["dataset_name"],
        is_training=False,
        split=split,
        json_file=dataset_cfg["json_file"],
        feat_folder=dataset_cfg["feat_folder"],
        **test_dataset_kwargs,
    )

    # Set the reverse mapping
    test_dataset.reverse_label_dict = reverse_label_dict

    # Create data loader with batch_size=1 for inference
    test_loader = make_data_loader(
        test_dataset, False, None, batch_size=1, num_workers=1
    )

    """3. create model and load checkpoint"""
    # model
    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    # not ideal for multi GPU training, ok for now
    model = nn.DataParallel(model, device_ids=cfg["devices"])

    # load checkpoint
    print("=> loading checkpoint '{}'".format(args.ckpt))
    checkpoint = torch.load(
        args.ckpt, map_location=lambda storage, loc: storage.cuda(cfg["devices"][0])
    )
    # load ema model instead
    print("Loading from EMA model ...")
    model.load_state_dict(checkpoint["state_dict_ema"])
    del checkpoint

    """4. Run inference"""
    print("Starting inference on test set...")
    model.eval()

    # Store all predictions
    all_predictions = {}

    with torch.no_grad():
        for iter_idx, video_list in enumerate(test_loader):
            if iter_idx % 100 == 0:
                print(f"Processing batch {iter_idx}/{len(test_loader)}")

            # forward the model (wo. grad)
            results = model(video_list)

            # Process results for each video in the batch
            for vid_idx, result in enumerate(results):
                video_id = video_list[vid_idx]["video_id"]
                segments = result["segments"].cpu().numpy()  # N x 2
                scores = result["scores"].cpu().numpy()  # N
                labels = result["labels"].cpu().numpy()  # N

                # Convert segments back to seconds
                fps = video_list[vid_idx]["fps"]
                feat_stride = video_list[vid_idx]["feat_stride"]
                feat_num_frames = video_list[vid_idx]["feat_num_frames"]
                feat_offset = 0.5 * feat_num_frames / feat_stride

                # Convert from feature indices to time
                segments_time = (segments + feat_offset) * feat_stride / fps

                # Create predictions for this video
                predictions = []
                for i in range(len(segments)):
                    # Convert back to original label_id
                    original_label_id = reverse_label_dict.get(
                        int(labels[i]), int(labels[i])
                    )

                    pred = {
                        "label": str(original_label_id),
                        "score": str(float(scores[i])),
                        "timestamps": [
                            float(segments_time[i][0]),
                            float(segments_time[i][1]),
                        ],
                    }
                    predictions.append(pred)

                all_predictions[video_id] = {"action_localisation": predictions}

    """5. Save predictions"""
    output_file = os.path.join(project_root, "dataset/submission.json")
    print(f"Saving predictions to {output_file}")

    with open(output_file, "w") as f:
        json.dump(all_predictions, f, indent=2)

    print(f"Inference completed! Predictions saved to {output_file}")
    print(f"Generated predictions for {len(all_predictions)} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inference script for temporal action localization"
    )
    parser.add_argument("config", type=str, metavar="DIR", help="path to a config file")
    parser.add_argument("ckpt", type=str, metavar="DIR", help="path to a checkpoint")
    parser.add_argument(
        "-o", "--output", default="./results", help="folder to output results"
    )
    args = parser.parse_args()
    main(args)
