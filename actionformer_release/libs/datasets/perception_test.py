import json
import os

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .data_utils import truncate_feats
from .datasets import register_dataset


@register_dataset("perception_test")
class PerceptionTestDataset(Dataset):
    def __init__(
        self,
        is_training,  # if in training mode
        split,  # split, a tuple/list allowing concat of subsets
        feat_folder,  # folder for features
        json_file,  # json file for annotations
        feat_stride,  # temporal stride of the feats
        num_frames,  # number of frames for each feat
        default_fps,  # default fps
        downsample_rate,  # downsample rate for feats
        max_seq_len,  # maximum sequence length during training
        trunc_thresh,  # threshold for truncate an action segment
        crop_ratio,  # a tuple (e.g., (0.9, 1.0)) for random cropping
        input_dim,  # input feat dim
        num_classes,  # number of action categories
        file_prefix,  # feature file prefix if any
        file_ext,  # feature file extension if any
        force_upsampling,  # force to upsample to max_seq_len
        audio_feat_folder=None,  # folder for audio features (optional)
        use_audio=False,  # whether to use audio features
        label_dict=None,  # pre-existing label dictionary (for inference)
    ):
        # file path
        assert os.path.exists(feat_folder) and os.path.exists(json_file)
        assert isinstance(split, tuple) or isinstance(split, list)
        assert crop_ratio == None or len(crop_ratio) == 2
        self.feat_folder = feat_folder
        self.audio_feat_folder = audio_feat_folder
        self.use_audio = use_audio and audio_feat_folder is not None

        if file_prefix is not None:
            self.file_prefix = file_prefix
        else:
            self.file_prefix = ""
        self.file_ext = file_ext
        self.json_file = json_file
        self.task = "action_localisation"

        # perception test uses variable length features
        self.force_upsampling = force_upsampling

        # split / training mode
        self.split = split
        self.is_training = is_training

        # features meta info
        self.feat_stride = feat_stride
        self.num_frames = num_frames
        self.input_dim = input_dim
        self.default_fps = default_fps
        self.downsample_rate = downsample_rate
        self.max_seq_len = max_seq_len
        self.trunc_thresh = trunc_thresh
        self.num_classes = num_classes
        self.label_dict = label_dict  # Use provided label_dict if available
        self.crop_ratio = crop_ratio

        # load database and select the subset
        dict_db, label_dict = self._load_json_db(self.json_file)

        if self.label_dict is None:
            # We are building the label_dict from the current shard
            if num_classes > 1 and len(label_dict) != num_classes:
                print(
                    f"Warning: dataset found {len(label_dict)} classes, but config expected {num_classes}"
                )
                # We'll allow it but warn, as long as it doesn't exceed num_classes
                assert len(label_dict) <= num_classes, (
                    f"Found {len(label_dict)} classes, which exceeds config's {num_classes}. Check if you are using the correct split/JSON."
                )

        self.data_list = dict_db
        if self.label_dict is None:
            self.label_dict = label_dict

        # dataset specific attributes
        self.db_attributes = {
            "dataset_name": "Perception Test",
            "tiou_thresholds": np.linspace(0.1, 0.9, 9),  # Different from ActivityNet
            "empty_label_ids": [],
        }

    def get_attributes(self):
        return self.db_attributes

    def _load_json_db(self, json_file):
        # load database and select the subset
        with open(json_file, "r") as fid:
            json_data = json.load(fid)

        # build label dictionary from training data and create a mapping to continuous indices
        if self.label_dict is None:
            # First, collect all unique label_ids
            all_label_ids = set()
            for video_id, video_data in json_data.items():
                if "action_localisation" in video_data:
                    for action in video_data["action_localisation"]:
                        all_label_ids.add(action["label_id"])

            # Create a mapping from original label_id to continuous indices 0, 1, 2, ...
            sorted_label_ids = sorted(list(all_label_ids))
            label_dict = {
                original_id: new_id
                for new_id, original_id in enumerate(sorted_label_ids)
            }
            print(f"Created label mapping: {len(label_dict)} classes")
            print(
                f"Original label_ids range: {min(sorted_label_ids)} - {max(sorted_label_ids)}"
            )
            print(f"Mapped to continuous range: 0 - {len(label_dict) - 1}")
        else:
            label_dict = self.label_dict

        # Store the reverse mapping for inference
        self.reverse_label_dict = {v: k for k, v in label_dict.items()}

        # fill in the db (immutable afterwards)
        dict_db = tuple()
        for video_id, video_data in json_data.items():
            # For test split, we don't have real annotations, so we create dummy ones
            if any("test" in s.lower() for s in self.split):
                # Test data - no real annotations
                segments = None
                labels = None
                # Estimate duration from feature file if available
                try:
                    feat_file = os.path.join(
                        self.feat_folder, self.file_prefix + video_id + self.file_ext
                    )
                    if os.path.exists(feat_file):
                        feats = np.load(feat_file)
                        # Estimate duration based on feature length and default fps
                        # Assuming features are extracted at some regular interval
                        duration = feats.shape[0] * self.feat_stride / self.default_fps
                    else:
                        duration = 10.0  # default duration
                except:
                    duration = 10.0  # default duration
            else:
                # Training/validation data - use real annotations
                if (
                    "action_localisation" in video_data
                    and len(video_data["action_localisation"]) > 0
                ):
                    actions = video_data["action_localisation"]
                    num_acts = len(actions)
                    segments = np.zeros([num_acts, 2], dtype=np.float32)
                    labels = np.zeros(
                        [
                            num_acts,
                        ],
                        dtype=np.int64,
                    )

                    # Find the maximum timestamp to estimate duration
                    max_timestamp = 0
                    for action in actions:
                        max_timestamp = max(max_timestamp, max(action["timestamps"]))

                    # Convert microseconds to seconds
                    duration = max_timestamp / 1e6

                    for idx, action in enumerate(actions):
                        # Convert timestamps from microseconds to seconds
                        segments[idx][0] = action["timestamps"][0] / 1e6
                        segments[idx][1] = action["timestamps"][1] / 1e6
                        if self.num_classes == 1:
                            labels[idx] = 0
                        else:
                            if action["label_id"] in label_dict:
                                labels[idx] = label_dict[action["label_id"]]
                            else:
                                # Fallback or skip
                                labels[idx] = (
                                    0  # Assign to class 0 or handle appropriately
                                )
                else:
                    segments = None
                    labels = None
                    duration = 10.0  # default duration

            dict_db += (
                {
                    "id": video_id,
                    "fps": self.default_fps,
                    "duration": duration,
                    "segments": segments,
                    "labels": labels,
                },
            )

        return dict_db, label_dict

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # directly return a (truncated) data point (so it is very fast!)
        # auto batching will be disabled in the subsequent dataloader
        # instead the model will need to decide how to batch / preporcess the data

        # For training, we need to ensure we return a sample with valid segments
        # If a sample has no valid segments after processing, we'll try the next one
        max_attempts = 10  # Prevent infinite loops
        attempts = 0

        while attempts < max_attempts:
            current_idx = (idx + attempts) % len(self.data_list)
            video_item = self.data_list[current_idx]

            # Try to process this sample
            try:
                data_dict = self._process_sample(video_item)

                # If training and no valid segments, try next sample
                if self.is_training and data_dict["segments"] is None:
                    attempts += 1
                    continue

                return data_dict

            except Exception:
                # If there's an error processing this sample, try the next one
                attempts += 1
                continue

        # If we can't find a valid sample after max_attempts, return the original
        return self._process_sample(self.data_list[idx])

    def _process_sample(self, video_item):
        # load video features
        filename = os.path.join(
            self.feat_folder, self.file_prefix + video_item["id"] + self.file_ext
        )
        feats = np.load(filename).astype(np.float32)

        # load audio features if needed
        if self.use_audio:
            audio_filename = os.path.join(
                self.audio_feat_folder,
                self.file_prefix + video_item["id"] + self.file_ext,
            )
            audio_feats = np.load(audio_filename).astype(np.float32)
            # For now, we'll concatenate video and audio features
            # This is a simple fusion approach - could be improved
            # Need to handle different temporal dimensions
            min_len = min(feats.shape[0], audio_feats.shape[0])
            feats = feats[:min_len]
            audio_feats = audio_feats[:min_len]
            feats = np.concatenate([feats, audio_feats], axis=1)

        # we support both fixed length features / variable length features
        # case 1: variable length features for training
        if self.feat_stride > 0 and (not self.force_upsampling):
            # var length features
            feat_stride, num_frames = self.feat_stride, self.num_frames
            # only apply down sampling here
            if self.downsample_rate > 1:
                feats = feats[:: self.downsample_rate, :]
                feat_stride = self.feat_stride * self.downsample_rate
        # case 2: variable length features for input, yet resized for training
        elif self.feat_stride > 0 and self.force_upsampling:
            feat_stride = (
                float((feats.shape[0] - 1) * self.feat_stride + self.num_frames)
                / self.max_seq_len
            )
            # center the features
            num_frames = feat_stride
        # case 3: fixed length features for input
        else:
            # deal with fixed length feature, recompute feat_stride, num_frames
            seq_len = feats.shape[0]
            assert seq_len <= self.max_seq_len
            if self.force_upsampling:
                # reset to max_seq_len
                seq_len = self.max_seq_len
            feat_stride = video_item["duration"] * video_item["fps"] / seq_len
            # center the features
            num_frames = feat_stride
        feat_offset = 0.5 * num_frames / feat_stride

        # T x C -> C x T
        feats = torch.from_numpy(np.ascontiguousarray(feats.transpose()))

        # resize the features if needed
        if (feats.shape[-1] != self.max_seq_len) and self.force_upsampling:
            resize_feats = F.interpolate(
                feats.unsqueeze(0),
                size=self.max_seq_len,
                mode="linear",
                align_corners=False,
            )
            feats = resize_feats.squeeze(0)

        # convert time stamp (in second) into temporal feature grids
        # ok to have small negative values here
        if video_item["segments"] is not None:
            segments = torch.from_numpy(
                video_item["segments"] * video_item["fps"] / feat_stride - feat_offset
            )
            labels = torch.from_numpy(video_item["labels"])
            # for perception test, we have variable length videos
            # here is a quick fix for training
            if self.is_training:
                vid_len = feats.shape[1] + feat_offset
                valid_seg_list, valid_label_list = [], []
                for seg, label in zip(segments, labels):
                    if seg[0] >= vid_len:
                        # skip an action outside of the feature map
                        continue
                    # skip an action that is mostly outside of the feature map
                    ratio = (min(seg[1].item(), vid_len) - seg[0].item()) / (
                        seg[1].item() - seg[0].item()
                    )
                    if ratio >= self.trunc_thresh:
                        valid_seg_list.append(seg.clamp(max=vid_len))
                        # some weird bug here if not converting to size 1 tensor
                        valid_label_list.append(label.view(1))
                if len(valid_seg_list) > 0:
                    segments = torch.stack(valid_seg_list, dim=0)
                    labels = torch.cat(valid_label_list)
                else:
                    # If no valid segments after filtering, skip this sample during training
                    # This shouldn't happen often, but we need to handle it gracefully
                    segments, labels = None, None
        else:
            segments, labels = None, None

        # return a data dict
        data_dict = {
            "video_id": video_item["id"],
            "feats": feats,  # C x T
            "segments": segments,  # N x 2
            "labels": labels,  # N
            "fps": video_item["fps"],
            "duration": video_item["duration"],
            "feat_stride": feat_stride,
            "feat_num_frames": num_frames,
        }

        # no truncation is needed
        # truncate the features during training
        if self.is_training and (segments is not None):
            data_dict = truncate_feats(
                data_dict,
                self.max_seq_len,
                self.trunc_thresh,
                feat_offset,
                self.crop_ratio,
            )

        return data_dict
