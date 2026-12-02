#!/usr/bin/env python3
"""Evaluate the one-second map peak with the project's standard FDE metric."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from integration.motion_inputs import _motion_sample, _predict_relative_poses
from integration.predictor import make_pose_estimator
from osl.config import validate_osl_config
from osl.evaluate import Metrics
from osl.runner import device_batch, make_dataset, make_model
from osl.trajectory_fde import build_prw_pairs, one_second_channel, prw_annotation_rows


def _prw_frame_names(root, split):
    key = "img_index_test" if split == "test" else "img_index_train"
    values = loadmat(root / f"frame_{split}.mat")[key].reshape(-1)
    return [str(np.asarray(value).reshape(-1)[0]) for value in values]


def _read_prw_pairs(root, split, frame_gap):
    names = _prw_frame_names(root, split)
    boxes = {}
    for index, name in enumerate(names, 1):
        path = root / "annotations" / f"{name}.jpg.mat"
        boxes[name] = prw_annotation_rows(loadmat(path))
        if index % 1000 == 0:
            print(f"read {split} annotations: {index}/{len(names)}", flush=True)
    pairs = build_prw_pairs(names, boxes, frame_gap=frame_gap)
    if not pairs:
        raise ValueError(f"No same-ID PRW pairs with an exact {frame_gap}-frame gap")
    return pairs


class PRWOneSecondDataset(Dataset):
    """PRW same-ID pairs exactly 25 video frames apart, with source-only inputs."""

    def __init__(self, root, pairs, image_size, person_crop, pose_estimator=None):
        self.root = Path(root)
        self.pairs = pairs
        self.image_size = tuple(image_size)
        self.person_crop = person_crop
        self.pose_estimator = pose_estimator
        self.pose_fusion = pose_estimator is not None
        self.by_frame = {}
        for index, pair in enumerate(pairs):
            self.by_frame.setdefault(pair["source_frame"], []).append(index)
        self.pose_by_index = {}

    def __len__(self):
        return len(self.pairs)

    def _poses_for_frame(self, frame_name):
        indices = self.by_frame[frame_name]
        missing = [index for index in indices if index not in self.pose_by_index]
        if not missing:
            return
        path = self.root / "frames" / f"{frame_name}.jpg"
        image = Image.open(path).convert("RGB")
        boxes = [self.pairs[index]["bbox_xywh"] for index in missing]
        boxes_xyxy = np.asarray(
            [[x, y, x + width, y + height] for x, y, width, height in boxes],
            dtype=np.float32,
        )
        poses = _predict_relative_poses(self.pose_estimator, image, boxes_xyxy)
        self.pose_by_index.update(zip(missing, poses))

    def __getitem__(self, index):
        pair = self.pairs[index]
        path = self.root / "frames" / f"{pair['source_frame']}.jpg"
        image = Image.open(path).convert("RGB")
        x, y, width, height = pair["bbox_xywh"]
        box_xyxy = [x, y, x + width, y + height]
        pixels, box, crop, scale, offset = _motion_sample(
            image, box_xyxy, self.image_size, self.person_crop
        )
        tx, ty = pair["target_bottom_center_xy"]
        target = [tx * scale[0] + offset[0], ty * scale[1] + offset[1]]
        result = {
            "image": torch.from_numpy(pixels.copy()),
            "bbox": torch.from_numpy(box.copy()),
            "target": torch.tensor(target, dtype=torch.float32),
            "original_target": torch.tensor([tx, ty], dtype=torch.float32),
            "original_foot": torch.tensor([x + width / 2, y + height], dtype=torch.float32),
            "height": torch.tensor(height, dtype=torch.float32),
            "sequence": pair["source_frame"].rsplit("_", 1)[0],
            "frame": int(pair["source_frame"].rsplit("_", 1)[1]),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "offset": torch.tensor(offset, dtype=torch.float32),
        }
        if crop is not None:
            result["person_crop"] = torch.from_numpy(crop.copy())
        if self.pose_fusion:
            if index not in self.pose_by_index:
                self._poses_for_frame(pair["source_frame"])
            result["pose"] = torch.from_numpy(self.pose_by_index[index].copy())
        return result


def _load_config(path):
    return yaml.safe_load(Path(path).read_text())


def _make_prw_dataset(args, cfg, variant, device):
    prw_cfg = _load_config(args.prw_config)
    prw_root = Path(args.prw_root or prw_cfg["prw"]["root"])
    pairs = _read_prw_pairs(prw_root, args.prw_split, args.frame_gap)
    pose_estimator = make_pose_estimator(prw_cfg, device) if variant.pose_fusion else None
    dataset = PRWOneSecondDataset(
        prw_root, pairs, cfg["data"]["size"], cfg["model"].get("person_crop"), pose_estimator
    )
    print(
        f"PRW {args.prw_split}: {len(dataset)} same-ID pairs at exactly "
        f"{args.frame_gap} frames (1 second at 25 FPS)",
        flush=True,
    )
    return dataset


def _evaluate(model, loader, device):
    model.eval()
    metrics = Metrics()
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.no_grad():
        for raw in loader:
            batch = device_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(
                    batch["image"], batch["bbox"], batch.get("person_crop"), batch.get("pose")
                )
            metrics.update(batch, one_second_channel(logits))
    return metrics.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="PersonPath22 cumulative OSL config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=("personpath22", "prw"), required=True)
    parser.add_argument("--split", default="val", help="PersonPath22 split")
    parser.add_argument("--prw-config", help="PRW CUCPS config supplying RTMPose settings")
    parser.add_argument("--prw-root")
    parser.add_argument("--prw-split", choices=("test", "train"), default="test")
    parser.add_argument("--frame-gap", type=int, default=25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = _load_config(args.config)
    if cfg.get("prediction", {}).get("task") != "trajectory":
        raise ValueError("The OSL config must define prediction.task: trajectory")
    variant = validate_osl_config(cfg)
    if args.dataset == "prw" and not args.prw_config:
        parser.error("--prw-config is required for PRW evaluation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "personpath22":
        dataset = make_dataset(cfg["data"], cfg["model"], variant, args.split)
    else:
        dataset = _make_prw_dataset(args, cfg, variant, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = make_model(cfg["model"], variant, device, task="trajectory")
    model.load_state_dict(checkpoint["model"], strict=True)
    batch_size = int(cfg["training"].get("batch_size", 4))
    workers = int(cfg["training"].get("workers", 0)) if args.dataset == "personpath22" else 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    print(f"checkpoint epoch: {checkpoint.get('epoch', 'unknown')}; device: {device}", flush=True)
    result = _evaluate(model, loader, device)
    payload = {
        "dataset": args.dataset,
        "split": args.split if args.dataset == "personpath22" else args.prw_split,
        "horizon_seconds": 1.0,
        "prw_frame_gap": args.frame_gap if args.dataset == "prw" else None,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "map_decoding": "argmax of the 1.0s cumulative-trajectory channel",
        "interpretation": "FDE of the cumulative path-map peak; not a separately trained endpoint map",
        "moving_threshold_height_ratio": 0.1,
        "overall_fde_px": result.get("overall/moving_0/argmax_fde_px"),
        "moving_fde_px": result.get("overall/moving_0.1/argmax_fde_px"),
        "overall_count": result.get("overall/moving_0/count"),
        "moving_count": result.get("overall/moving_0.1/count"),
        "metrics": result,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    summary = {key: payload[key] for key in (
        "dataset", "split", "horizon_seconds", "prw_frame_gap", "checkpoint_epoch",
        "overall_fde_px", "moving_fde_px", "overall_count", "moving_count",
        "map_decoding", "interpretation",
    )}
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved: {output}", flush=True)


if __name__ == "__main__":
    main()
