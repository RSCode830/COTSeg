"""Aligned NumPy observations, validity masks and paired spatial augmentation."""
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset


def read_manifest(path, modalities, require_label=True):
    path = Path(path).resolve()
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("A manifest must be a nonempty JSON list")
    seen = set()
    for row in rows:
        if row.get("id") in (None, "") or row.get("group") in (None, "") or row["id"] in seen:
            raise ValueError("Each row needs a unique id and a source-scene group")
        seen.add(row["id"])
        if len(row["modalities"]) != modalities or len(row.get("masks", [None]*modalities)) != modalities:
            raise ValueError("Modality/mask lists must follow the configured modality order")
        row.setdefault("masks", [None]*modalities)
        if require_label and not row.get("label"):
            raise ValueError("Training/evaluation rows require an indexed label .npy")
        for field in ("modalities", "masks"):
            row[field] = [str((path.parent/value).resolve()) if value is not None else None for value in row[field]]
        if row.get("label"):
            row["label"] = str((path.parent/row["label"]).resolve())
        for filename in [*row["modalities"], *row["masks"], row.get("label")]:
            if filename is not None and not Path(filename).is_file():
                raise FileNotFoundError(filename)
    return rows


def assert_disjoint(*splits):
    for i, first in enumerate(splits):
        for second in splits[i+1:]:
            if {r["group"] for r in first} & {r["group"] for r in second}:
                raise ValueError("Train/validation/test source-scene groups overlap")
            def paths(rows):
                return {p for r in rows for p in [*r["modalities"], r.get("label")] if p is not None}
            if paths(first) & paths(second):
                raise ValueError("Train/validation/test observation or label paths overlap")


def coverage_mask(height, width, minimum=.3, maximum=.9):
    """Chosen mask distributions; intersected with actual availability."""
    ratio = random.uniform(minimum, maximum)
    pattern = random.choice(("rectangle", "stripe", "irregular"))
    if pattern == "irregular":
        gh, gw = min(8, height), min(8, width)
        coarse = np.random.random((gh, gw)) < ratio
        return coarse[np.arange(height)*gh//height][:, np.arange(width)*gw//width]
    mask = np.zeros((height, width), dtype=bool)
    if pattern == "stripe":
        if random.random() < .5:
            length = max(1, round(height*ratio))
            top = random.randrange(height-length+1)
            mask[top:top+length] = True
        else:
            length = max(1, round(width*ratio))
            left = random.randrange(width-length+1)
            mask[:, left:left+length] = True
    else:
        ch, cw = max(1, round(height*ratio**.5)), max(1, round(width*ratio**.5))
        top, left = random.randrange(height-ch+1), random.randrange(width-cw+1)
        mask[top:top+ch, left:left+cw] = True
    return mask


class CoverageDataset(Dataset):
    def __init__(self, manifest, channels, classes, settings, training=False, require_label=True):
        self.rows = read_manifest(manifest, len(channels), require_label)
        self.channels, self.classes, self.settings, self.training = channels, classes, settings, training
        self.ignore = int(settings.get("ignore_index", 255))
        if 0 <= self.ignore < classes or int(settings.get("crop_size", 256)) < 32:
            raise ValueError("ignore_index must be outside 0..K-1 and crop_size must be at least 32")
        normalization = settings["normalization"]
        if len(normalization) != len(channels):
            raise ValueError("Specify mean/std for each modality")
        for bands, values in zip(channels, normalization):
            if len(values["mean"]) != bands or len(values["std"]) != bands or not np.isfinite(values["mean"]).all() or not np.isfinite(values["std"]).all() or min(values["std"]) <= 0:
                raise ValueError("Normalization mean/std must match each channel count; std must be positive")
        if not 0 < settings.get("coverage_min", .3) <= settings.get("coverage_max", .9) <= 1:
            raise ValueError("Coverage limits must satisfy 0 < min <= max <= 1")
        for row in self.rows:
            for observation, mask in zip(row["modalities"], row["masks"]):
                if observation is None and mask is not None:
                    raise ValueError("A missing observation cannot have a validity-mask file")
                if observation is not None and mask is None and not (
                    training or row.get("full_coverage", False) or settings.get("allow_full_coverage", False)
                ):
                    raise ValueError("Evaluation/prediction requires fixed masks or explicit full_coverage: true")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        label = np.load(row["label"], allow_pickle=False) if row.get("label") else None
        if label is not None:
            if label.ndim != 2 or not np.issubdtype(label.dtype, np.integer):
                raise ValueError("Labels must be an integer HW array")
            valid = label != self.ignore
            if np.any((label[valid] < 0) | (label[valid] >= self.classes)):
                raise ValueError("Labels must be 0..K-1 or ignore_index")
            label = label.astype(np.int64)
        arrays = [np.load(p, allow_pickle=False) if p else None for p in row["modalities"]]
        shape = label.shape if label is not None else next((a.shape[-2:] for a in arrays if a is not None), row.get("shape"))
        if shape is None or len(shape) != 2 or min(shape) < 1:
            raise ValueError("A completely missing prediction row needs shape: [height, width]")
        height, width = map(int, shape)
        images, masks = [], []
        for bands, array, mask_path, normal in zip(self.channels, arrays, row["masks"], self.settings["normalization"]):
            if array is None:
                if mask_path is not None:
                    raise ValueError("A missing observation cannot have a validity-mask file")
                array, mask = np.zeros((bands, height, width), np.float32), np.zeros((height, width), bool)
            else:
                if array.dtype != np.float32 or array.shape != (bands, height, width):
                    raise ValueError("Observations must be aligned float32 CHW .npy arrays")
                if mask_path:
                    raw = np.load(mask_path, allow_pickle=False)
                    if raw.shape != (height, width) or not np.isin(raw, (0, 1)).all():
                        raise ValueError("Validity masks must be HW arrays containing only 0/1")
                    mask = raw.astype(bool)
                elif self.training or row.get("full_coverage", False) or self.settings.get("allow_full_coverage", False):
                    mask = np.ones((height, width), bool)
                else:
                    raise ValueError("Evaluation/prediction requires fixed masks or explicit full_coverage: true")
                if not np.isfinite(array[:, mask]).all():
                    raise ValueError("Observed pixels contain nonfinite values")
            clean = np.where(mask[None], array, 0)
            mean, std = np.asarray(normal["mean"], np.float32)[:, None, None], np.asarray(normal["std"], np.float32)[:, None, None]
            images.append(np.where(mask[None], (clean-mean)/std, 0).astype(np.float32))
            masks.append(mask)
        masks = np.stack(masks)
        if self.training:
            crop = int(self.settings["crop_size"])
            ph, pw = max(0, crop-height), max(0, crop-width)
            images = [np.pad(a, ((0, 0), (0, ph), (0, pw))) for a in images]
            masks = np.pad(masks, ((0, 0), (0, ph), (0, pw)))
            label = np.pad(label, ((0, ph), (0, pw)), constant_values=self.ignore)
            top, left = random.randrange(max(height, crop)-crop+1), random.randrange(max(width, crop)-crop+1)
            images = [a[:, top:top+crop, left:left+crop] for a in images]
            masks, label = masks[:, top:top+crop, left:left+crop], label[top:top+crop, left:left+crop]
            for axis in (-1, -2):
                if random.random() < .5:
                    images = [np.flip(a, axis) for a in images]
                    masks, label = np.flip(masks, axis), np.flip(label, axis)
            turns = random.randrange(4)
            images = [np.rot90(a, turns, axes=(-2, -1)) for a in images]
            masks, label = np.rot90(masks, turns, axes=(-2, -1)), np.rot90(label, turns)
            if self.settings.get("coverage_augmentation", True):
                for m in range(len(masks)):
                    masks[m] &= coverage_mask(crop, crop, self.settings.get("coverage_min", .3), self.settings.get("coverage_max", .9))
            images = [np.where(mask[None], array, 0) for array, mask in zip(images, masks)]
        return {"images": [torch.from_numpy(a.copy()).float() for a in images],
                "availability": torch.from_numpy(masks.copy()).bool(),
                "target": torch.from_numpy(label.astype(np.int64, copy=True)) if label is not None else None,
                "id": str(row["id"])}


def collate(batch):
    return {"images": [torch.stack([row["images"][m] for row in batch]) for m in range(len(batch[0]["images"]))],
            "availability": torch.stack([row["availability"] for row in batch]),
            "target": torch.stack([row["target"] for row in batch]) if batch[0]["target"] is not None else None,
            "id": [row["id"] for row in batch]}
