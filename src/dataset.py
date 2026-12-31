"""Load fixed folders or an explicit acquisition-aware partition."""

import csv
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

SPLITS = ("train", "val", "test")
PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


class Partition(Dataset):
    def __init__(self, root, rows, classes, common_resolution=False):
        self.images = None
        self.common_resolution = common_resolution
        self.root, self.rows, self.classes = root, rows, classes

    def __len__(self):
        return len(self.rows)

    def cache_images(self):
        # All preprocessing here is deterministic. Keep the normalized tensors in RAM.
        images = torch.empty(len(self), 3, 224, 224)
        for i, row in enumerate(self.rows):
            images[i] = self._read(row)
        self.images = images

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.images[index] if self.images is not None else self._read(row)
        return image, self.classes.index(row["label"])

    def _read(self, row):
        with Image.open(self.root / row["path"]) as image:
            rgb = image.convert("RGB")
            if self.common_resolution:
                rgb = rgb.resize((700, 525), Image.Resampling.BILINEAR)
            return PREPROCESS(rgb)


def load_data(root, manifest=None, common_resolution=False):
    root = Path(root)
    if manifest:
        with open(manifest, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if any(not row.get("group", "").strip() for row in rows):
            raise ValueError("Each manifest row needs an acquisition group")
    else:
        rows = []
        for split in SPLITS:
            folder = datasets.ImageFolder(root / split)
            rows.extend(
                {
                    "path": str(Path(path).relative_to(root)),
                    "label": folder.classes[y],
                    "split": split,
                    "group": "",
                }
                for path, y in folder.samples
            )
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2 or {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Need at least two classes and train, val, test splits")
    groups, hashes, paths = {}, {}, set()
    for row in rows:
        split, group = row["split"], row["group"]
        if group and groups.setdefault(group, split) != split:
            raise ValueError(f"Acquisition {group} crosses partitions")
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or path in paths:
            raise ValueError(f"Invalid or repeated path {path}")
        paths.add(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        row["sha256"] = digest
        if hashes.setdefault(digest, split) != split:
            raise ValueError(f"Duplicate image across splits at {path}")
    data = {
        s: Partition(
            root, [r for r in rows if r["split"] == s], classes, common_resolution
        )
        for s in SPLITS
    }
    if any({r["label"] for r in d.rows} != set(classes) for d in data.values()):
        raise ValueError("Each split must contain all classes")
    return data
