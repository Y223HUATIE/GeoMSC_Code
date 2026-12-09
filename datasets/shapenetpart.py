import json
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .modelnet40 import augment_point_cloud

PART_OFFSETS = [0, 4, 6, 8, 12, 16, 19, 22, 24, 28, 30, 36, 38, 41, 44, 47]
PART_DICT = {
    0: [0, 1, 2, 3], 1: [4, 5], 2: [6, 7], 3: [8, 9, 10, 11],
    4: [12, 13, 14, 15], 5: [16, 17, 18], 6: [19, 20, 21], 7: [22, 23],
    8: [24, 25, 26, 27], 9: [28, 29], 10: [30, 31, 32, 33, 34, 35], 11: [36, 37],
    12: [38, 39, 40], 13: [41, 42, 43], 14: [44, 45, 46], 15: [47, 48, 49],
}
NAME_TO_IDX = {
    "airplane": 0, "bag": 1, "cap": 2, "car": 3, "chair": 4, "earphone": 5,
    "guitar": 6, "knife": 7, "lamp": 8, "laptop": 9, "motorbike": 10,
    "mug": 11, "pistol": 12, "rocket": 13, "skateboard": 14, "table": 15,
}


def part_metrics(pred, target, cat, num_shapes: int = 16):
    """Compute ShapeNetPart Instance mIoU and Class mIoU."""
    inst, cat_ious = [], {i: [] for i in range(num_shapes)}
    for i in range(len(pred)):
        ious = []
        for p in PART_DICT[int(cat[i])]:
            inter = np.logical_and(pred[i] == p, target[i] == p).sum()
            union = np.logical_or(pred[i] == p, target[i] == p).sum()
            ious.append(1.0 if union == 0 else inter / union)
        v = float(np.mean(ious))
        inst.append(v)
        cat_ious[int(cat[i])].append(v)
    class_vals = [np.mean(v) for v in cat_ious.values() if v]
    return float(np.mean(inst)), float(np.mean(class_vals))


def _load_h5_split(h5_dir: Path, split: str):
    """Load official ShapeNetPart HDF5 (2048-point) shards and map labels to global 0..49."""
    files = sorted(h5_dir.glob(f"{split}*.h5"))
    if not files:
        raise FileNotFoundError(f"No {split}*.h5 files found under {h5_dir}")
    D, L, P = [], [], []
    for f in files:
        with h5py.File(f, "r") as h:
            pts = np.asarray(h["data"][:], np.float32)
            seg_key = "seg" if "seg" in h else "pid"
            seg = np.asarray(h[seg_key][:], np.int64)
            if seg.ndim == 3 and seg.shape[-1] == 1:
                seg = seg[..., 0]
            if "label" in h and h["label"].ndim <= 2:
                pid = np.asarray(h["label"][:], np.int64).reshape(-1)
            else:
                names = json.loads((f.parent / f"{f.stem}_id2name.json").read_text(encoding="utf-8"))
                pid = np.array([NAME_TO_IDX[str(s).lower()] for s in names], np.int64)
            D.append(pts)
            L.append(seg)
            P.append(pid)
    data, label, pid = np.concatenate(D), np.concatenate(L), np.concatenate(P)
    # Convert local per-category labels to global 0..49 if needed
    if int(label.max()) < 10:
        offsets = np.asarray(PART_OFFSETS, np.int64)[pid][:, None]
        label = (label - 1 + offsets) if int(label.min()) >= 1 else (label + offsets)
    return data, label, pid


class ShapeNetPartH5Dataset(Dataset):
    """Official ShapeNetPart HDF5 (2048-point) dataset."""

    def __init__(self, h5_dir, split="train", npoints=2048, fixed_seed=314159, augment=False):
        self.data, self.label, self.pid = _load_h5_split(Path(h5_dir), split)
        self.split = split
        self.npoints = npoints
        self.fixed_seed = fixed_seed
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        pts, seg = self.data[i].copy(), self.label[i].copy()
        if pts.shape[0] != self.npoints:
            rng = np.random if self.split == "train" else np.random.default_rng(self.fixed_seed + i)
            idx = rng.choice(len(pts), self.npoints, replace=len(pts) < self.npoints)
            pts, seg = pts[idx], seg[idx]
        elif self.split == "train":
            perm = np.random.permutation(self.npoints)
            pts, seg = pts[perm], seg[perm]
        pts = pts - pts.mean(axis=0, keepdims=True)
        pts = pts / (np.linalg.norm(pts, axis=1).max() + 1e-8)
        if self.split == "train" and self.augment:
            pts = augment_point_cloud(pts, enabled=True)
        return {
            "pointcloud": torch.from_numpy(np.ascontiguousarray(pts, np.float32)),
            "category": torch.tensor(int(self.pid[i]), dtype=torch.long),
            "seg_labels": torch.from_numpy(np.ascontiguousarray(seg, np.int64)),
        }
