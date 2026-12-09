import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def read_off(path: str) -> np.ndarray:
    """Parse vertex coordinates from an .off mesh file."""
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
        header = first[3:] if (first.startswith("OFF") and len(first) > 3) else f.readline().strip()
        while not header:
            header = f.readline().strip()
        nverts = int(header.split()[0])
        pts = [list(map(float, f.readline().split()[:3])) for _ in range(nverts)]
    return np.asarray(pts, dtype=np.float32)


def augment_point_cloud(points: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Apply z-axis rotation, isotropic scaling [0.8, 1.25], and clipped Gaussian jitter."""
    if not enabled:
        return points.astype(np.float32, copy=False)
    pts = np.asarray(points, dtype=np.float32).copy()
    ang = np.random.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(ang), np.sin(ang)
    pts = pts @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32).T
    pts = pts * np.float32(np.random.uniform(0.8, 1.25))
    noise = np.clip(np.random.normal(0.0, 0.01, size=pts.shape), -0.05, 0.05).astype(np.float32)
    return (pts + noise).astype(np.float32, copy=False)


def stable_split_indices(labels, val_fraction: float = 0.10, seed: int = 271828):
    """Stratified deterministic train/val split inside the official training set."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train_idx, val_idx = [], []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        rng.shuffle(idx)
        n_train = int(round(len(idx) * (1.0 - val_fraction)))
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:].tolist())
    return sorted(train_idx), sorted(val_idx)


def load_official_manifest(csv_path, root: Path):
    """Load official ModelNet40 split CSV if present and verified on disk."""
    if not csv_path:
        return None
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return None
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {"train": [], "test": []}
    for r in rows:
        split = r["split"].strip().lower()
        if split not in out:
            continue
        cls = r["object_id"].rsplit("_", 1)[0]
        p = root / cls / split / f"{r['object_id']}.off"
        if not p.is_file():
            return None
        out[split].append((str(p), cls))
    return out if (out["train"] and out["test"]) else None


class ModelNet40Dataset(Dataset):
    """ModelNet40 dataset (<root>/<class>/<split>/*.off)."""

    def __init__(self, root, split="train", npoints=1024, fixed_seed=20261027, augment=False, records=None):
        self.root = Path(root)
        self.split = split
        self.npoints = npoints
        self.fixed_seed = fixed_seed
        self.augment = augment

        if records:
            self.classes = sorted({c for _, c in records})
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            self.items = [(p, self.class_to_idx[c]) for p, c in records]
        else:
            self.classes = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            folder = "test" if split == "test" else "train"
            self.items = [
                (str(p), self.class_to_idx[cls])
                for cls in self.classes
                for p in sorted((self.root / cls / folder).glob("*.off"))
            ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        pts = read_off(path)
        if self.split == "train":
            choice = np.random.choice(len(pts), self.npoints, replace=len(pts) < self.npoints)
        else:
            choice = np.random.default_rng(self.fixed_seed + idx).choice(
                len(pts), self.npoints, replace=len(pts) < self.npoints
            )
        pts = pts[choice]
        pts = pts - pts.mean(axis=0, keepdims=True)
        pts = pts / (np.linalg.norm(pts, axis=1).max() + 1e-8)
        if self.split == "train" and self.augment:
            pts = augment_point_cloud(pts, enabled=True)
        return {
            "pointcloud": torch.from_numpy(pts.astype(np.float32)),
            "category": torch.tensor(label, dtype=torch.long),
        }
