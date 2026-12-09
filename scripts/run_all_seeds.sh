#!/usr/bin/env bash
# Run five independent seeds for ModelNet40 classification and ShapeNetPart segmentation.
set -e

MODELNET_ROOT="${1:-/path/to/ModelNet40}"
SHAPENET_H5="${2:-/path/to/shapenetpart_hdf5_2048}"

for SEED in 42 123 2024 2025 2026; do
    python train_cls.py --data_root "${MODELNET_ROOT}" --seed "${SEED}" --epochs 300
    python train_seg.py --h5_dir "${SHAPENET_H5}" --seed "${SEED}" --epochs 300
done
