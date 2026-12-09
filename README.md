# GeoMSC: A Geometry-Aware Multi-Scale Cross-Attention Network for Point Cloud Classification and Part Segmentation
## The code will be made public after publication.
Official PyTorch backbone implementation for the *PLOS ONE* manuscript (**PONE-D-26-38837**):
> **GeoMSC: a geometry-aware multi-scale cross-attention network for point cloud classification and part segmentation**  
> Sen Zhang, Chenyang Li, Dongming Zhou, Chonghang Wang, Yangrong Chen, and Shukui Bo

## Overview
GeoMSC integrates three geometry-anchored modules:
- **RG-PE** (`RelativeGeometryPositionalEncoding`): encodes local coordinates, relative Cartesian offsets, and Euclidean distances.
- **GALA** (`GeometryAwareLocalAttention`): multi-head local attention conditioned on continuous geometric priors.
- **CSAF** (`CrossScaleAttention`): cross-scale feature fusion using element-wise Sigmoid gating.

Global shape classification (ModelNet40) and dense part segmentation (ShapeNetPart) are instantiated and trained independently with task-specific heads.

## Installation
```bash
pip install -r requirements.txt
```

## Training & Evaluation
All reported metrics use five independent seeds (`42, 123, 2024, 2025, 2026`), Adam (`lr=1e-3`, `weight_decay=1e-4`), cosine annealing (`eta_min=1e-5`), and 300 epochs without test-time voting.

### 1. ModelNet40 Classification (1,024 points)
```bash
python train_cls.py --data_root /path/to/ModelNet40 --seed 42 --epochs 300
```

### 2. ShapeNetPart Part Segmentation (2,048 points, HDF5)
```bash
python train_seg.py --h5_dir /path/to/shapenetpart_hdf5_2048 --seed 42 --epochs 300
```

### 3. Five-Seed Batch Run
```bash
bash scripts/run_all_seeds.sh /path/to/ModelNet40 /path/to/shapenetpart_hdf5_2048
```

## License
Released under the MIT License.

