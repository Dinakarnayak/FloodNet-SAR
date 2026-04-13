# FloodNet-SAR: Attention U-Net for Flood Segmentation

This project provides a clean, modular implementation for **flood segmentation using SAR imagery** with:

- Baseline **U-Net**
- **Attention U-Net** (additive attention gates on skip connections)
- **BCE + Dice Loss** for robust optimization on imbalanced masks
- Reproducible model comparison with an evaluation table (**Dice, IoU**)
- Prediction visualization for qualitative analysis

## Project structure

- `floodnet_sar/models/unet.py` — baseline U-Net.
- `floodnet_sar/models/attention_unet.py` — Attention U-Net.
- `floodnet_sar/models/blocks.py` — reusable blocks (conv/upsample/attention gate).
- `floodnet_sar/losses.py` — Dice and BCE+Dice losses.
- `floodnet_sar/metrics.py` — Dice/IoU metrics.
- `floodnet_sar/data.py` — Sen1Floods11 + synthetic dataset utilities.
- `floodnet_sar/train_eval.py` — training/evaluation loop utilities.
- `floodnet_sar/compare_models.py` — end-to-end experiment script.

## Quick start

### 1) Synthetic sanity check

```bash
python -m floodnet_sar.compare_models --dataset synthetic --epochs 5 --batch-size 8 --lr 1e-3
```

### 2) Sen1Floods11 Essentials (Kaggle)

Download and extract the dataset locally, then run:

```bash
python -m floodnet_sar.compare_models \
  --dataset sen1floods11 \
  --data-root /path/to/sen1floods11-essentials \
  --split train \
  --epochs 20 \
  --batch-size 8 \
  --lr 1e-3
```

Expected folder structure for real data:

```text
<data-root>/
  train/
    S1/
      *.tif|*.png|*.npy
    Labels/
      *.tif|*.png|*.npy
```

Pairing is matched by filename stem (e.g., `tile_001.tif` ↔ `tile_001.tif`).

## Outputs

Saved under `outputs/`:

- `evaluation_metrics.csv`
- `evaluation_table.md`
- `u-net_predictions.png`
- `attention_u-net_predictions.png`

## Notes

- Inputs are treated as single-channel SAR (`1xHxW`) and binary masks (`1xHxW`).
- If your split folder names differ, modify `Sen1Floods11Config` in `data.py`.
- Baseline and Attention U-Net use the same optimizer/loss to ensure fair comparison.
