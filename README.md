# FloodNet-SAR: Attention U-Net for Flood Segmentation

This project provides a clean, modular reference implementation for **flood segmentation using SAR imagery** with:

- Baseline **U-Net**
- **Attention U-Net** with additive attention gates on skip connections
- **BCE + Dice** composite loss
- Reproducible comparison workflow with evaluation table (**Dice, IoU**)
- Prediction visualization utility

## Project structure

- `floodnet_sar/models/unet.py` — baseline U-Net.
- `floodnet_sar/models/attention_unet.py` — Attention U-Net.
- `floodnet_sar/models/blocks.py` — reusable blocks (conv/upsample/attention gate).
- `floodnet_sar/losses.py` — Dice and BCE+Dice losses.
- `floodnet_sar/metrics.py` — Dice/IoU metrics.
- `floodnet_sar/data.py` — synthetic SAR-like dataset for experimentation.
- `floodnet_sar/train_eval.py` — training/evaluation loop utilities.
- `floodnet_sar/compare_models.py` — end-to-end experiment script.

## Quick start

```bash
python -m floodnet_sar.compare_models --epochs 5 --batch-size 8 --lr 1e-3
```

Outputs are saved under `outputs/`:

- `evaluation_metrics.csv`
- `evaluation_table.md`
- `u-net_predictions.png`
- `attention_u-net_predictions.png`

## Notes

- Input format is single-channel SAR (`1xHxW`) and binary flood mask (`1xHxW`).
- Replace the synthetic dataset with your real FloodNet SAR dataset in `data.py` while keeping the same API.
