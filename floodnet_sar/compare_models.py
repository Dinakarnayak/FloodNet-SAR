"""Compare baseline U-Net and Attention U-Net for SAR flood segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from floodnet_sar.data import Sen1Floods11Config, Sen1Floods11Dataset, SyntheticSARConfig, SyntheticSARDataset
from floodnet_sar.losses import BCEDiceLoss
from floodnet_sar.models.attention_unet import AttentionUNet
from floodnet_sar.models.unet import UNet
from floodnet_sar.train_eval import run_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flood segmentation model comparison")
    parser.add_argument("--dataset", choices=["sen1floods11", "synthetic"], default="synthetic")
    parser.add_argument("--data-root", type=Path, default=None, help="Root directory of Sen1Floods11 Essentials")
    parser.add_argument("--split", type=str, default="train", help="Data split to load from data-root")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def build_dataset(args: argparse.Namespace) -> Dataset:
    """Build either real Sen1Floods11 dataset or synthetic fallback."""
    if args.dataset == "sen1floods11":
        if args.data_root is None:
            raise ValueError("--data-root must be provided when --dataset sen1floods11")
        config = Sen1Floods11Config(root=args.data_root, split=args.split)
        return Sen1Floods11Dataset(config)

    return SyntheticSARDataset(SyntheticSARConfig(length=360, seed=args.seed))


def visualize_predictions(model_name: str, model: torch.nn.Module, batch: tuple[torch.Tensor, torch.Tensor], device: torch.device, output_dir: Path) -> None:
    """Save qualitative prediction examples for visual inspection."""
    model.eval()
    images, masks = batch
    images = images.to(device)
    with torch.no_grad():
        logits = model(images)
    preds = (torch.sigmoid(logits) > 0.5).float().cpu()

    rows = min(3, images.shape[0])
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))
    if rows == 1:
        axes = axes[None, :]

    for i in range(rows):
        axes[i, 0].imshow(images[i, 0].cpu(), cmap="gray")
        axes[i, 0].set_title("SAR input")
        axes[i, 1].imshow(masks[i, 0].cpu(), cmap="Blues")
        axes[i, 1].set_title("Ground truth")
        axes[i, 2].imshow(preds[i, 0], cmap="Blues")
        axes[i, 2].set_title(f"{model_name} pred")
        for j in range(3):
            axes[i, j].axis("off")

    fig.tight_layout()
    out_path = output_dir / f"{model_name.lower().replace(' ', '_')}_predictions.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def train_and_evaluate(model_name: str, model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, epochs: int, lr: float) -> dict[str, float]:
    """Train model and return final validation metrics."""
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device)
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} "
            f"train_loss={train_stats.loss:.4f} val_dice={val_stats.dice:.4f} val_iou={val_stats.iou:.4f}"
        )

    return {"Model": model_name, "Dice": val_stats.dice, "IoU": val_stats.iou}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset(args)

    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    models = {
        "U-Net": UNet().to(device),
        "Attention U-Net": AttentionUNet().to(device),
    }

    results: list[dict[str, float]] = []
    sample_batch = next(iter(val_loader))

    for name, model in models.items():
        row = train_and_evaluate(name, model, train_loader, val_loader, device, args.epochs, args.lr)
        results.append(row)
        visualize_predictions(name, model, sample_batch, device, args.output_dir)

    table = pd.DataFrame(results).sort_values(by="Dice", ascending=False)
    table_path = args.output_dir / "evaluation_metrics.csv"
    table.to_csv(table_path, index=False)

    markdown_table = table.to_markdown(index=False, floatfmt=".4f")
    md_path = args.output_dir / "evaluation_table.md"
    md_path.write_text(markdown_table + "\n", encoding="utf-8")

    print("\nEvaluation table:\n")
    print(markdown_table)
    print(f"\nSaved metrics to: {table_path}")


if __name__ == "__main__":
    main()
