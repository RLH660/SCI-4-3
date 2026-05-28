import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


NORMALIZED_LOSS_RE = re.compile(
    r"Epoch:\s*(\d+)\s*\|\s*Train Loss:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"Vali Loss:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"Test Loss:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"MAE Loss:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

ORIGINAL_SCALE_RE = re.compile(
    r"Epoch:\s*(\d+)\s*\|\s*CarbonSoft\s*\(original scale\)\s*"
    r"Val MAE:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*short tons,\s*"
    r"Val RMSE:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*"
    r"Val R2:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"Test MAE:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*short tons,\s*"
    r"Test RMSE:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*"
    r"Test R2:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def parse_log(log_path: Path):
    normalized = {}
    original = {}

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match_loss = NORMALIZED_LOSS_RE.search(line)
            if match_loss:
                epoch = int(match_loss.group(1))
                normalized[epoch] = {
                    "epoch": epoch,
                    "train_loss": float(match_loss.group(2)),
                    "val_loss": float(match_loss.group(3)),
                    "test_loss": float(match_loss.group(4)),
                    "mae_loss": float(match_loss.group(5)),
                }
                continue

            match_org = ORIGINAL_SCALE_RE.search(line)
            if match_org:
                epoch = int(match_org.group(1))
                original[epoch] = {
                    "epoch": epoch,
                    "val_mae_short_tons": float(match_org.group(2)),
                    "val_rmse_short_tons": float(match_org.group(3)),
                    "val_r2": float(match_org.group(4)),
                    "test_mae_short_tons": float(match_org.group(5)),
                    "test_rmse_short_tons": float(match_org.group(6)),
                    "test_r2": float(match_org.group(7)),
                }

    return normalized, original


def save_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Plot training loss curves from run_main.py logs."
    )
    parser.add_argument("--log_file", type=str, required=True, help="Path to training log text file.")
    parser.add_argument("--out_dir", type=str, default="./results", help="Directory to save plots and CSV.")
    parser.add_argument("--prefix", type=str, default="carbonsoft", help="Output file name prefix.")
    parser.add_argument("--title", type=str, default="Training Curves", help="Figure title.")
    args = parser.parse_args()

    log_path = Path(args.log_file)
    if not log_path.exists():
        raise FileNotFoundError(f"log_file not found: {log_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    normalized, original = parse_log(log_path)
    if not normalized:
        raise RuntimeError(
            "No epoch loss lines were parsed from log. "
            "Expected lines like: Epoch: N | Train Loss: ... Vali Loss: ... Test Loss: ... MAE Loss: ..."
        )

    epochs = sorted(normalized.keys())
    rows_norm = [normalized[e] for e in epochs]
    save_csv(
        out_dir / f"{args.prefix}_losses.csv",
        rows_norm,
        ["epoch", "train_loss", "val_loss", "test_loss", "mae_loss"],
    )

    has_original = len(original) > 0
    if has_original:
        rows_org = [original[e] for e in sorted(original.keys())]
        save_csv(
            out_dir / f"{args.prefix}_original_scale_metrics.csv",
            rows_org,
            [
                "epoch",
                "val_mae_short_tons",
                "val_rmse_short_tons",
                "val_r2",
                "test_mae_short_tons",
                "test_rmse_short_tons",
                "test_r2",
            ],
        )

    fig_rows = 2 if has_original else 1
    fig, axes = plt.subplots(fig_rows, 1, figsize=(10, 5 * fig_rows), constrained_layout=True)
    if fig_rows == 1:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(epochs, [normalized[e]["train_loss"] for e in epochs], marker="o", label="Train Loss")
    ax0.plot(epochs, [normalized[e]["val_loss"] for e in epochs], marker="o", label="Val Loss")
    ax0.plot(epochs, [normalized[e]["test_loss"] for e in epochs], marker="o", label="Test Loss")
    ax0.plot(epochs, [normalized[e]["mae_loss"] for e in epochs], marker="o", label="MAE Loss")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Normalized Scale")
    ax0.set_title(args.title)
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    if has_original:
        epochs_org = sorted(original.keys())
        ax1 = axes[1]
        ax1.plot(epochs_org, [original[e]["val_mae_short_tons"] for e in epochs_org], marker="o", label="Val MAE (short tons)")
        ax1.plot(epochs_org, [original[e]["test_mae_short_tons"] for e in epochs_org], marker="o", label="Test MAE (short tons)")
        ax1.plot(epochs_org, [original[e]["val_rmse_short_tons"] for e in epochs_org], marker="o", label="Val RMSE (short tons)")
        ax1.plot(epochs_org, [original[e]["test_rmse_short_tons"] for e in epochs_org], marker="o", label="Test RMSE (short tons)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Original Scale")
        ax1.set_title("CarbonSoft Original-Scale Metrics")
        ax1.grid(True, alpha=0.3)

        ax1_r2 = ax1.twinx()
        ax1_r2.plot(epochs_org, [original[e]["val_r2"] for e in epochs_org], linestyle="--", marker="x", label="Val R2", color="tab:purple")
        ax1_r2.plot(epochs_org, [original[e]["test_r2"] for e in epochs_org], linestyle="--", marker="x", label="Test R2", color="tab:brown")
        ax1_r2.set_ylabel("R2")

        lines_left, labels_left = ax1.get_legend_handles_labels()
        lines_right, labels_right = ax1_r2.get_legend_handles_labels()
        ax1.legend(lines_left + lines_right, labels_left + labels_right, loc="best")

    out_png = out_dir / f"{args.prefix}_loss_curve.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(f"Saved plot: {out_png}")
    print(f"Saved CSV: {out_dir / f'{args.prefix}_losses.csv'}")
    if has_original:
        print(f"Saved CSV: {out_dir / f'{args.prefix}_original_scale_metrics.csv'}")


if __name__ == "__main__":
    main()
