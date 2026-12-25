from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = Path("results/training")

for path in OUT.glob("*_history.csv"):

    df = pd.read_csv(path)
    model = path.stem.replace("_history", "")

    for metric in ["loss", "dice", "iou",
                   "precision", "recall"]:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            df["epoch"],
            df[f"train_{metric}"],
            "o-", label="Training",
            color="#2563eb", linewidth=2
        )

        ax.plot(
            df["epoch"],
            df[f"val_{metric}"],
            "s-", label="Validation",
            color="#0d9488", linewidth=2
        )

        best = df.loc[df["val_dice"].idxmax(), "epoch"]

        ax.axvline(
            best, linestyle="--",
            color="gray",
            label=f"Best Dice checkpoint: Epoch {best}"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.upper())
        ax.set_title(
            f"Mini U-Net | {model.upper()} | {metric.upper()}"
        )

        ax.set_xticks(df["epoch"])
        ax.legend()
        ax.grid(alpha=0.2)

        if metric != "loss":
            ax.set_ylim(0, 1.05)

        fig.tight_layout()

        fig.savefig(
            OUT/f"{model}_{metric}_curve.png",
            dpi=200
        )

        plt.close(fig)

        print(f"[SAVED] {model}_{metric}_curve.png")

print("[PASS] Training visualization completed.")
