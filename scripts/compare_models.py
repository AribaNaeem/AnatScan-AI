from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = Path("results/comparison")
OUT.mkdir(parents=True, exist_ok=True)

models = ["CT", "MR", "combined"]
modalities = ["CT", "MR"]

rows = []

for model in models:
    for modality in modalities:

        path = Path(
            f"results/evaluation/"
            f"{model}_to_{modality}/overall_metrics.csv"
        )

        df = pd.read_csv(path)
        rows.append(df)

results = pd.concat(rows, ignore_index=True)

results.to_csv(
    OUT / "cross_modality_results.csv",
    index=False
)

for metric in ["dice", "iou", "precision", "recall"]:

    matrix = results.pivot(
        index="model",
        columns="test_modality",
        values=metric
    ).reindex(
        index=models,
        columns=modalities
    )

    matrix.to_csv(
        OUT / f"{metric}_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    im = ax.imshow(
        matrix.values,
        cmap="YlGnBu",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(2), ["CT", "MRI"]
    )

    ax.set_yticks(
        range(3), ["CT-only", "MRI-only", "CT + MRI"]
    )

    for i in range(3):
        for j in range(2):

            value = matrix.iloc[i, j]

            ax.text(
                j, i,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if value > 0.65 else "black"
            )

    ax.set_xlabel("Test modality")
    ax.set_ylabel("Training modality")
    ax.set_title(
        f"Cross-Modality Generalization: {metric.upper()}"
    )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(
        OUT / f"{metric}_heatmap.png",
        dpi=250
    )

    plt.close(fig)

    print(f"\n===== {metric.upper()} MATRIX =====")
    print(matrix.round(4))

# Validation performance comparison

training_rows = []

for model in models:

    df = pd.read_csv(
        f"results/training/{model}_history.csv"
    )

    best = df.loc[df["val_dice"].idxmax()]

    training_rows.append({
        "model": model,
        "best_epoch": int(best["epoch"]),
        "best_val_dice": best["val_dice"],
        "best_val_iou": best["val_iou"],
        "training_seconds": df["seconds"].sum()
    })

summary = pd.DataFrame(training_rows)

summary.to_csv(
    OUT / "training_comparison.csv",
    index=False
)

print("\n===== TRAINING COMPARISON =====")
print(summary.to_string(index=False))

print("\n[PASS] All comparative analyses completed.")
