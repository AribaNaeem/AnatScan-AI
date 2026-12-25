from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/slice_selection")
OUT.mkdir(parents=True, exist_ok=True)

with open("configs/baseline.yaml") as f:
    cfg = yaml.safe_load(f)

settings = cfg["inference"]

SOURCES = {
    "CT": Path(
        "results/predictions/combined_to_CT"
    ),
    "MR": Path(
        "results/predictions/MR_to_MR"
    )
}

def normalize(x):
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()

    if span < 1e-8:
        return np.zeros_like(x)

    return (x - x.min()) / span

all_rows = []
selected_rows = []

for modality, folder in SOURCES.items():

    for path in sorted(folder.glob("*.npz")):

        patient = path.stem

        with np.load(path) as data:
            images = data["images"]
            masks = data["predictions"]
            probs = data["probabilities"]
            spacing = data["spacing"]
            positions = data["positions"]
            gt = data["ground_truth"]

        coverage = []
        confidence = []
        quality = []
        uncertainty = []
        areas = []

        for i in range(len(images)):

            mask = masks[i].astype(bool)

            coverage.append(mask.mean())

            confidence.append(
                probs[i][mask].mean()
                if mask.any() else 0.0
            )

            quality.append(
                cv2.Laplacian(
                    images[i].astype(np.float32),
                    cv2.CV_32F
                ).var()
            )

            p = np.clip(
                probs[i], 1e-7, 1-1e-7
            )

            entropy = -(
                p*np.log2(p)
                + (1-p)*np.log2(1-p)
            )

            uncertainty.append(
                entropy[mask].mean()
                if mask.any() else np.nan
            )

            areas.append(
                mask.sum()
                * spacing[i, 0]
                * spacing[i, 1]
                / 100
            )

        score = (
            settings["coverage_weight"]
            * normalize(coverage)
            + settings["confidence_weight"]
            * np.asarray(confidence)
            + settings["quality_weight"]
            * normalize(quality)
        )

        df = pd.DataFrame({
            "patient": patient,
            "modality": modality,
            "slice": np.arange(len(images)),
            "position_mm": positions,
            "coverage": coverage,
            "confidence": confidence,
            "sharpness": quality,
            "foreground_entropy": uncertainty,
            "predicted_area_cm2": areas,
            "selection_score": score
        })

        candidates = df[
            df["coverage"] > 0
        ].sort_values(
            "selection_score",
            ascending=False
        )

        selected = []

        # Prevent selection of nearly identical
        # neighboring slices.

        min_distance_mm = 10.0

        for _, row in candidates.iterrows():

            i = int(row["slice"])

            if all(
                abs(positions[i] - positions[j])
                >= min_distance_mm
                for j in selected
            ):
                selected.append(i)

            if len(selected) == settings["top_k_slices"]:
                break

        df["selected"] = df["slice"].isin(selected)

        df.to_csv(
            OUT/f"{patient}_slice_scores.csv",
            index=False
        )

        all_rows.append(df)

        top = df[
            df["selected"]
        ].sort_values(
            "selection_score",
            ascending=False
        )

        selected_rows.append(top)

        print(f"\n===== {patient} TOP SLICES =====")

        print(top[[
            "slice",
            "predicted_area_cm2",
            "confidence",
            "foreground_entropy",
            "selection_score"
        ]].to_string(index=False))

        # Ground truth is used only after selection
        # for retrospective evaluation.

        gt_area = gt.sum(axis=(1, 2))

        if selected and gt_area.max() > 0:

            ratio = (
                gt_area[selected].mean()
                / gt_area.max()
            )

            print(
                "Selected mean GT area / maximum GT area:",
                round(float(ratio), 4)
            )

        if not selected:
            print("No valid foreground slices.")
            continue

        fig, ax = plt.subplots(
            len(selected), 3,
            figsize=(11, 3.5*len(selected)),
            squeeze=False
        )

        for rank, i in enumerate(selected):

            ax[rank, 0].imshow(
                images[i], cmap="gray"
            )

            ax[rank, 0].set_title(
                f"Rank {rank+1} | Slice {i}"
            )

            ax[rank, 1].imshow(
                images[i], cmap="gray"
            )

            ax[rank, 1].imshow(
                np.ma.masked_where(
                    masks[i] == 0, masks[i]
                ),
                cmap="autumn",
                alpha=0.45,
                vmin=0, vmax=1
            )

            ax[rank, 1].set_title(
                f"Area: {areas[i]:.2f} cm2"
            )

            p = np.clip(
                probs[i], 1e-7, 1-1e-7
            )

            entropy = -(
                p*np.log2(p)
                + (1-p)*np.log2(1-p)
            )

            ax[rank, 2].imshow(
                entropy,
                cmap="inferno",
                vmin=0, vmax=1
            )

            ax[rank, 2].set_title(
                "Predictive entropy"
            )

            for a in ax[rank]:
                a.axis("off")

        fig.suptitle(
            f"{patient}: Intelligent Slice Selection"
        )

        fig.tight_layout()

        fig.savefig(
            OUT/f"{patient}_top_slices.png",
            dpi=200
        )

        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            positions, score,
            label="Selection score"
        )

        ax.scatter(
            positions[selected],
            score[selected],
            color="red",
            label="Selected slices",
            zorder=5
        )

        ax.set_xlabel("Physical slice position (mm)")
        ax.set_ylabel("Selection score")
        ax.set_title(f"{patient}: Slice ranking")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            OUT/f"{patient}_ranking.png",
            dpi=200
        )

        plt.close(fig)

pd.concat(
    all_rows, ignore_index=True
).to_csv(
    OUT/"all_slice_scores.csv",
    index=False
)

pd.concat(
    selected_rows, ignore_index=True
).to_csv(
    OUT/"selected_slices.csv",
    index=False
)

print("\n[PASS] Intelligent slice selection completed.")
