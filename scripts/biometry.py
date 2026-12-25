from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/biometry")

OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "CT": Path("results/predictions/combined_to_CT"),
    "MR": Path("results/predictions/MR_to_MR")
}

selected = pd.read_csv(
    "results/slice_selection/selected_slices.csv"
)

slice_rows = []
patient_rows = []

def measure(mask, spacing):

    mask = mask.astype(bool)

    sy, sx = spacing[:2]

    area = mask.sum() * sy * sx / 100

    if not mask.any():

        return {
            "area_cm2": 0.0,
            "width_cm": 0.0,
            "height_cm": 0.0,
            "equivalent_diameter_cm": 0.0
        }

    y, x = np.where(mask)

    width = (x.max() - x.min() + 1) * sx / 10

    height = (y.max() - y.min() + 1) * sy / 10

    diameter = 2 * np.sqrt(area / np.pi)

    return {
        "area_cm2": float(area),
        "width_cm": float(width),
        "height_cm": float(height),
        "equivalent_diameter_cm": float(diameter)
    }

def percentage_error(pred, gt):

    if gt <= 0:
        return np.nan

    return abs(pred - gt) / gt * 100

for modality, folder in SOURCES.items():

    for path in sorted(folder.glob("*.npz")):

        patient = path.stem

        with np.load(path) as data:

            images = data["images"]
            predictions = data["predictions"]
            targets = data["ground_truth"]
            spacing = data["spacing"]
            positions = data["positions"]

        pred_areas = []
        gt_areas = []

        patient_slices = []

        for i in range(len(images)):

            pred = measure(
                predictions[i], spacing[i]
            )

            gt = measure(
                targets[i], spacing[i]
            )

            pred_areas.append(pred["area_cm2"])
            gt_areas.append(gt["area_cm2"])

            row = {
                "patient": patient,
                "modality": modality,
                "slice": i,
                "position_mm": positions[i]
            }

            for key in pred:

                row[f"pred_{key}"] = pred[key]
                row[f"gt_{key}"] = gt[key]

                row[f"absolute_error_{key}"] = abs(
                    pred[key] - gt[key]
                )

                row[f"percentage_error_{key}"] = (
                    percentage_error(pred[key], gt[key])
                )

            slice_rows.append(row)
            patient_slices.append(row)

        pred_areas = np.asarray(pred_areas)
        gt_areas = np.asarray(gt_areas)

        order = np.argsort(positions)

        z = positions[order] / 10

        # Integrate cross-sectional areas using
        # actual physical slice positions.
        # cm2 * cm = cm3 = mL.

        gaps = np.diff(z)

        valid_geometry = (
            len(z) > 1
            and np.isfinite(z).all()
            and np.all(gaps > 0)
            and np.isfinite(spacing[:, :2]).all()
            and np.all(spacing[:, :2] > 0)
        )

        if valid_geometry:

            pred_volume = np.trapezoid(
                pred_areas[order], x=z
            )

            gt_volume = np.trapezoid(
                gt_areas[order], x=z
            )

        else:

            pred_volume = np.nan
            gt_volume = np.nan

        # Flag possible incomplete organ coverage.

        boundary_foreground = bool(
            targets[order[0]].any()
            or targets[order[-1]].any()
        )

        summary = {
            "patient": patient,
            "modality": modality,
            "slices": len(images),
            "pred_max_area_cm2": pred_areas.max(),
            "gt_max_area_cm2": gt_areas.max(),
            "area_mae_cm2": np.abs(
                pred_areas - gt_areas
            ).mean(),
            "pred_scan_volume_ml": pred_volume,
            "gt_scan_volume_ml": gt_volume,
            "volume_absolute_error_ml": abs(
                pred_volume - gt_volume
            ),
            "volume_percentage_error": percentage_error(
                pred_volume, gt_volume
            ),
            "valid_slice_geometry": valid_geometry,
            "gt_boundary_foreground": boundary_foreground
        }

        patient_rows.append(summary)

        print(f"\n===== {patient} BIOMETRY =====")

        for key, value in summary.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        # Area profile along physical scan axis.

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            positions[order],
            gt_areas[order],
            label="Ground truth",
            color="#0d9488",
            linewidth=2
        )

        ax.plot(
            positions[order],
            pred_areas[order],
            label="Prediction",
            color="#2563eb",
            linewidth=2
        )

        ax.fill_between(
            positions[order],
            gt_areas[order],
            pred_areas[order],
            alpha=0.15
        )

        ax.set_xlabel("Slice position (mm)")
        ax.set_ylabel("Liver area (cm2)")
        ax.set_title(f"{patient}: Anatomical area profile")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            OUT/f"{patient}_area_profile.png",
            dpi=200
        )

        plt.close(fig)

        # Visualize highest-ranked selected slice.

        top = selected[
            selected["patient"] == patient
        ].sort_values(
            "selection_score", ascending=False
        )

        if top.empty:
            continue

        i = int(top.iloc[0]["slice"])

        mask = predictions[i].astype(bool)

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.imshow(images[i], cmap="gray")

        if mask.any():

            ax.contour(
                mask,
                levels=[0.5],
                colors=["orange"],
                linewidths=1.5
            )

            y, x = np.where(mask)

            cx = (x.min() + x.max()) / 2
            cy = (y.min() + y.max()) / 2

            ax.annotate(
                "",
                xy=(x.max(), cy),
                xytext=(x.min(), cy),
                arrowprops={
                    "arrowstyle": "<->",
                    "color": "cyan",
                    "lw": 2
                }
            )

            ax.annotate(
                "",
                xy=(cx, y.max()),
                xytext=(cx, y.min()),
                arrowprops={
                    "arrowstyle": "<->",
                    "color": "lime",
                    "lw": 2
                }
            )

        m = measure(mask, spacing[i])

        label = (
            f"Area: {m['area_cm2']:.2f} cm2\n"
            f"Width: {m['width_cm']:.2f} cm\n"
            f"Height: {m['height_cm']:.2f} cm\n"
            f"Equivalent diameter: "
            f"{m['equivalent_diameter_cm']:.2f} cm"
        )

        ax.text(
            0.03, 0.03, label,
            transform=ax.transAxes,
            color="white",
            fontsize=10,
            bbox={
                "facecolor": "black",
                "alpha": 0.75
            }
        )

        ax.set_title(
            f"{patient} | Automated biometry | Slice {i}"
        )

        ax.axis("off")

        fig.tight_layout()

        fig.savefig(
            OUT/f"{patient}_biometry.png",
            dpi=220
        )

        plt.close(fig)

pd.DataFrame(slice_rows).to_csv(
    OUT/"slice_biometry.csv",
    index=False
)

pd.DataFrame(patient_rows).to_csv(
    OUT/"patient_biometry.csv",
    index=False
)

print("\n[PASS] Automated anatomical biometry completed.")
