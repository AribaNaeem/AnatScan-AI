import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.mini_unet import MiniUNet

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["CT", "MR", "combined"],
    default="combined"
)

parser.add_argument(
    "--modality",
    choices=["CT", "MR", "combined"],
    default="combined"
)

args = parser.parse_args()

torch.set_num_threads(2)

OUT = Path(
    f"results/evaluation/{args.model}_to_{args.modality}"
)

OUT.mkdir(parents=True, exist_ok=True)

PRED = Path(
    f"results/predictions/{args.model}_to_{args.modality}"
)

PRED.mkdir(parents=True, exist_ok=True)

model = MiniUNet()

checkpoint = torch.load(
    f"checkpoints/{args.model}_best.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Validation Dice:", checkpoint["val_dice"])

def safe_div(a, b):
    return a / b if b else np.nan

def metrics(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    tn = int((~pred & ~target).sum())

    return {
        "dice": safe_div(2*tp, 2*tp+fp+fn),
        "iou": safe_div(tp, tp+fp+fn),
        "precision": safe_div(tp, tp+fp),
        "recall": safe_div(tp, tp+fn),
        "specificity": safe_div(tn, tn+fp),
        "accuracy": safe_div(tp+tn, tp+tn+fp+fn)
    }

def hd95(pred, target, spacing):

    pred = pred.astype(bool)
    target = target.astype(bool)

    if not pred.any() or not target.any():
        return np.nan

    ps = pred ^ binary_erosion(pred)
    ts = target ^ binary_erosion(target)

    d1 = distance_transform_edt(
        ~ts, sampling=spacing
    )[ps]

    d2 = distance_transform_edt(
        ~ps, sampling=spacing
    )[ts]

    return float(np.percentile(
        np.concatenate([d1, d2]), 95
    ))

patient_rows = []
slice_rows = []

all_predictions = []
all_targets = []

for path in sorted(
    Path("data/processed/test").glob("*.npz")
):

    with np.load(path) as data:

        X = data["images"]
        Y = data["masks"]
        spacing = data["spacing"]
        positions = data["positions"]
        modality = str(data["modality"])
        patient = str(data["patient"])

    if args.modality != "combined":
        if modality != args.modality:
            continue

    probabilities = []

    with torch.inference_mode():

        for start in range(0, len(X), 4):

            batch = torch.from_numpy(
                X[start:start+4]
            ).float().unsqueeze(1)

            probs = torch.sigmoid(model(batch))

            probabilities.extend(
                probs.squeeze(1).numpy()
            )

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(np.uint8)

    all_predictions.append(predictions)
    all_targets.append(Y)

    patient_metrics = metrics(predictions, Y)

    distances = []

    for i in range(len(X)):

        row = metrics(predictions[i], Y[i])

        distance = hd95(
            predictions[i],
            Y[i],
            spacing[i, :2]
        )

        distances.append(distance)

        row.update({
            "patient": patient,
            "modality": modality,
            "slice": i,
            "hd95_mm": distance,
            "gt_present": bool(Y[i].any()),
            "pred_present": bool(predictions[i].any())
        })

        slice_rows.append(row)

    valid = np.asarray(distances)
    valid = valid[np.isfinite(valid)]

    patient_metrics.update({
        "patient": patient,
        "modality": modality,
        "slices": len(X),
        "mean_slice_hd95_mm": (
            valid.mean() if len(valid) else np.nan
        ),
        "hd95_valid_slices": len(valid)
    })

    patient_rows.append(patient_metrics)

    np.savez_compressed(
        PRED/f"{patient}.npz",
        images=X,
        ground_truth=Y,
        predictions=predictions,
        probabilities=probabilities,
        spacing=spacing,
        positions=positions
    )

    # Representative slice selected by largest
    # ground-truth liver area, not highest Dice.

    i = int(np.argmax(Y.sum(axis=(1, 2))))

    fig, ax = plt.subplots(
        1, 5, figsize=(16, 4)
    )

    ax[0].imshow(X[i], cmap="gray")
    ax[0].set_title("Original image")

    ax[1].imshow(Y[i], cmap="gray")
    ax[1].set_title("Ground truth")

    ax[2].imshow(predictions[i], cmap="gray")
    ax[2].set_title("Predicted mask")

    ax[3].imshow(X[i], cmap="gray")
    ax[3].imshow(
        np.ma.masked_where(
            predictions[i] == 0,
            predictions[i]
        ),
        cmap="autumn",
        alpha=0.45,
        vmin=0, vmax=1
    )
    ax[3].set_title("Prediction overlay")

    ax[4].imshow(
        probabilities[i],
        cmap="viridis",
        vmin=0, vmax=1
    )
    ax[4].set_title("Probability map")

    for a in ax:
        a.axis("off")

    fig.suptitle(
        f"{patient} | Patient Dice: "
        f"{patient_metrics['dice']:.4f}"
    )

    plt.tight_layout()

    plt.savefig(
        OUT/f"{patient}_prediction.png",
        dpi=180
    )

    plt.close()

    print(
        f"\n{patient} | "
        f"Dice: {patient_metrics['dice']:.4f} | "
        f"IoU: {patient_metrics['iou']:.4f}"
    )

assert patient_rows, "No test patients evaluated"

patient_df = pd.DataFrame(patient_rows)
slice_df = pd.DataFrame(slice_rows)

patient_df.to_csv(
    OUT/"patient_metrics.csv", index=False
)

slice_df.to_csv(
    OUT/"slice_metrics.csv", index=False
)

pooled = metrics(
    np.concatenate(all_predictions),
    np.concatenate(all_targets)
)

pooled["model"] = args.model
pooled["test_modality"] = args.modality
pooled["patients"] = len(patient_rows)
pooled["slices"] = len(slice_rows)

pd.DataFrame([pooled]).to_csv(
    OUT/"overall_metrics.csv", index=False
)

print("\n===== PATIENT-WISE RESULTS =====")
print(patient_df.to_string(index=False))

print("\n===== POOLED TEST RESULTS =====")

for key, value in pooled.items():
    print(f"{key}: {value}")

print("\n===== PATIENT-MACRO RESULTS =====")

print(
    patient_df[
        ["dice", "iou", "precision", "recall"]
    ].mean()
)

print("\n[PASS] Independent evaluation completed.")
