from pathlib import Path
import numpy as np
import pandas as pd
import pydicom
import cv2
import re
import yaml
from PIL import Image
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data/raw/Train_Sets")
OUT = Path("data/processed")

with open("configs/baseline.yaml") as f:
    config = yaml.safe_load(f)

SIZE = tuple(config["data"]["image_size"])

SPLITS = {
    "train": ["CT_1", "CT_2", "CT_5",
              "MR_1", "MR_2", "MR_3"],
    "val": ["CT_6", "MR_5"],
    "test": ["CT_8", "MR_8"]
}

def natural_key(path):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", path.name)
    ]

def normalize(image, ds, modality):
    image = image.astype(np.float32)

    if modality == "CT":
        slope = float(ds.get("RescaleSlope", 1))
        intercept = float(ds.get("RescaleIntercept", 0))

        image = image * slope + intercept
        low, high = config["data"]["ct_window"]

    else:
        low, high = np.percentile(image, [1, 99])

    image = np.clip(image, low, high)
    return (image - low) / max(high - low, 1e-6)


def pair_files(base, modality):

    images = sorted(
        (base/"DICOM_anon").glob("*.dcm"),
        key=natural_key
    )

    masks = sorted(
        (base/"Ground").glob("*.png"),
        key=natural_key
    )

    assert len(images) == len(masks) > 0

    if modality == "CT":

        image_map = {}
        mask_map = {}

        for p in images:
            match = re.fullmatch(r"i(\d+),.*", p.stem)
            assert match, f"Unexpected CT filename: {p}"
            idx = int(match.group(1))
            assert idx not in image_map
            image_map[idx] = p

        for p in masks:
            match = re.fullmatch(r"liver_GT_(\d+)", p.stem)
            assert match, f"Unexpected mask filename: {p}"
            idx = int(match.group(1))
            assert idx not in mask_map
            mask_map[idx] = p

        assert set(image_map) == set(mask_map), (
            f"CT slice identifiers do not match: {base}"
        )

        pairs = [
            (image_map[i], mask_map[i])
            for i in sorted(image_map)
        ]

    else:

        mask_map = {p.stem: p for p in masks}

        assert len(mask_map) == len(masks)
        assert set(p.stem for p in images) == set(mask_map)

        pairs = [
            (p, mask_map[p.stem])
            for p in images
        ]

    print(f"[PASS] {modality}: {len(pairs)} matched pairs")
    print("First pair:", pairs[0][0].name, pairs[0][1].name)
    print("Last pair:", pairs[-1][0].name, pairs[-1][1].name)

    return pairs


rows = []

for split, patients in SPLITS.items():

    for patient in patients:

        modality, patient_id = patient.split("_")

        base = ROOT/modality/patient_id

        if modality == "MR":
            base = base/"T2SPIR"

        pairs = pair_files(base, modality)

        images = []
        masks = []
        spacings = []
        positions = []
        filenames = []

        print(f"\nProcessing {patient} [{split}]")

        for image_path, mask_path in tqdm(pairs):

            ds = pydicom.dcmread(image_path)

            image = ds.pixel_array
            mask = np.array(Image.open(mask_path))

            assert image.shape == mask.shape, (
                f"Shape mismatch: {image_path}"
            )

            mask = (
                mask > 0 if modality == "CT"
                else mask == 63
            ).astype(np.uint8)

            image = normalize(image, ds, modality)

            h, w = image.shape
            sy, sx = map(float, ds.PixelSpacing)

            image = cv2.resize(
                image, (SIZE[1], SIZE[0]),
                interpolation=cv2.INTER_AREA
            )

            mask = cv2.resize(
                mask, (SIZE[1], SIZE[0]),
                interpolation=cv2.INTER_NEAREST
            )

            orientation = np.asarray(
                ds.ImageOrientationPatient, dtype=float
            )

            normal = np.cross(
                orientation[:3], orientation[3:]
            )

            position = float(np.dot(
                np.asarray(ds.ImagePositionPatient,
                           dtype=float),
                normal
            ))

            images.append(image.astype(np.float32))
            masks.append(mask.astype(np.uint8))

            spacings.append([
                sy * h / SIZE[0],
                sx * w / SIZE[1],
                float(ds.SliceThickness)
            ])

            positions.append(position)
            filenames.append(image_path.name)

        order = np.argsort(positions)

        X = np.asarray(images)[order]
        Y = np.asarray(masks)[order]
        spacing = np.asarray(spacings)[order]
        positions = np.asarray(positions)[order]
        filenames = np.asarray(filenames)[order]

        assert np.isfinite(X).all()
        assert set(np.unique(Y)).issubset({0, 1})

        save_dir = OUT/split
        save_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            save_dir/f"{patient}.npz",
            images=X,
            masks=Y,
            spacing=spacing,
            positions=positions,
            filenames=filenames,
            modality=modality,
            patient=patient
        )

        rows.append({
            "patient": patient,
            "modality": modality,
            "split": split,
            "slices": len(X),
            "positive_slices": int(
                Y.any(axis=(1, 2)).sum()
            )
        })

        idx = int(np.argmax(Y.sum(axis=(1, 2))))

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))

        ax[0].imshow(X[idx], cmap="gray")
        ax[0].set_title("Medical image")

        ax[1].imshow(Y[idx], cmap="gray")
        ax[1].set_title("Liver ground truth")

        ax[2].imshow(X[idx], cmap="gray")
        ax[2].imshow(
            np.ma.masked_where(Y[idx] == 0, Y[idx]),
            cmap="autumn", alpha=0.45,
            vmin=0, vmax=1
        )
        ax[2].set_title("Segmentation overlay")

        for a in ax:
            a.axis("off")

        fig.suptitle(f"{patient} | {split}")
        plt.tight_layout()

        plt.savefig(
            f"results/plots/{patient}_overlay.png",
            dpi=150
        )

        plt.close()

        print(f"[PASS] {patient}: {X.shape}")

df = pd.DataFrame(rows)

df.to_csv(
    "data/splits/patient_splits.csv", index=False
)

df.to_csv(
    "results/eda/preprocessed_summary.csv", index=False
)

print("\n===== FINAL DATASET =====")
print(df.to_string(index=False))

print("\n===== SPLIT SUMMARY =====")
print(df.groupby("split")[["slices",
                          "positive_slices"]].sum())

print("\n[PASS] Preprocessing completed.")
