from pathlib import Path
import pandas as pd
import numpy as np
import pydicom
from PIL import Image
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("data/raw/Train_Sets")
OUT = Path("results/eda")
OUT.mkdir(parents=True, exist_ok=True)

rows = []

for modality in ["CT", "MR"]:
    for patient in sorted((ROOT/modality).iterdir()):

        if not patient.is_dir():
            continue

        base = patient if modality == "CT" else patient/"T2SPIR"

        images = sorted((base/"DICOM_anon").glob("*.dcm"))
        masks = sorted((base/"Ground").glob("*.png"))

        assert len(images) == len(masks)
        assert len(images) > 0

        positive = 0
        fractions = []

        for path in masks:
            mask = np.array(Image.open(path))

            liver = mask > 0 if modality == "CT" else mask == 63

            positive += int(liver.any())
            fractions.append(liver.mean())

        ds = pydicom.dcmread(
            images[0], stop_before_pixels=True
        )

        rows.append({
            "patient": f"{modality}_{patient.name}",
            "modality": modality,
            "images": len(images),
            "masks": len(masks),
            "liver_positive_slices": positive,
            "liver_negative_slices": len(masks)-positive,
            "mean_liver_fraction": np.mean(fractions),
            "height": ds.Rows,
            "width": ds.Columns,
            "spacing_y_mm": float(ds.PixelSpacing[0]),
            "spacing_x_mm": float(ds.PixelSpacing[1]),
            "slice_thickness_mm": float(ds.SliceThickness)
        })

df = pd.DataFrame(rows)
df.to_csv(OUT/"dataset_summary.csv", index=False)

print("\n===== PATIENT STATISTICS =====")
print(df.to_string(index=False))

print("\n===== MODALITY SUMMARY =====")
print(df.groupby("modality")[
    ["images", "masks", "liver_positive_slices",
     "liver_negative_slices"]
].sum())

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    df["patient"],
    df["liver_positive_slices"],
    label="Liver present",
    color="#2563eb"
)

ax.bar(
    df["patient"],
    df["liver_negative_slices"],
    bottom=df["liver_positive_slices"],
    label="Liver absent",
    color="#94a3b8"
)

ax.set_title("CHAOS: Patient-wise Slice Distribution")
ax.set_xlabel("Patient")
ax.set_ylabel("Number of slices")
ax.legend()

plt.tight_layout()
plt.savefig(OUT/"patient_distribution.png", dpi=200)
plt.close()

print("\n[PASS] EDA completed")
print("Results saved in:", OUT)

