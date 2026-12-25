from pathlib import Path
import json

import numpy as np

from src.inference import AnatoScanEngine

engine = AnatoScanEngine()

OUT = Path("results/inference")
OUT.mkdir(parents=True, exist_ok=True)

summary = []

for path in sorted(
    Path("data/processed/test").glob("*.npz")
):

    with np.load(path) as data:

        result = engine.analyze(
            images=data["images"],
            spacing=data["spacing"],
            positions=data["positions"],
            modality=str(data["modality"])
        )

    patient = path.stem

    report = {
        "patient": patient,
        "modality": result["modality"],
        "model": result["model"],
        "slices": len(result["images"]),
        "selected_slices": result["selected_slices"],
        "max_area_cm2": result["max_area_cm2"],
        "estimated_scan_volume_ml": (
            result["estimated_scan_volume_ml"]
        ),
        "predicted_boundary_foreground": (
            result["predicted_boundary_foreground"]
        ),
        "inference_seconds": (
            result["inference_seconds"]
        )
    }

    result["measurements"].to_csv(
        OUT/f"{patient}_measurements.csv",
        index=False
    )

    with open(
        OUT/f"{patient}_report.json", "w"
    ) as f:
        json.dump(report, f, indent=2)

    summary.append(report)

    print(json.dumps(report, indent=2))

with open(OUT/"inference_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n[PASS] Unified inference engine completed.")
