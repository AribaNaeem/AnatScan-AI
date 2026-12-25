from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import cv2
import yaml

from src.models.mini_unet import MiniUNet


class AnatoScanEngine:

    def __init__(self, checkpoint_dir="checkpoints"):

        torch.set_num_threads(2)

        self.device = torch.device("cpu")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.models = {}

        with open("configs/baseline.yaml") as f:
            self.config = yaml.safe_load(f)

        self.settings = self.config["inference"]

        self.routing = {
            "CT": "combined",
            "MR": "MR"
        }

    def load_model(self, name):

        if name not in self.models:

            model = MiniUNet().to(self.device)

            checkpoint = torch.load(
                self.checkpoint_dir / f"{name}_best.pt",
                map_location=self.device,
                weights_only=True
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.eval()

            self.models[name] = model

        return self.models[name]

    @staticmethod
    def normalize(values):

        values = np.asarray(values, dtype=float)

        span = values.max() - values.min()

        if span < 1e-8:
            return np.zeros_like(values)

        return (values - values.min()) / span

    def predict(self, images, modality, model_name=None):

        if modality not in self.routing:
            raise ValueError("Modality must be CT or MR")

        images = np.asarray(images, dtype=np.float32)

        if images.ndim == 2:
            images = images[None]

        if images.ndim != 3 or images.shape[1:] != (128, 128):
            raise ValueError("Expected N x 128 x 128 images")

        if not len(images):
            raise ValueError("Empty image series")

        if not np.isfinite(images).all():
            raise ValueError("Non-finite image values")

        if images.min() < 0 or images.max() > 1:
            raise ValueError("Images must be normalized to [0,1]")

        name = model_name or self.routing[modality]

        model = self.load_model(name)

        probabilities = []

        with torch.inference_mode():

            for start in range(0, len(images), 4):

                x = torch.from_numpy(
                    images[start:start+4]
                ).unsqueeze(1).to(self.device)

                p = torch.sigmoid(model(x))

                probabilities.append(
                    p.squeeze(1).cpu().numpy()
                )

        probs = np.concatenate(probabilities)

        masks = (
            probs >= self.settings["threshold"]
        ).astype(np.uint8)

        p = np.clip(probs, 1e-7, 1-1e-7)

        entropy = -(
            p*np.log2(p)
            + (1-p)*np.log2(1-p)
        )

        return masks, probs, entropy, name

    def analyze(
        self,
        images,
        spacing,
        positions,
        modality,
        model_name=None
    ):

        start = time.perf_counter()

        images = np.asarray(images, dtype=np.float32)
        spacing = np.asarray(spacing, dtype=float)
        positions = np.asarray(positions, dtype=float)

        if images.ndim != 3 or not len(images):
            raise ValueError("Expected nonempty image series")

        n = len(images)

        if spacing.ndim != 2 or spacing.shape[0] != n or spacing.shape[1] < 2:
            raise ValueError("Invalid spacing shape")

        if positions.shape != (n,):
            raise ValueError("Invalid positions shape")

        if not np.isfinite(spacing[:, :2]).all() or np.any(spacing[:, :2] <= 0):
            raise ValueError("Invalid physical pixel spacing")

        if not np.isfinite(positions).all():
            raise ValueError("Invalid slice positions")

        masks, probs, entropy, name = self.predict(
            images, modality, model_name
        )

        rows = []

        for i, mask in enumerate(masks):

            fg = mask.astype(bool)

            sy, sx = spacing[i, :2]

            area = fg.sum() * sy * sx / 100

            width = height = 0.0

            if fg.any():

                y, x = np.where(fg)

                width = (x.max()-x.min()+1)*sx/10
                height = (y.max()-y.min()+1)*sy/10

            rows.append({
                "slice": i,
                "position_mm": positions[i],
                "coverage": fg.mean(),
                "area_cm2": area,
                "width_cm": width,
                "height_cm": height,
                "equivalent_diameter_cm": (
                    2*np.sqrt(area/np.pi)
                ),
                "confidence": (
                    probs[i][fg].mean()
                    if fg.any() else 0.0
                ),
                "foreground_entropy": (
                    entropy[i][fg].mean()
                    if fg.any() else np.nan
                ),
                "sharpness": cv2.Laplacian(
                    images[i],
                    cv2.CV_32F
                ).var()
            })

        df = pd.DataFrame(rows)

        df["selection_score"] = (
            self.settings["coverage_weight"]
            * self.normalize(df["coverage"])
            + self.settings["confidence_weight"]
            * df["confidence"]
            + self.settings["quality_weight"]
            * self.normalize(df["sharpness"])
        )

        selected = []

        candidates = df[
            df["coverage"] > 0
        ].sort_values(
            "selection_score", ascending=False
        )

        for _, row in candidates.iterrows():

            i = int(row["slice"])

            if all(
                abs(positions[i]-positions[j]) >= 10
                for j in selected
            ):
                selected.append(i)

            if len(selected) >= self.settings["top_k_slices"]:
                break

        df["selected"] = df["slice"].isin(selected)

        order = np.argsort(positions)

        z = positions[order] / 10

        volume = None

        if len(z) > 1 and np.all(np.diff(z) > 0):

            volume = float(np.trapezoid(
                df["area_cm2"].to_numpy()[order],
                x=z
            ))

        return {
            "model": name,
            "modality": modality,
            "images": images,
            "masks": masks,
            "probabilities": probs,
            "entropy": entropy,
            "measurements": df,
            "selected_slices": selected,
            "estimated_scan_volume_ml": volume,
            "predicted_boundary_foreground": bool(
                masks[order[0]].any()
                or masks[order[-1]].any()
            ),
            "max_area_cm2": float(
                df["area_cm2"].max()
            ),
            "inference_seconds": (
                time.perf_counter()-start
            )
        }
