from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class CHAOSDataset(Dataset):

    def __init__(
        self,
        split="train",
        modality="combined",
        max_slices=40
    ):

        self.images = []
        self.masks = []
        self.patients = []
        self.modalities = []

        root = Path("data/processed") / split

        for path in sorted(root.glob("*.npz")):

            with np.load(path) as data:

                mod = str(data["modality"])
                patient = str(data["patient"])

                if modality != "combined" and mod != modality:
                    continue

                images = data["images"]
                masks = data["masks"]

                indices = np.arange(len(images))

                if split == "train" and len(indices) > max_slices:

                    indices = np.linspace(
                        0, len(images)-1,
                        max_slices,
                        dtype=int
                    )

                for i in indices:
                    self.images.append(images[i])
                    self.masks.append(masks[i])
                    self.patients.append(patient)
                    self.modalities.append(mod)

        if not self.images:
            raise RuntimeError(
                f"No data found: {split}, {modality}"
            )

        self.images = np.asarray(
            self.images, dtype=np.float32
        )

        self.masks = np.asarray(
            self.masks, dtype=np.float32
        )

        print(
            f"[DATASET] {split} | {modality} | "
            f"{len(self.images)} slices"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = torch.from_numpy(
            self.images[index]
        ).unsqueeze(0)

        mask = torch.from_numpy(
            self.masks[index]
        ).unsqueeze(0)

        return image, mask
