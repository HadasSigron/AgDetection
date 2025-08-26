from __future__ import annotations
from pathlib import Path
from typing import Dict
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class PlantDocDataset(Dataset):
    """
    Minimal image classification dataset adapter.

    Expected layout:
        root/
          class_a/  (images at any depth)
          class_b/

    We recurse inside each class folder (so nested subfolders are fine).
    """

    def __init__(self, root: Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []  # list[(path, class_idx)]

        classes = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        if not classes:
            raise ValueError(f"No class folders found under: {self.root}")

        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(classes)}

        # Collect images at any depth within each class folder
        exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        for c in classes:
            class_dir = self.root / c
            for pat in exts:
                for img_path in class_dir.rglob(pat):
                    if img_path.is_file():
                        self.samples.append((img_path, self.class_to_idx[c]))

        if not self.samples:
            raise ValueError(
                f"No images found under {self.root} (searched recursively for jpg/jpeg/png)"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y, str(path)

    # ---------- Transforms & Loader ----------

    @staticmethod
    def default_transforms(size: int = 224):
        """
        Standard evaluation transforms for ImageNet-pretrained backbones.
        `size` controls the square resize (e.g., 224 / 256 / 320 / 384 / 448).
        """
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @staticmethod
    def make_loader(root: Path,
                    batch_size: int = 16,
                    num_workers: int = 0,
                    size: int = 224):
        """
        Build a deterministic DataLoader for evaluation.

        Args:
            root: dataset root folder (classes as subfolders)
            batch_size: eval batch size
            num_workers: DataLoader workers
            size: input resolution fed to the model
        """
        ds = PlantDocDataset(root, transform=PlantDocDataset.default_transforms(size=size))
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
