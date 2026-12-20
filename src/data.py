"""Dataset class and image transforms (same as the notebook, plus sorted file listing)."""
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import CLASS_NAMES


def build_transforms(img_size):
    """Return (train_transform, eval_transform). Train has light augmentation."""
    norm = transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(), norm])
    return train_tf, eval_tf


class BalancedDeepfakeDataset(Dataset):
    """Picks up to `samples_per_class` images from Fake/ and Real/ of one split folder.

    Fix vs notebook: file names are sorted() before sampling, so the same seed gives the
    same images on every operating system (os.listdir order is OS-dependent).
    `perturb` (optional) is a function (PIL image, index) -> PIL image, applied before the
    normal transform. Used only by the robustness test (NIST MEASURE 2.3).
    """

    def __init__(self, split_path, samples_per_class, transform, seed=42, perturb=None):
        self.transform = transform
        self.perturb = perturb
        self.samples = []                      # list of (path, label)
        rng = random.Random(seed)
        for label, class_name in enumerate(CLASS_NAMES):
            folder = Path(split_path) / class_name
            images = sorted(str(p) for p in folder.iterdir()
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            images = rng.sample(images, min(samples_per_class, len(images)))
            self.samples += [(img, label) for img in images]
        rng.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.perturb is not None:
            img = self.perturb(img, idx)
        return self.transform(img), label

    def class_counts(self):
        """Real per-class counts (replaces the notebook's stale 'xx Fake + xx Real')."""
        fake = sum(1 for _, y in self.samples if y == 0)
        return {"Fake": fake, "Real": len(self.samples) - fake}


def make_dataset(cfg, split, transform, samples_per_class=None, perturb=None):
    """split is 'Train', 'Validation' or 'Test'."""
    from src.config import path
    n = samples_per_class or cfg["samples_per_class"]
    return BalancedDeepfakeDataset(path(cfg, "data_dir") / split, n, transform,
                                   cfg["seed"], perturb)


def make_loader(dataset, cfg, shuffle=False):
    """DataLoader. num_workers comes from config (Windows: keep small)."""
    w = cfg["num_workers"]
    return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=w, persistent_workers=w > 0)
