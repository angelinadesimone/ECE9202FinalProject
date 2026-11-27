from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import SimCLRModel

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_SEED = 42


class ContrastiveImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, paths: Sequence[Path], image_size: int) -> None:
        self.paths = list(paths)
        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            return self.transform(image), self.transform(image)


class EvaluationImageDataset(Dataset[tuple[torch.Tensor, str]]):
    def __init__(self, paths: Sequence[Path], image_size: int) -> None:
        self.paths = list(paths)
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size + 16),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), str(path)


def find_images(root: Path) -> list[Path]:
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(paths) < 12:
        raise ValueError(f"Expected at least 12 images under {root}; found {len(paths)}")
    return paths


def split_paths(
    paths: Sequence[Path], seed: int
) -> tuple[list[Path], list[Path], list[Path]]:
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * 0.70)
    validation_end = int(len(shuffled) * 0.85)
    train_paths = shuffled[:train_end]
    validation_paths = shuffled[train_end:validation_end]
    test_paths = shuffled[validation_end:]
    if min(len(train_paths), len(validation_paths), len(test_paths)) < 2:
        raise ValueError("Each split needs at least two images for contrastive learning.")
    return train_paths, validation_paths, test_paths


def nt_xent_loss(
    first: torch.Tensor, second: torch.Tensor, temperature: float
) -> torch.Tensor:
    if first.shape[0] < 2:
        raise ValueError("Contrastive batches must contain at least two images.")
    projections = F.normalize(torch.cat((first, second), dim=0), dim=1)
    logits = projections @ projections.T / temperature
    count = projections.shape[0]
    logits.fill_diagonal_(float("-inf"))
    positives = (torch.arange(count, device=projections.device) + count // 2) % count
    return F.cross_entropy(logits, positives)


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, seed: int
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def run_epoch(
    model: SimCLRModel,
    loader: DataLoader,
    device: torch.device,
    temperature: float,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_images = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for first, second in loader:
            if first.shape[0] < 2:
                continue
            first = first.to(device, non_blocking=True)
            second = second.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = nt_xent_loss(model(first), model(second), temperature)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * first.shape[0]
            total_images += first.shape[0]
    if total_images == 0:
        raise ValueError("No complete contrastive batches were available.")
    return total_loss / total_images


def save_checkpoint(
    path: Path, model: SimCLRModel, epoch: int, validation_loss: float, seed: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "seed": seed,
            "image_size": 160,
            "projection_dim": 128,
        },
        path,
    )


def train_stage(
    name: str,
    train_paths: Sequence[Path],
    validation_paths: Sequence[Path],
    model: SimCLRModel,
    output_path: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    temperature: float,
    seed: int,
) -> SimCLRModel:
    train_loader = make_loader(
        ContrastiveImageDataset(train_paths, 160), batch_size, True, seed
    )
    validation_loader = make_loader(
        ContrastiveImageDataset(validation_paths, 160), batch_size, False, seed + 1
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best_loss = float("inf")
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, device, temperature, optimizer)
        validation_loss = run_epoch(
            model, validation_loader, device, temperature, optimizer=None
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        print(
            f"{name} epoch {epoch}/{epochs}: "
            f"train_loss={train_loss:.4f}, validation_loss={validation_loss:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            save_checkpoint(output_path, model, epoch, best_loss, seed)

    history_path = output_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    best_checkpoint = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"])
    return model


def write_split_manifest(
    path: Path,
    train_paths: Sequence[Path],
    validation_paths: Sequence[Path],
    test_paths: Sequence[Path],
) -> None:
    manifest = {
        "train": [str(item) for item in train_paths],
        "validation": [str(item) for item in validation_paths],
        "test": [str(item) for item in test_paths],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def cluster_test_split(
    model: SimCLRModel,
    paths: Sequence[Path],
    device: torch.device,
    batch_size: int,
    output_csv: Path,
    seed: int,
) -> float:
    loader = make_loader(
        EvaluationImageDataset(paths, 160), batch_size, False, seed
    )
    model.eval()
    embeddings: list[np.ndarray] = []
    image_paths: list[str] = []
    with torch.no_grad():
        for images, batch_paths in loader:
            features = F.normalize(model.encoder(images.to(device)), dim=1)
            embeddings.append(features.cpu().numpy())
            image_paths.extend(batch_paths)

    feature_matrix = np.concatenate(embeddings, axis=0)
    cluster_ids = KMeans(n_clusters=2, random_state=seed, n_init=10).fit_predict(
        feature_matrix
    )
    score = float(silhouette_score(feature_matrix, cluster_ids))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "cluster"])
        writer.writerows(
            (image_path, f"cluster_{cluster_id}")
            for image_path, cluster_id in zip(image_paths, cluster_ids)
        )
    print(
        f"Saved {len(image_paths)} unlabeled test assignments to {output_csv}; "
        f"2-cluster silhouette={score:.4f}"
    )
    return score


def load_model(checkpoint_path: Path, device: torch.device) -> SimCLRModel:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SimCLRModel(projection_dim=int(checkpoint["projection_dim"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device)


def run_pipeline(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.finetune_epochs < 1:
        raise ValueError("Epoch counts must be positive.")
    if args.batch_size < 2 or args.temperature <= 0 or args.learning_rate <= 0:
        raise ValueError("Batch size must be >= 2; temperature and learning rate must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU was requested but PyTorch cannot access one. "
            "Check the NVIDIA driver and CUDA-enabled PyTorch install."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    print(f"Training on {torch.cuda.get_device_name(device)}")

    output_dir = Path(args.output_dir)
    source_paths = find_images(Path(args.source_root))
    source_train, source_validation, source_test = split_paths(source_paths, args.seed)
    write_split_manifest(
        output_dir / "source_split.json",
        source_train,
        source_validation,
        source_test,
    )

    model = SimCLRModel().to(device)
    source_checkpoint = output_dir / "source_simclr.pt"
    model = train_stage(
        "source pretraining",
        source_train,
        source_validation,
        model,
        source_checkpoint,
        device,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.temperature,
        args.seed,
    )
    cluster_test_split(
        model,
        source_test,
        device,
        args.batch_size,
        output_dir / "source_test_clusters.csv",
        args.seed,
    )

    target_paths = find_images(Path(args.target_root))
    target_train, target_validation, target_test = split_paths(
        target_paths, args.seed + 1
    )
    write_split_manifest(
        output_dir / "target_split.json",
        target_train,
        target_validation,
        target_test,
    )
    target_checkpoint = output_dir / "bioprint_simclr.pt"
    model = train_stage(
        "bioprint fine-tuning",
        target_train,
        target_validation,
        model,
        target_checkpoint,
        device,
        args.finetune_epochs,
        args.batch_size,
        args.learning_rate / 10,
        args.temperature,
        args.seed + 1,
    )
    cluster_test_split(
        model,
        target_test,
        device,
        args.batch_size,
        output_dir / "bioprint_test_clusters.csv",
        args.seed + 1,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-supervised CNN pretraining, fine-tuning, and 2-cluster evaluation."
    )
    parser.add_argument("--source-root", required=True, help="FDM dataset image directory")
    parser.add_argument(
        "--target-root",
        default="images",
        help="Unlabeled bioprint image directory (default: ./images)",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
