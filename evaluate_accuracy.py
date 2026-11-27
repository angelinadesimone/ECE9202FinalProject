from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import BinaryClassifier
from train import IMAGE_SUFFIXES

CLASS_NAMES = ("non-defected", "defected")
NON_DEFECTED_FOLDER_NAMES = {"ok", "good", "normal", "non-defected", "non_defected"}
IMAGE_SIZE = 160


class LabeledImageDataset(Dataset[tuple[torch.Tensor, int, str]]):
    def __init__(
        self, samples: Sequence[tuple[Path, int]], training: bool = False
    ) -> None:
        self.samples = list(samples)
        if training:
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(
                        brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                    ),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(IMAGE_SIZE + 16),
                    transforms.CenterCrop(IMAGE_SIZE),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                    ),
                ]
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label, str(path)


def is_defected_folder(folder_name: str) -> bool:
    return folder_name.strip().casefold() not in NON_DEFECTED_FOLDER_NAMES


def collect_labeled_images(root: Path) -> list[tuple[Path, int]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Labeled dataset directory does not exist: {root}")

    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    non_defected_dirs = [
        path for path in class_dirs if not is_defected_folder(path.name)
    ]
    defect_dirs = [path for path in class_dirs if is_defected_folder(path.name)]
    if not non_defected_dirs or not defect_dirs:
        names = ", ".join(path.name for path in class_dirs) or "(no class folders)"
        raise ValueError(
            "Expected an 'OK' (or equivalent) folder and at least one defect "
            f"class folder directly under {root}. Found: {names}"
        )

    samples: list[tuple[Path, int]] = []
    empty_classes: list[str] = []
    for class_dir in class_dirs:
        label = int(is_defected_folder(class_dir.name))
        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            empty_classes.append(class_dir.name)
        samples.extend((path, label) for path in images)

    if empty_classes:
        print(f"Skipping empty class folders: {', '.join(empty_classes)}")
    counts = Counter(label for _, label in samples)
    if any(counts[label] < 3 for label in (0, 1)):
        raise ValueError(
            "Need at least three images in each binary class to create "
            f"train/validation/test splits; found {dict(counts)}."
        )
    return samples


def stratified_split(
    samples: Sequence[tuple[Path, int]], seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    labels = [label for _, label in samples]
    indices = np.arange(len(samples))
    train_indices, remainder_indices = train_test_split(
        indices, test_size=0.30, random_state=seed, stratify=labels
    )
    remainder_labels = [labels[index] for index in remainder_indices]
    validation_indices, test_indices = train_test_split(
        remainder_indices,
        test_size=0.50,
        random_state=seed,
        stratify=remainder_labels,
    )
    return (
        [samples[index] for index in train_indices],
        [samples[index] for index in validation_indices],
        [samples[index] for index in test_indices],
    )


def make_loader(
    samples: Sequence[tuple[Path, int]],
    batch_size: int,
    training: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        LabeledImageDataset(samples, training=training),
        batch_size=batch_size,
        shuffle=training,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def initialize_encoder(model: BinaryClassifier, checkpoint_path: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state")
    if not isinstance(state, dict):
        raise ValueError(f"Invalid model checkpoint: {checkpoint_path}")
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise ValueError(
            f"Checkpoint has no CNN encoder weights: {checkpoint_path}"
        )
    model.encoder.load_state_dict(encoder_state, strict=True)


def run_epoch(
    model: BinaryClassifier,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.shape[0]
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(true_labels, predicted_labels)
    balanced_accuracy = balanced_accuracy_score(true_labels, predicted_labels)
    return average_loss, float(accuracy), float(balanced_accuracy)


def evaluate_split_accuracy(
    model: BinaryClassifier,
    samples: Sequence[tuple[Path, int]],
    batch_size: int,
    seed: int,
    device: torch.device,
) -> float:
    loader = make_loader(samples, batch_size, False, seed)
    _, accuracy, _ = run_epoch(
        model, loader, device, nn.CrossEntropyLoss()
    )
    return accuracy


def write_predictions(
    model: BinaryClassifier,
    loader: DataLoader,
    device: torch.device,
    output_path: Path,
) -> tuple[list[int], list[int]]:
    model.eval()
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_label", "predicted_label", "defected_probability"])
        with torch.no_grad():
            for images, labels, image_paths in loader:
                probabilities = model(images.to(device)).softmax(dim=1)
                predictions = probabilities.argmax(dim=1).cpu().tolist()
                true_batch = labels.tolist()
                true_labels.extend(true_batch)
                predicted_labels.extend(predictions)
                writer.writerows(
                    (
                        image_path,
                        CLASS_NAMES[true_label],
                        CLASS_NAMES[predicted_label],
                        f"{probability:.6f}",
                    )
                    for image_path, true_label, predicted_label, probability in zip(
                        image_paths,
                        true_batch,
                        predictions,
                        probabilities[:, 1].cpu().tolist(),
                    )
                )
    return true_labels, predicted_labels


def populate_missing_trial_accuracies(
    output_dir: Path, dataset_root: Path, batch_size: int
) -> None:
    report_paths = sorted(output_dir.glob("trial_*/accuracy_report.json"))
    incomplete_reports = []
    for report_path in report_paths:
        with report_path.open(encoding="utf-8") as file:
            report = json.load(file)
        if "train_accuracy" not in report or "validation_accuracy" not in report:
            incomplete_reports.append((report_path, report))

    if not incomplete_reports:
        return

    samples = collect_labeled_images(dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for report_path, report in incomplete_reports:
        train_samples, validation_samples, _ = stratified_split(
            samples, int(report["seed"])
        )
        checkpoint_path = report_path.parent / "binary_classifier.pt"
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        model = BinaryClassifier().to(device)
        model.load_state_dict(checkpoint["model_state"])
        report["train_accuracy"] = evaluate_split_accuracy(
            model, train_samples, batch_size, int(report["seed"]) + 3, device
        )
        report["validation_accuracy"] = evaluate_split_accuracy(
            model, validation_samples, batch_size, int(report["seed"]) + 1, device
        )
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def write_accuracy_summary(output_dir: Path) -> None:
    metrics = (
        ("Training accuracy", "train_accuracy"),
        ("Validation accuracy", "validation_accuracy"),
        ("Testing accuracy", "test_accuracy"),
    )
    reports: list[dict[str, object]] = []
    for report_path in sorted(output_dir.glob("trial_*/accuracy_report.json")):
        with report_path.open(encoding="utf-8") as file:
            reports.append(json.load(file))

    summary_rows: list[tuple[str, int, float, float | None]] = []
    for label, key in metrics:
        values = [float(report[key]) for report in reports if key in report]
        if not values:
            continue
        standard_deviation = statistics.stdev(values) if len(values) > 1 else None
        summary_rows.append(
            (label, len(values), statistics.mean(values), standard_deviation)
        )

    with (output_dir / "accuracy_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["metric", "trial_count", "mean_accuracy", "sample_std_dev_accuracy"]
        )
        writer.writerows(
            (
                label,
                count,
                f"{mean:.8f}",
                "" if standard_deviation is None else f"{standard_deviation:.8f}",
            )
            for label, count, mean, standard_deviation in summary_rows
        )

    markdown_lines = [
        "| Metric | Mean | Standard deviation | Trials |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, count, mean, standard_deviation in summary_rows:
        std_text = (
            "n/a"
            if standard_deviation is None
            else f"{standard_deviation * 100:.2f} percentage points"
        )
        markdown_lines.append(
            f"| {label} | {mean:.2%} | {std_text} | {count} |"
        )
    (output_dir / "accuracy_summary.md").write_text(
        "\n".join(markdown_lines) + "\n", encoding="utf-8"
    )


def write_trial_graphs(output_dir: Path) -> None:
    trial_reports: list[dict[str, object]] = []
    for report_path in sorted(output_dir.glob("trial_*/accuracy_report.json")):
        with report_path.open(encoding="utf-8") as file:
            trial_reports.append(json.load(file))

    loss_reports = [
        report
        for report in trial_reports
        if isinstance(report.get("training_loss_history"), list)
    ]
    if loss_reports:
        figure, axis = plt.subplots()
        for report in loss_reports:
            trial = str(report["trial"])
            losses = report["training_loss_history"]
            axis.plot(
                range(1, len(losses) + 1),
                losses,
                marker="o",
                label=trial,
            )
        axis.set_title("Training Loss by Trial")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Training loss")
        axis.legend(title="Trial")
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(output_dir / "training_loss_by_trial.png", dpi=150)
        plt.close(figure)

    accuracy_reports = [
        report for report in trial_reports if "test_accuracy" in report
    ]
    if accuracy_reports:
        trials = [str(report["trial"]) for report in accuracy_reports]
        accuracies = [float(report["test_accuracy"]) for report in accuracy_reports]
        figure, axis = plt.subplots()
        axis.plot(trials, accuracies, marker="o")
        axis.set_title("Final Test Accuracy by Trial")
        axis.set_xlabel("Trial")
        axis.set_ylabel("Test accuracy")
        axis.set_ylim(0, 1)
        axis.margins(x=0.15)
        for trial, accuracy in zip(trials, accuracies):
            axis.annotate(
                f"{accuracy:.4%}",
                (trial, accuracy),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
            )
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(output_dir / "test_accuracy_by_trial.png", dpi=150)
        plt.close(figure)


def generate_trial_seeds(trials: int, seed: int | None = None) -> list[int]:
    if trials < 1:
        raise ValueError("Number of trials must be at least 1.")
    generator = random.Random(seed)
    seeds: list[int] = []
    while len(seeds) < trials:
        trial_seed = generator.getrandbits(32)
        if trial_seed not in seeds:
            seeds.append(trial_seed)
    return seeds


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError("Early-stopping patience must be at least 1.")
        self.patience = patience
        self.best_metric = float("-inf")
        self.epochs_without_improvement = 0

    def update(self, metric: float) -> bool:
        if metric > self.best_metric:
            self.best_metric = metric
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


def train_and_evaluate(
    args: argparse.Namespace, trial_number: int, seed: int
) -> dict[str, object]:
    if (
        args.epochs < 1
        or args.batch_size < 2
        or args.learning_rate <= 0
        or args.patience < 1
    ):
        raise ValueError(
            "Epochs, learning rate, and patience must be positive; "
            "batch size must be >= 2."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    samples = collect_labeled_images(Path(args.dataset_root))
    train_samples, validation_samples, test_samples = stratified_split(
        samples, seed
    )
    for name, split in (
        ("train", train_samples),
        ("validation", validation_samples),
        ("test", test_samples),
    ):
        counts = Counter(CLASS_NAMES[label] for _, label in split)
        print(f"{name}: {len(split)} images; {dict(counts)}")

    model = BinaryClassifier()
    initialize_encoder(model, Path(args.checkpoint))
    model.to(device)

    train_loader = make_loader(train_samples, args.batch_size, True, seed)
    validation_loader = make_loader(
        validation_samples, args.batch_size, False, seed + 1
    )
    test_loader = make_loader(test_samples, args.batch_size, False, seed + 2)

    train_label_counts = Counter(label for _, label in train_samples)
    class_weights = torch.tensor(
        [
            len(train_samples) / (2 * train_label_counts[label])
            for label in range(len(CLASS_NAMES))
        ],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    trial_name = f"trial_{trial_number:03d}"
    output_dir = Path(args.output_dir) / trial_name
    output_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = output_dir / "binary_classifier.pt"
    best_validation_score = -1.0
    best_validation_loss = float("inf")
    early_stopping = EarlyStopping(args.patience)
    epochs_trained = 0
    training_loss_history: list[float] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epochs_trained = epoch
        train_loss, train_accuracy, _ = run_epoch(
            model, train_loader, device, loss_fn, optimizer
        )
        training_loss_history.append(train_loss)
        validation_loss, validation_accuracy, validation_balanced_accuracy = run_epoch(
            model, validation_loader, device, loss_fn
        )
        print(
            f"epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, train_accuracy={train_accuracy:.4f}, "
            f"validation_loss={validation_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.4f}, "
            f"validation_balanced_accuracy={validation_balanced_accuracy:.4f}"
        )
        if (
            validation_balanced_accuracy > best_validation_score
            or (
                validation_balanced_accuracy == best_validation_score
                and validation_loss < best_validation_loss
            )
        ):
            best_validation_score = validation_balanced_accuracy
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": list(CLASS_NAMES),
                    "epoch": epoch,
                    "validation_balanced_accuracy": validation_balanced_accuracy,
                    "seed": seed,
                },
                best_checkpoint_path,
            )
        if early_stopping.update(validation_balanced_accuracy):
            print(
                f"Early stopping after {epoch} epochs: "
                f"validation balanced accuracy did not improve for "
                f"{args.patience} consecutive epochs."
            )
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_time_seconds = time.perf_counter() - training_started

    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    train_accuracy = evaluate_split_accuracy(
        model, train_samples, args.batch_size, seed + 3, device
    )
    validation_accuracy = evaluate_split_accuracy(
        model, validation_samples, args.batch_size, seed + 1, device
    )
    true_labels, predicted_labels = write_predictions(
        model, test_loader, device, output_dir / "test_predictions.csv"
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    results: dict[str, object] = {
        "trial": trial_name,
        "seed": seed,
        "training_time_seconds": training_time_seconds,
        "training_loss_history": training_loss_history,
        "train_accuracy": train_accuracy,
        "validation_accuracy": validation_accuracy,
        "epochs_trained": epochs_trained,
        "stopped_early": epochs_trained < args.epochs,
        "early_stopping_metric": "validation_balanced_accuracy",
        "early_stopping_patience": args.patience,
        "dataset_root": str(Path(args.dataset_root).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "class_mapping": {
            "0": "non-defected (OK/good/normal)",
            "1": "defected (all other class folders)",
        },
        "split_sizes": {
            "train": len(train_samples),
            "validation": len(validation_samples),
            "test": len(test_samples),
        },
        "selected_epoch": int(checkpoint["epoch"]),
        "validation_balanced_accuracy": float(
            checkpoint["validation_balanced_accuracy"]
        ),
        "test_accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(true_labels, predicted_labels)
        ),
        "test_macro_f1": float(
            f1_score(true_labels, predicted_labels, average="macro", zero_division=0)
        ),
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "rows_true_columns_predicted": matrix.tolist(),
        },
        "classification_report": report,
    }
    report_path = output_dir / "accuracy_report.json"
    report_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(
        f"Test accuracy: {results['test_accuracy']:.4f}; "
        f"balanced accuracy: {results['test_balanced_accuracy']:.4f}; "
        f"macro F1: {results['test_macro_f1']:.4f}"
    )
    print(
        f"Training time: {training_time_seconds:.2f} seconds; "
        f"saved report to {report_path}"
    )
    return results


def run_trials(args: argparse.Namespace) -> list[dict[str, object]]:
    if args.trials < 1:
        raise ValueError("Number of trials must be at least 1.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    populate_missing_trial_accuracies(
        output_dir, Path(args.dataset_root), args.batch_size
    )
    write_accuracy_summary(output_dir)
    seeds = generate_trial_seeds(args.trials, args.seed)
    results = []
    for trial_number, seed in enumerate(seeds, start=1):
        print(f"\nStarting trial {trial_number:03d}/{args.trials} with seed {seed}")
        results.append(train_and_evaluate(args, trial_number, seed))
        write_trial_graphs(output_dir)
        write_accuracy_summary(output_dir)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a CNN on labeled OK/error folders and evaluate on held-out data."
    )
    parser.add_argument(
        "--dataset-root",
        default="data/3d-printing-errors",
        help="Folder containing OK and defect-category subfolders",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/bioprint_simclr.pt",
        help="Self-supervised CNN checkpoint used to initialize the encoder",
    )
    parser.add_argument("--output-dir", default="outputs/accuracy_test")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed for reproducibly generating distinct trial seeds",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_trials(parse_args())
