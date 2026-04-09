import argparse
import csv
import json
import os
import random
import re
import time
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from matplotlib import pyplot as plt
from PIL import Image
from skimage.feature import hog
from torch.utils.data import Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.datasets import ImageFolder

matplotlib.use("Agg")

# Ignore noisy image-library warnings to keep experiment logs readable.
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUPPORTED_DATASETS = ("SVHN", "MNIST", "FashionMNIST", "USPS", "UFPR-AMR")
MODEL_ORDER = ("HOG + BP", "MobileNetV3")
NUM_CLASSES = 10
UFPR_AMR_CACHE_ROOT = Path("data") / "ufpr_amr_digits"
GRAYSCALE_DATASETS = {"MNIST", "FashionMNIST", "USPS"}


class HOGTransform:
    """Convert images to grayscale HOG features."""

    def __init__(self, image_size=32):
        self.image_size = image_size

    def __call__(self, img):
        img_gray = np.array(img.convert("L"))
        features = hog(
            img_gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=False,
        )
        return torch.tensor(features, dtype=torch.float32)


class BPNetwork(nn.Module):
    """A lightweight MLP used after HOG feature extraction."""

    def __init__(self, input_size, num_classes=NUM_CLASSES, hidden_sizes=(256, 128), dropout=0.2):
        super().__init__()
        layers = []
        in_features = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_features = hidden_size
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def get_cnn_model(num_classes=NUM_CLASSES, pretrained=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def build_bp_transform(image_size):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            HOGTransform(image_size=image_size),
        ]
    )


def build_cnn_transform(dataset_name, image_size):
    transform_steps = [transforms.Resize((image_size, image_size))]
    # Keep true RGB information for natural/real-scene datasets such as SVHN and UFPR-AMR.
    if dataset_name in GRAYSCALE_DATASETS:
        transform_steps.append(transforms.Grayscale(num_output_channels=3))
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(transform_steps)


class UFPRAMRDataset(Dataset):
    """ImageFolder-compatible dataset built from cached UFPR-AMR digit crops."""

    def __init__(self, split, transform=None, root=UFPR_AMR_CACHE_ROOT):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.split_dir = self.root / split
        if not self.split_dir.exists():
            raise FileNotFoundError(
                "UFPR-AMR digit cache was not found. "
                "Run `python prepare_ufpr_amr.py --raw-root <path_to_extracted_dataset>` first."
            )
        self.image_folder = ImageFolder(self.split_dir, transform=transform)
        expected_classes = [str(index) for index in range(NUM_CLASSES)]
        if self.image_folder.classes != expected_classes:
            raise ValueError(
                f"UFPR-AMR cache at {self.split_dir} must contain class folders {expected_classes}, "
                f"but found {self.image_folder.classes}."
            )

    def __len__(self):
        return len(self.image_folder)

    def __getitem__(self, index):
        return self.image_folder[index]


def get_ufpr_amr_cache_root(root="./data"):
    return Path(root) / "ufpr_amr_digits"


def ensure_ufpr_amr_cache_exists(root="./data"):
    cache_root = get_ufpr_amr_cache_root(root)
    required_dirs = [cache_root / split / str(index) for split in ("train", "test") for index in range(NUM_CLASSES)]
    missing_dirs = [path for path in required_dirs if not path.exists()]
    if missing_dirs:
        raise FileNotFoundError(
            "UFPR-AMR processed cache is incomplete or missing. "
            "Expected directories under data/ufpr_amr_digits/train|test/0-9. "
            "Create them with `python prepare_ufpr_amr.py --raw-root <path_to_extracted_dataset>`."
        )
    return cache_root


def build_dataset(dataset_name, train, transform):
    root = "./data"
    if dataset_name == "SVHN":
        split = "train" if train else "test"
        return torchvision.datasets.SVHN(root=root, split=split, download=True, transform=transform)
    if dataset_name == "MNIST":
        return torchvision.datasets.MNIST(root=root, train=train, download=True, transform=transform)
    if dataset_name == "FashionMNIST":
        return torchvision.datasets.FashionMNIST(root=root, train=train, download=True, transform=transform)
    if dataset_name == "USPS":
        return torchvision.datasets.USPS(root=root, train=train, download=True, transform=transform)
    if dataset_name == "UFPR-AMR":
        ensure_ufpr_amr_cache_exists(root=root)
        split = "train" if train else "test"
        return UFPRAMRDataset(split=split, transform=transform, root=get_ufpr_amr_cache_root(root))
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def build_dataloader(dataset, batch_size, shuffle, num_workers, generator=None):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def infer_hog_feature_size(dataset):
    sample_feature, _ = dataset[0]
    return int(sample_feature.numel())


def extract_labels(dataset):
    if isinstance(dataset, torch.utils.data.Subset):
        parent_labels = extract_labels(dataset.dataset)
        return [parent_labels[index] for index in dataset.indices]
    if isinstance(dataset, UFPRAMRDataset):
        return list(dataset.image_folder.targets)
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        return targets.tolist() if hasattr(targets, "tolist") else list(targets)
    if hasattr(dataset, "labels"):
        labels = dataset.labels
        return labels.tolist() if hasattr(labels, "tolist") else list(labels)
    raise ValueError(f"Unable to extract labels from dataset type: {type(dataset)}")


def build_class_weights(dataset, num_classes=NUM_CLASSES):
    labels = extract_labels(dataset)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def maybe_limit_indices(indices, max_samples):
    if max_samples is None:
        return list(indices)
    return list(indices[: min(len(indices), max_samples)])


def build_timing_subset(dataset, timing_samples):
    sample_count = min(len(dataset), timing_samples)
    indices = list(range(sample_count))
    return torch.utils.data.Subset(dataset, indices)


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    deterministic_enabled = False
    deterministic_error = None
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
            deterministic_enabled = True
        except Exception as exc:  # pragma: no cover - environment specific
            deterministic_error = str(exc)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return deterministic_enabled, deterministic_error


def compute_split_indices(dataset_size, val_ratio, seed):
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("Validation ratio must be in the range (0, 1).")

    indices = list(range(dataset_size))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_size = max(1, int(dataset_size * val_ratio))
    if val_size >= dataset_size:
        val_size = dataset_size - 1
    val_indices = sorted(indices[:val_size])
    train_indices = sorted(indices[val_size:])
    return train_indices, val_indices


def create_run_directories(output_root):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_root) / timestamp
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "analysis").mkdir(parents=True, exist_ok=True)
    return run_dir, timestamp


def sanitize_name(name):
    return name.lower().replace(" ", "_").replace("+", "plus").replace("/", "_")


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_csv(rows, path, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix_image(matrix, class_names, title, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(
                col_index,
                row_index,
                f"{matrix[row_index, col_index]:.1f}" if matrix.dtype.kind == "f" else str(matrix[row_index, col_index]),
                ha="center",
                va="center",
                color="white" if matrix[row_index, col_index] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_classification_metrics(targets, predictions, num_classes=NUM_CLASSES):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        confusion[target, prediction] += 1

    class_totals = confusion.sum(axis=1)
    class_correct = np.diag(confusion)
    per_class_accuracy = []
    for total, correct in zip(class_totals, class_correct):
        if total == 0:
            per_class_accuracy.append(0.0)
        else:
            per_class_accuracy.append(float(correct / total * 100.0))

    overall_accuracy = float(np.mean(np.array(targets) == np.array(predictions)) * 100.0) if targets else 0.0
    return {
        "accuracy": overall_accuracy,
        "confusion_matrix": confusion,
        "per_class_accuracy": per_class_accuracy,
    }


def evaluate_model(model, eval_loader, model_name, timing_loader=None, collect_details=False):
    print(f"\nEvaluating {model_name}...", flush=True)
    model.eval()
    all_targets = []
    all_predictions = []
    total_infer_time = 0.0

    if timing_loader is not None and len(timing_loader.dataset) > 0:
        with torch.no_grad():
            warmup_inputs, _ = next(iter(timing_loader))
            warmup_inputs = warmup_inputs.to(DEVICE)
            _ = model(warmup_inputs)

    with torch.no_grad():
        for inputs, labels in eval_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            predictions = torch.argmax(outputs, dim=1)
            all_targets.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    inference_ms = None
    if timing_loader is not None and len(timing_loader.dataset) > 0:
        with torch.no_grad():
            for inputs, _ in timing_loader:
                inputs = inputs.to(DEVICE)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                start_time = time.perf_counter()
                _ = model(inputs)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                end_time = time.perf_counter()
                total_infer_time += end_time - start_time
        inference_ms = float((total_infer_time / len(timing_loader.dataset)) * 1000.0)

    metrics = compute_classification_metrics(all_targets, all_predictions)
    result = {
        "model_name": model_name,
        "accuracy": metrics["accuracy"],
        "params": None,
    }
    if inference_ms is not None:
        result["inference_ms"] = inference_ms
    if collect_details:
        result["confusion_matrix"] = metrics["confusion_matrix"]
        result["per_class_accuracy"] = metrics["per_class_accuracy"]

    print("-" * 56)
    print(f"{model_name} Report")
    print(f"Accuracy: {metrics['accuracy']:.2f}%")
    if inference_ms is not None:
        print(f"Inference per sample: {inference_ms:.4f} ms")
    print("-" * 56)
    return result


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_accuracy,
    seed,
    dataset_name,
    model_name,
    repeat_index,
    args,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_val_accuracy": best_val_accuracy,
            "seed": seed,
            "dataset_name": dataset_name,
            "model_name": model_name,
            "config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "image_size": args.image_size,
                "eval_batch_size": args.eval_batch_size,
                "timing_samples": args.timing_samples,
                "val_ratio": args.val_ratio,
                "repeat_index": repeat_index + 1,
            },
        },
        path,
    )


def train_model(
    model,
    trainloader,
    valloader,
    criterion,
    optimizer,
    epochs,
    model_name,
    checkpoint_path,
    seed,
    dataset_name,
    repeat_index,
    args,
    scheduler=None,
):
    total_batches = len(trainloader)
    best_val_accuracy = float("-inf")
    best_epoch = -1

    print(
        f"\nStarting training for {model_name}: {epochs} epochs, {total_batches} batches per epoch",
        flush=True,
    )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for inputs, labels in trainloader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            running_correct += (predicted == labels).sum().item()

        if scheduler is not None:
            scheduler.step()

        avg_loss = running_loss / max(1, total_batches)
        train_acc = 100.0 * running_correct / max(1, total)
        val_metrics = evaluate_model(model, valloader, f"{model_name} | Validation")
        val_accuracy = val_metrics["accuracy"]

        print(
            f"[{model_name}] Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | Val Acc: {val_accuracy:.2f}%",
            flush=True,
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                epoch + 1,
                best_val_accuracy,
                seed,
                dataset_name,
                model_name,
                repeat_index,
                args,
            )
            print(f"Saved new best checkpoint to {checkpoint_path}", flush=True)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    return {
        "best_val_accuracy": float(best_val_accuracy),
        "best_epoch": best_epoch,
    }


def create_model_bundle(model_key, dataset_name, args, train_dataset):
    if model_key == "HOG + BP":
        input_size = infer_hog_feature_size(train_dataset)
        model = BPNetwork(input_size=input_size, num_classes=NUM_CLASSES).to(DEVICE)
    elif model_key == "MobileNetV3":
        use_pretrained = bool(args.mobilenet_pretrained)
        model = get_cnn_model(num_classes=NUM_CLASSES, pretrained=use_pretrained).to(DEVICE)
        if use_pretrained:
            print(f"Using ImageNet-pretrained MobileNetV3 for {dataset_name}", flush=True)
    else:
        raise ValueError(f"Unknown model key: {model_key}")

    criterion = nn.CrossEntropyLoss()
    if dataset_name == "UFPR-AMR" and model_key == "MobileNetV3":
        class_weights = build_class_weights(train_dataset).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Using class-weighted loss for {dataset_name} | {model_key}: {class_weights.tolist()}", flush=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    return model, criterion, optimizer, scheduler


def build_dataset_splits(dataset_name, args, split_seed):
    train_indices_raw, val_indices_raw = compute_split_indices(
        dataset_size=len(build_dataset(dataset_name, train=True, transform=transforms.ToTensor())),
        val_ratio=args.val_ratio,
        seed=split_seed,
    )
    train_indices = maybe_limit_indices(train_indices_raw, args.max_train_samples)
    val_indices = maybe_limit_indices(val_indices_raw, args.max_test_samples)

    test_dataset_bp = build_dataset(dataset_name, train=False, transform=build_bp_transform(args.image_size))
    test_dataset_cnn = build_dataset(dataset_name, train=False, transform=build_cnn_transform(dataset_name, args.image_size))
    test_indices = maybe_limit_indices(list(range(len(test_dataset_bp))), args.max_test_samples)

    datasets = {}
    for model_key in MODEL_ORDER:
        if model_key == "HOG + BP":
            transform = build_bp_transform(args.image_size)
        else:
            transform = build_cnn_transform(dataset_name, args.image_size)

        full_train = build_dataset(dataset_name, train=True, transform=transform)
        full_test = build_dataset(dataset_name, train=False, transform=transform)
        datasets[model_key] = {
            "train": torch.utils.data.Subset(full_train, train_indices),
            "val": torch.utils.data.Subset(full_train, val_indices),
            "test": torch.utils.data.Subset(full_test, test_indices),
            "train_indices": train_indices,
            "val_indices": val_indices,
            "test_indices": test_indices,
        }
    return datasets


def run_single_repeat(dataset_name, model_key, repeat_index, args, run_dir):
    repeat_seed = args.seed + repeat_index
    print("\n" + "#" * 72)
    print(f"Dataset: {dataset_name} | Model: {model_key} | Repeat: {repeat_index + 1}/{args.repeats}")
    print("#" * 72)

    deterministic_enabled, deterministic_error = set_seed(repeat_seed, deterministic=not args.allow_nondeterministic)
    dataset_splits = build_dataset_splits(dataset_name, args, split_seed=repeat_seed)
    split_bundle = dataset_splits[model_key]

    data_generator = torch.Generator().manual_seed(repeat_seed)
    trainloader = build_dataloader(
        split_bundle["train"],
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=data_generator,
    )
    valloader = build_dataloader(
        split_bundle["val"],
        args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    testloader = build_dataloader(
        split_bundle["test"],
        args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    timing_set = build_timing_subset(split_bundle["test"], args.timing_samples)
    timing_loader = build_dataloader(timing_set, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model, criterion, optimizer, scheduler = create_model_bundle(model_key, dataset_name, args, split_bundle["train"])
    params = count_parameters(model)

    model_dir = sanitize_name(model_key)
    checkpoint_path = (
        run_dir
        / "checkpoints"
        / dataset_name
        / model_dir
        / f"repeat_{repeat_index + 1}"
        / "best.pt"
    )
    analysis_dir = run_dir / "analysis" / dataset_name / model_dir
    analysis_dir.mkdir(parents=True, exist_ok=True)

    train_result = train_model(
        model=model,
        trainloader=trainloader,
        valloader=valloader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=args.epochs,
        model_name=f"{dataset_name} | {model_key}",
        checkpoint_path=checkpoint_path,
        seed=repeat_seed,
        dataset_name=dataset_name,
        repeat_index=repeat_index,
        args=args,
        scheduler=scheduler,
    )

    test_metrics = evaluate_model(
        model,
        testloader,
        f"{dataset_name} | {model_key} | Test",
        timing_loader=timing_loader,
        collect_details=True,
    )
    test_metrics["params"] = params

    confusion_path = analysis_dir / f"repeat_{repeat_index + 1}_confusion_matrix.png"
    save_confusion_matrix_image(
        test_metrics["confusion_matrix"],
        [str(index) for index in range(NUM_CLASSES)],
        title=f"{dataset_name} - {model_key} - Repeat {repeat_index + 1}",
        output_path=confusion_path,
    )

    repeat_result = {
        "dataset": dataset_name,
        "model_name": model_key,
        "repeat_index": repeat_index + 1,
        "seed": repeat_seed,
        "deterministic_enabled": deterministic_enabled,
        "deterministic_error": deterministic_error,
        "train_size": len(split_bundle["train"]),
        "val_size": len(split_bundle["val"]),
        "test_size": len(split_bundle["test"]),
        "train_indices": split_bundle["train_indices"],
        "val_indices": split_bundle["val_indices"],
        "test_indices": split_bundle["test_indices"],
        "val_accuracy_best": train_result["best_val_accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "parameter_count": params,
        "inference_ms": test_metrics["inference_ms"],
        "per_class_accuracy": test_metrics["per_class_accuracy"],
        "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
        "best_epoch": train_result["best_epoch"],
        "checkpoint_path": str(checkpoint_path),
        "confusion_matrix_path": str(confusion_path),
    }
    save_json(
        repeat_result,
        analysis_dir / f"repeat_{repeat_index + 1}_details.json",
    )
    save_json(
        {"per_class_accuracy": repeat_result["per_class_accuracy"]},
        analysis_dir / f"repeat_{repeat_index + 1}_per_class_accuracy.json",
    )
    return repeat_result


def summarize_repeat_group(rows):
    confusion_matrices = [np.array(row["confusion_matrix"], dtype=np.float64) for row in rows]
    avg_confusion = np.mean(confusion_matrices, axis=0)

    per_class_arrays = np.array([row["per_class_accuracy"] for row in rows], dtype=np.float64)
    return {
        "dataset": rows[0]["dataset"],
        "model_name": rows[0]["model_name"],
        "repeats": len(rows),
        "params": rows[0]["parameter_count"],
        "val_acc_mean": mean(row["val_accuracy_best"] for row in rows),
        "val_acc_std": stdev(row["val_accuracy_best"] for row in rows) if len(rows) > 1 else 0.0,
        "test_acc_mean": mean(row["test_accuracy"] for row in rows),
        "test_acc_std": stdev(row["test_accuracy"] for row in rows) if len(rows) > 1 else 0.0,
        "infer_ms_mean": mean(row["inference_ms"] for row in rows),
        "infer_ms_std": stdev(row["inference_ms"] for row in rows) if len(rows) > 1 else 0.0,
        "best_epoch_mean": mean(row["best_epoch"] for row in rows),
        "best_epoch_std": stdev(row["best_epoch"] for row in rows) if len(rows) > 1 else 0.0,
        "per_class_accuracy_mean": per_class_arrays.mean(axis=0).tolist(),
        "per_class_accuracy_std": per_class_arrays.std(axis=0, ddof=1).tolist() if len(rows) > 1 else [0.0] * NUM_CLASSES,
        "average_confusion_matrix": avg_confusion.tolist(),
        "repeat_results": rows,
    }


def print_summary(summary_rows):
    print("\n" + "=" * 112)
    print("Final Summary")
    print("=" * 112)
    print(
        f"{'Dataset':<16}{'Model':<20}{'Repeats':>8}{'Val Mean':>12}{'Val Std':>12}"
        f"{'Test Mean':>12}{'Test Std':>12}{'Params':>16}{'Infer(ms)':>12}"
    )
    print("-" * 112)
    for row in summary_rows:
        print(
            f"{row['dataset']:<16}{row['model_name']:<20}{row['repeats']:>8}"
            f"{row['val_acc_mean']:>11.2f}%{row['val_acc_std']:>11.2f}"
            f"{row['test_acc_mean']:>11.2f}%{row['test_acc_std']:>11.2f}"
            f"{row['params']:>16,}{row['infer_ms_mean']:>12.4f}"
        )
    print("=" * 112)


def build_experiment_config(args, run_dir, timestamp):
    return {
        "timestamp": timestamp,
        "output_dir": str(run_dir),
        "datasets": list(args.datasets),
        "models": list(args.models),
        "seed": args.seed,
        "repeats": args.repeats,
        "val_ratio": args.val_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "image_size": args.image_size,
        "timing_samples": args.timing_samples,
        "num_workers": args.num_workers,
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "allow_nondeterministic": args.allow_nondeterministic,
        "mobilenet_pretrained": args.mobilenet_pretrained,
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def save_experiment_outputs(run_dir, config, raw_results, summaries):
    save_json(config, run_dir / "config.json")
    save_json(raw_results, run_dir / "raw_results.json")
    save_json(summaries, run_dir / "summary.json")

    csv_rows = []
    for row in summaries:
        csv_rows.append(
            {
                "dataset": row["dataset"],
                "model_name": row["model_name"],
                "repeats": row["repeats"],
                "val_acc_mean": row["val_acc_mean"],
                "val_acc_std": row["val_acc_std"],
                "test_acc_mean": row["test_acc_mean"],
                "test_acc_std": row["test_acc_std"],
                "params": row["params"],
                "infer_ms_mean": row["infer_ms_mean"],
                "infer_ms_std": row["infer_ms_std"],
                "best_epoch_mean": row["best_epoch_mean"],
                "best_epoch_std": row["best_epoch_std"],
            }
        )

    save_csv(
        csv_rows,
        run_dir / "summary.csv",
        fieldnames=[
            "dataset",
            "model_name",
            "repeats",
            "val_acc_mean",
            "val_acc_std",
            "test_acc_mean",
            "test_acc_std",
            "params",
            "infer_ms_mean",
            "infer_ms_std",
            "best_epoch_mean",
            "best_epoch_std",
        ],
    )

    for row in summaries:
        analysis_dir = run_dir / "analysis" / row["dataset"] / sanitize_name(row["model_name"])
        save_json(
            {
                "per_class_accuracy_mean": row["per_class_accuracy_mean"],
                "per_class_accuracy_std": row["per_class_accuracy_std"],
            },
            analysis_dir / "per_class_accuracy.json",
        )
        save_json(
            {"average_confusion_matrix": row["average_confusion_matrix"]},
            analysis_dir / "average_confusion_matrix.json",
        )
        save_confusion_matrix_image(
            np.array(row["average_confusion_matrix"], dtype=np.float64),
            [str(index) for index in range(NUM_CLASSES)],
            title=f"{row['dataset']} - {row['model_name']} - Average Confusion Matrix",
            output_path=analysis_dir / "average_confusion_matrix.png",
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-dataset lightweight recognition benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["SVHN", "MNIST", "FashionMNIST", "USPS", "UFPR-AMR"],
        help="Datasets to run. Supported: SVHN MNIST FashionMNIST USPS UFPR-AMR",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_ORDER),
        help='Models to run. Supported: "HOG + BP" "MobileNetV3"',
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--image-size", type=int, default=32, help="Unified input image size.")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation batch size.")
    parser.add_argument("--timing-samples", type=int, default=512, help="Number of samples used for timing.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit train samples for fast debugging.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Limit validation/test samples for debugging.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(4, os.cpu_count() or 0),
        help="Number of DataLoader workers.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeated runs per dataset/model.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio from the training set.")
    parser.add_argument("--output-root", type=str, default="runs", help="Root directory for experiment outputs.")
    parser.add_argument(
        "--mobilenet-pretrained",
        action="store_true",
        help="Use ImageNet-pretrained weights for MobileNetV3. Recommended for UFPR-AMR extension experiments.",
    )
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="Allow non-deterministic execution if deterministic algorithms are unavailable.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    invalid = [name for name in args.datasets if name not in SUPPORTED_DATASETS]
    if invalid:
        raise ValueError(f"Unsupported datasets found: {invalid}. Supported datasets: {SUPPORTED_DATASETS}")
    invalid_models = [name for name in args.models if name not in MODEL_ORDER]
    if invalid_models:
        raise ValueError(f"Unsupported models found: {invalid_models}. Supported models: {MODEL_ORDER}")
    if args.repeats < 1:
        raise ValueError("repeats must be at least 1.")

    run_dir, timestamp = create_run_directories(args.output_root)
    config = build_experiment_config(args, run_dir, timestamp)

    print(f"Device: {DEVICE}")
    print(f"Datasets: {', '.join(args.datasets)}")
    print(f"Models: {', '.join(args.models)}")
    print(
        f"Config: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, "
        f"image_size={args.image_size}, eval_batch_size={args.eval_batch_size}, timing_samples={args.timing_samples}, "
        f"max_train_samples={args.max_train_samples}, max_test_samples={args.max_test_samples}, "
        f"workers={args.num_workers}, seed={args.seed}, repeats={args.repeats}, val_ratio={args.val_ratio}, "
        f"mobilenet_pretrained={args.mobilenet_pretrained}"
    )
    print(f"Outputs will be saved to: {run_dir}")

    raw_results = []
    grouped_results = defaultdict(list)

    for dataset_name in args.datasets:
        for model_key in args.models:
            for repeat_index in range(args.repeats):
                repeat_result = run_single_repeat(dataset_name, model_key, repeat_index, args, run_dir)
                raw_results.append(repeat_result)
                grouped_results[(dataset_name, model_key)].append(repeat_result)

    summaries = []
    for dataset_name in args.datasets:
        for model_key in args.models:
            summaries.append(summarize_repeat_group(grouped_results[(dataset_name, model_key)]))

    save_experiment_outputs(run_dir, config, raw_results, summaries)
    print_summary(summaries)
    print(f"Saved config, raw results, summaries, checkpoints, and analysis outputs to {run_dir}")


if __name__ == "__main__":
    main()
