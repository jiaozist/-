import argparse
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from skimage.feature import hog
from torchvision.models import mobilenet_v3_small

# 忽略 skimage 的底层告警，避免实验输出过于嘈杂
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUPPORTED_DATASETS = ("SVHN", "MNIST", "FashionMNIST", "USPS")


class HOGTransform:
    """将输入图像转为灰度后提取 HOG 特征。"""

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
    """比原始单隐藏层 BP 更稳的轻量 MLP 版本。"""

    def __init__(self, input_size, num_classes=10, hidden_sizes=(256, 128), dropout=0.2):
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


def get_cnn_model(num_classes=10):
    model = mobilenet_v3_small(weights=None)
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
    if dataset_name != "SVHN":
        transform_steps.append(transforms.Grayscale(num_output_channels=3))
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(transform_steps)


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
    raise ValueError(f"暂不支持的数据集: {dataset_name}")


def build_dataloader(dataset, batch_size, shuffle, num_workers):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def infer_hog_feature_size(dataset):
    sample_feature, _ = dataset[0]
    return int(sample_feature.numel())


def build_timing_subset(dataset, timing_samples):
    sample_count = min(len(dataset), timing_samples)
    indices = list(range(sample_count))
    return torch.utils.data.Subset(dataset, indices)


def maybe_limit_dataset(dataset, max_samples):
    if max_samples is None:
        return dataset
    sample_count = min(len(dataset), max_samples)
    indices = list(range(sample_count))
    return torch.utils.data.Subset(dataset, indices)


def train_model(model, trainloader, criterion, optimizer, epochs, model_name, scheduler=None):
    total_batches = len(trainloader)
    print(f"\n开始训练 {model_name}（{epochs} 个 epoch, 每个 epoch {total_batches} 个 batch）", flush=True)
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
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            running_correct += (predicted == labels).sum().item()

        if scheduler is not None:
            scheduler.step()

        avg_loss = running_loss / total_batches
        train_acc = 100.0 * running_correct / total
        print(
            f"[{model_name}] Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}%",
            flush=True,
        )


def evaluate_model(model, eval_loader, timing_loader, model_name):
    print(f"\n开始评估 {model_name}...", flush=True)
    model.eval()
    correct = 0
    total = 0
    total_infer_time = 0.0

    with torch.no_grad():
        warmup_inputs, _ = next(iter(timing_loader))
        warmup_inputs = warmup_inputs.to(DEVICE)
        _ = model(warmup_inputs)

    with torch.no_grad():
        for inputs, labels in eval_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    with torch.no_grad():
        for inputs, _ in timing_loader:
            inputs = inputs.to(DEVICE)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            outputs = model(inputs)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()

            total_infer_time += end_time - start_time

    accuracy = 100.0 * correct / total
    avg_infer_time_ms = (total_infer_time / len(timing_loader.dataset)) * 1000
    params = count_parameters(model)

    result = {
        "model_name": model_name,
        "accuracy": accuracy,
        "params": params,
        "inference_ms": avg_infer_time_ms,
    }

    print("-" * 48)
    print(f"【{model_name} 评估报告】")
    print(f"测试准确率: {accuracy:.2f}%")
    print(f"模型参数量: {params:,}")
    print(f"单张推理耗时: {avg_infer_time_ms:.4f} ms")
    print("-" * 48)
    return result


def print_summary(results):
    print("\n" + "=" * 88)
    print("最终汇总（便于直接写实验结果）")
    print("=" * 88)
    print(f"{'Dataset':<16}{'Model':<24}{'Accuracy':>12}{'Params':>18}{'Infer(ms)':>18}")
    print("-" * 88)
    for row in results:
        print(
            f"{row['dataset']:<16}{row['model_name']:<24}{row['accuracy']:>11.2f}%"
            f"{row['params']:>18,}{row['inference_ms']:>18.4f}"
        )
    print("=" * 88)


def run_experiment_on_dataset(dataset_name, args):
    print("\n" + "#" * 72)
    print(f"正在处理数据集: {dataset_name}")
    print("#" * 72)

    transform_bp = build_bp_transform(args.image_size)
    transform_cnn = build_cnn_transform(dataset_name, args.image_size)

    trainset_bp = build_dataset(dataset_name, train=True, transform=transform_bp)
    testset_bp = build_dataset(dataset_name, train=False, transform=transform_bp)
    trainset_cnn = build_dataset(dataset_name, train=True, transform=transform_cnn)
    testset_cnn = build_dataset(dataset_name, train=False, transform=transform_cnn)

    trainset_bp = maybe_limit_dataset(trainset_bp, args.max_train_samples)
    testset_bp = maybe_limit_dataset(testset_bp, args.max_test_samples)
    trainset_cnn = maybe_limit_dataset(trainset_cnn, args.max_train_samples)
    testset_cnn = maybe_limit_dataset(testset_cnn, args.max_test_samples)

    trainloader_bp = build_dataloader(trainset_bp, args.batch_size, shuffle=True, num_workers=args.num_workers)
    trainloader_cnn = build_dataloader(trainset_cnn, args.batch_size, shuffle=True, num_workers=args.num_workers)
    eval_loader_bp = build_dataloader(testset_bp, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    eval_loader_cnn = build_dataloader(testset_cnn, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)

    timing_set_bp = build_timing_subset(testset_bp, args.timing_samples)
    timing_set_cnn = build_timing_subset(testset_cnn, args.timing_samples)
    timing_loader_bp = build_dataloader(timing_set_bp, batch_size=1, shuffle=False, num_workers=args.num_workers)
    timing_loader_cnn = build_dataloader(timing_set_cnn, batch_size=1, shuffle=False, num_workers=args.num_workers)

    input_size = infer_hog_feature_size(trainset_bp)
    bp_model = BPNetwork(input_size=input_size, num_classes=10).to(DEVICE)
    cnn_model = get_cnn_model(num_classes=10).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer_bp = optim.AdamW(bp_model.parameters(), lr=args.lr, weight_decay=1e-4)
    optimizer_cnn = optim.AdamW(cnn_model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler_bp = optim.lr_scheduler.CosineAnnealingLR(optimizer_bp, T_max=args.epochs)
    scheduler_cnn = optim.lr_scheduler.CosineAnnealingLR(optimizer_cnn, T_max=args.epochs)

    train_model(bp_model, trainloader_bp, criterion, optimizer_bp, args.epochs, f"{dataset_name} | HOG + BP", scheduler_bp)
    bp_result = evaluate_model(bp_model, eval_loader_bp, timing_loader_bp, f"{dataset_name} | HOG + BP")

    train_model(
        cnn_model,
        trainloader_cnn,
        criterion,
        optimizer_cnn,
        args.epochs,
        f"{dataset_name} | MobileNetV3",
        scheduler_cnn,
    )
    cnn_result = evaluate_model(cnn_model, eval_loader_cnn, timing_loader_cnn, f"{dataset_name} | MobileNetV3")

    bp_result["dataset"] = dataset_name
    cnn_result["dataset"] = dataset_name
    return [bp_result, cnn_result]


def parse_args():
    parser = argparse.ArgumentParser(description="多数据集数字识别/分类实验脚本")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["SVHN", "MNIST", "FashionMNIST"],
        help="要运行的数据集，可选: SVHN MNIST FashionMNIST USPS",
    )
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=128, help="训练 batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--image-size", type=int, default=32, help="统一缩放后的输入尺寸")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="评估准确率时使用的大 batch size")
    parser.add_argument("--timing-samples", type=int, default=512, help="单张推理计时时抽样的测试样本数")
    parser.add_argument("--max-train-samples", type=int, default=None, help="仅用于快速调试，限制训练样本数")
    parser.add_argument("--max-test-samples", type=int, default=None, help="仅用于快速调试，限制测试样本数")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(4, os.cpu_count() or 0),
        help="DataLoader 的 worker 数量",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    invalid = [name for name in args.datasets if name not in SUPPORTED_DATASETS]
    if invalid:
        raise ValueError(f"存在不支持的数据集: {invalid}，当前仅支持 {SUPPORTED_DATASETS}")

    print(f"当前使用的计算设备: {DEVICE}")
    print(f"计划运行的数据集: {', '.join(args.datasets)}")
    print(
        f"训练配置: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, "
        f"image_size={args.image_size}, eval_batch_size={args.eval_batch_size}, "
        f"timing_samples={args.timing_samples}, max_train_samples={args.max_train_samples}, "
        f"max_test_samples={args.max_test_samples}, workers={args.num_workers}"
    )

    all_results = []
    for dataset_name in args.datasets:
        dataset_results = run_experiment_on_dataset(dataset_name, args)
        all_results.extend(dataset_results)

    print_summary(all_results)


if __name__ == "__main__":
    main()
