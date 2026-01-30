import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import SimpleMNISTCNN


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/mnist")
    ap.add_argument("--out_dir", type=str, default="runs/mnist_cnn")
    ap.add_argument("--epochs", type=int, default=20)  # 改动：默认轮数从5增至20，适配学习率衰减（无需手动早停）
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    # 新增：添加权重衰减参数，方便调节，默认1e-4（防过拟合核心）
    ap.add_argument("--weight_decay", type=float, default=1e-4, help="L2 weight decay for optimizer")
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 改动：添加数据增强，提升泛化能力，解决过拟合（仅训练集用，测试集保持原变换）
    train_tfm = transforms.Compose([
        transforms.RandomRotation(10),  # 随机旋转±10°，适配MNIST手写体偏移
        transforms.RandomAffine(0, translate=(0.1, 0.1)),  # 随机平移±10%，不旋转
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),  # 保持原归一化参数（MNIST官方统计）
    ])
    # 测试集不变：仅做ToTensor+Normalize，避免数据增强引入噪声
    test_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # 改动：训练集用增强变换，测试集用原始变换
    train_ds = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=train_tfm)
    test_ds = datasets.MNIST(root=args.data_dir, train=False, download=True, transform=test_tfm)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = SimpleMNISTCNN().to(device)
    # 改动1：将Adam替换为AdamW（带权重衰减的Adam，防过拟合效果更优）
    # 改动2：加入weight_decay参数，从命令行传入或用默认1e-4
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    # 加上这一段（定义 scheduler）
    scheduler = ReduceLROnPlateau(
        optim, mode='max', factor=0.5, patience=3, min_lr=1e-6
    )


    epoch_losses = []
    best_acc = 0.0

    print(f"[INFO] device={device}, train={len(train_ds)}, test={len(test_ds)}")
    print(f"[INFO] optimizer=AdamW, lr={args.lr}, weight_decay={args.weight_decay}")  # 新增：打印优化器参数，方便调试

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()

            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))
        epoch_losses.append(avg_loss)

        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | test_acc={acc * 100:.2f}%")

        # 新增：每轮更新学习率（根据测试集准确率调整，核心！）
        scheduler.step(acc)

        # save checkpoints
        torch.save({"model": model.state_dict()}, out_dir / "last.pt")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict()}, out_dir / "best.pt")
            print(f"[SAVED] New best model (acc={best_acc * 100:.2f}%)")  # 新增：打印最佳模型保存提示，方便观察

    # plot loss curve
    plt.figure()
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title("MNIST CNN Training Loss")
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)

    print(f"\n[RESULT] Best test accuracy: {best_acc * 100:.2f}%")
    print(f"[SAVED] {out_dir / 'loss_curve.png'}")
    print(f"[SAVED] {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()