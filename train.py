"""Train the CNN on the FULL MNIST set (60k) with augmentation, save mnist_cnn.pt.

Why this beats the first version:
  * Uses all 60,000 training images via torchvision (auto-download) instead of
    the 6k CSV subset.
  * Augments with random rotation / translation / scale / shear so the model
    generalises to messy hand-drawn canvas digits, not just clean MNIST.

Run:  python train.py            # downloads MNIST to ./data on first run
"""
import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_def import MNISTNet

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# MNIST channel statistics.
MEAN, STD = 0.1307, 0.3081

train_tf = transforms.Compose([
    # Mimic the variability of mouse/canvas drawings.
    transforms.RandomAffine(
        degrees=12, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=8,
        fill=0,
    ),
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MEAN,), (STD,)),
])


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "mnist_cnn.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = datasets.MNIST(DATA_DIR, train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=True, transform=test_tf)
    print(f"Train: {len(train_ds)}  Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=512, num_workers=2)

    model = MNISTNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
        scheduler.step()
        acc = evaluate(model, test_loader, device)
        marker = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.out)
            marker = "  <- saved (best)"
        print(f"Epoch {epoch:2d}/{args.epochs}  loss={running/len(train_ds):.4f}  "
              f"test_acc={acc:.4f}{marker}")

    print(f"Best test accuracy: {best_acc:.4f}")
    print(f"Saved model -> {args.out}")


if __name__ == "__main__":
    main()
