# CNN training: one unchanged architecture for original + 6 DIP methods.
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
from .dataset import FabricDataset
from .dip import METHODS
from .metrics import calculate_metrics
from .model import SimpleCNN

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, criterion, device, optimizer, classes):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, total_count = 0.0, 0
    ys, preds = [], []
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            total_count += len(y)
            ys.extend(y.detach().cpu().tolist())
            preds.extend(logits.argmax(1).detach().cpu().tolist())
    result = calculate_metrics(ys, preds, classes)
    result["loss"] = total_loss / max(total_count, 1)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    set_seed(int(cfg["seed"]))
    classes = cfg["classes"]
    train_ds = FabricDataset("train", args.method, classes, cfg["image_size"])
    val_ds = FabricDataset("val", args.method, classes, cfg["image_size"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                                 weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    target = ROOT / "results" / args.method
    target.mkdir(parents=True, exist_ok=True)
    best_f1, best_loss, bad_epochs = -1.0, float("inf"), 0
    history = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        train = run_epoch(model, train_loader, criterion, device, optimizer, classes)
        val = run_epoch(model, val_loader, criterion, device, None, classes)
        history.append({"epoch": epoch, "train_loss": train["loss"],
                        "train_macro_f1": train["macro_f1"],
                        "val_loss": val["loss"], "val_macro_f1": val["macro_f1"]})
        print(f"{args.method} | epoch {epoch:02d} | "
              f"train F1 {train['macro_f1']:.3f} | val F1 {val['macro_f1']:.3f}")
        improved = (val["macro_f1"] > best_f1 + 1e-8 or
                    (abs(val["macro_f1"] - best_f1) < 1e-8 and val["loss"] < best_loss))
        if improved:
            best_f1, best_loss, bad_epochs = val["macro_f1"], val["loss"], 0
            torch.save(model.state_dict(), target / "best.pt")
            (target / "val_metrics.json").write_text(json.dumps({
                "method": args.method, "best_epoch": epoch, **val,
            }, indent=2))
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"Early stopping after epoch {epoch}")
                break
    with (target / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved best checkpoint and validation metrics to {target}")


if __name__ == "__main__":
    main()
