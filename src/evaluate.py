# Final evaluation: test ONLY the method selected using validation Macro-F1.
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from .dataset import FabricDataset
from .dip import METHODS
from .metrics import full_report
from .model import SimpleCNN

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    classes = cfg["classes"]
    dataset = FabricDataset("test", args.method, classes, cfg["image_size"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=len(classes)).to(device)
    weights = ROOT / "results" / args.method / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Train this method first: {weights}")
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            ys.extend(y.tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
    report = full_report(ys, preds, classes)
    out_dir = ROOT / "results" / args.method
    (out_dir / "test_metrics.json").write_text(json.dumps(report, indent=2))
    cm = np.array(report["confusion_matrix"])
    np.savetxt(out_dir / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)), classes, rotation=20)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Test confusion matrix: {args.method}")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_dir / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved test report and confusion matrix: {out_dir}")


if __name__ == "__main__":
    main()
