# Visual inspection: save original + 6 DIP versions of one sample photo.
import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from .dip import METHODS, apply_dip

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="Path to an image (absolute or relative to repo)")
    args = p.parse_args()
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(image_path)
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    fig, axes = plt.subplots(1, len(METHODS), figsize=(17, 3.2))
    for ax, method in zip(axes, METHODS):
        ax.imshow(apply_dip(image, method), cmap="gray", vmin=0, vmax=255)
        ax.set_title(method)
        ax.axis("off")
    fig.tight_layout()
    out = ROOT / "results" / "dip_preview.png"
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved DIP comparison: {out}")


if __name__ == "__main__":
    main()
