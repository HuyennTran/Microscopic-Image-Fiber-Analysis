# Dataset indexing: map fabric sample folders to image paths and labels.
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main():
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    rows = []
    for label in cfg["classes"]:
        class_dir = ROOT / "data/raw" / label
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            # All photos of ONE physical fabric sample must share sample_id.
            sample_id = f"{label}/{sample_dir.name}"
            for photo in sorted(sample_dir.rglob("*")):
                if photo.is_file() and photo.suffix.lower() in EXTENSIONS:
                    rows.append({
                        "path": photo.relative_to(ROOT).as_posix(),
                        "label": label,
                        "sample_id": sample_id,
                    })
    if not rows:
        raise SystemExit("No images found. See data/README.md for the folder convention.")
    out = ROOT / "data/metadata.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Indexed {len(rows)} photos from {len(set(r['sample_id'] for r in rows))} samples -> {out}")


if __name__ == "__main__":
    main()
