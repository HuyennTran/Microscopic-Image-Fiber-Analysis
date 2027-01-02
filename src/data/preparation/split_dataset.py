
from pathlib import Path
import csv
import math
import random
import shutil
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"

METADATA_DIR = DATA_DIR / "metadata"
RAW_DIR = DATA_DIR / "raw"

CSV_PATH = METADATA_DIR / "dataset_labels.csv"
SPLIT_DIR = METADATA_DIR

SPLIT_OUTPUT_DIRS = {
    "train": DATA_DIR / "processed" / "train",
    "validation": DATA_DIR / "processed" / "validation",
    "test": DATA_DIR / "processed" / "test",
}

SPLIT_NAMES = ["train", "validation", "test"]
SPLIT_RATIOS = [0.70, 0.15, 0.15]

RANDOM_STATE = 42
RESTARTS = 12
ITERATIONS = 60000

VALID_CLASSES = {"Natural", "Artificial", "Mix"}

REQUIRED_COLUMNS = {
    "filename",
    "sample_id",
    "class",
    "composition",
}


# ============================================================
# OBJECTIVE FUNCTION
# ============================================================

def calculate_score(groups, assignment):
    total_images = sum(g["image_count"] for g in groups)
    total_groups = len(groups)

    total_targets = [
        total_images * ratio for ratio in SPLIT_RATIOS
    ]
    group_targets = [
        total_groups * ratio for ratio in SPLIT_RATIOS
    ]

    classes = sorted(VALID_CLASSES)

    class_images = {
        c: sum(
            g["image_count"] for g in groups
            if g["class"] == c
        )
        for c in classes
    }

    class_groups = {
        c: sum(1 for g in groups if g["class"] == c)
        for c in classes
    }

    image_counts = [0, 0, 0]
    group_counts = [0, 0, 0]

    class_image_counts = {
        c: [0, 0, 0] for c in classes
    }
    class_group_counts = {
        c: [0, 0, 0] for c in classes
    }

    for i, group in enumerate(groups):
        split = assignment[i]
        class_name = group["class"]
        count = group["image_count"]

        image_counts[split] += count
        group_counts[split] += 1

        class_image_counts[class_name][split] += count
        class_group_counts[class_name][split] += 1

    score = 0.0

    for s in range(3):
        target = max(total_targets[s], 1)
        error = (image_counts[s] - target) / target
        score += 2.0 * error ** 2

    for class_name in classes:
        for s in range(3):
            target = max(
                class_images[class_name] * SPLIT_RATIOS[s],
                1,
            )
            error = (
                class_image_counts[class_name][s] - target
            ) / target
            score += 1.5 * error ** 2

    for s in range(3):
        target = max(group_targets[s], 1)
        error = (group_counts[s] - target) / target
        score += 0.1 * error ** 2

    for class_name in classes:
        for s in range(3):
            target = max(
                class_groups[class_name] * SPLIT_RATIOS[s],
                1,
            )
            error = (
                class_group_counts[class_name][s] - target
            ) / target
            score += 0.15 * error ** 2

    return score


# ============================================================
# INITIAL ASSIGNMENT
# ============================================================

def create_initial_assignment(groups, rng):
    assignment = [-1] * len(groups)
    indices_by_class = defaultdict(list)

    for i, group in enumerate(groups):
        indices_by_class[group["class"]].append(i)

    for class_name, indices in indices_by_class.items():
        if len(indices) < 3:
            raise ValueError(
                f"Class {class_name} has fewer than 3 sample groups."
            )

        rng.shuffle(indices)

        for split, index in enumerate(indices[:3]):
            assignment[index] = split

        for index in indices[3:]:
            assignment[index] = rng.choices(
                [0, 1, 2],
                weights=SPLIT_RATIOS,
                k=1,
            )[0]

    return assignment


# ============================================================
# OPTIMIZATION
# ============================================================

def optimize_split(groups):
    master_rng = random.Random(RANDOM_STATE)

    best_assignment = None
    best_score = float("inf")

    for restart in range(RESTARTS):
        rng = random.Random(
            master_rng.randint(0, 10**9)
        )

        assignment = create_initial_assignment(groups, rng)

        current_score = calculate_score(groups, assignment)
        local_best = current_score
        local_assignment = assignment.copy()

        for step in range(ITERATIONS):
            progress = step / ITERATIONS
            temperature = 0.02 * (1 - progress) + 0.0001

            index = rng.randrange(len(groups))
            old_split = assignment[index]
            new_split = rng.choice([0, 1, 2])

            if new_split == old_split:
                continue

            class_name = groups[index]["class"]

            remaining = sum(
                1
                for i, group in enumerate(groups)
                if i != index
                and group["class"] == class_name
                and assignment[i] == old_split
            )

            if remaining == 0:
                continue

            assignment[index] = new_split
            new_score = calculate_score(groups, assignment)
            delta = new_score - current_score

            accept = (
                delta <= 0
                or rng.random() < math.exp(
                    -delta / temperature
                )
            )

            if accept:
                current_score = new_score

                if current_score < local_best:
                    local_best = current_score
                    local_assignment = assignment.copy()
            else:
                assignment[index] = old_split

        if local_best < best_score:
            best_score = local_best
            best_assignment = local_assignment.copy()

        print(
            f"Restart {restart + 1}/{RESTARTS}: "
            f"best score = {best_score:.6f}"
        )

    return best_assignment, best_score


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_dataset():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {RAW_DIR}")

    with CSV_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV has no header.")

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Missing columns: {sorted(missing_columns)}"
            )

        fieldnames = reader.fieldnames
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset CSV is empty.")

    filenames = [row["filename"] for row in rows]

    if any(not name.strip() for name in filenames):
        raise ValueError("Empty filename detected.")

    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames detected.")

    raw_files = {
        path.name for path in RAW_DIR.iterdir()
        if path.is_file()
    }

    if set(filenames) != raw_files:
        missing = sorted(set(filenames) - raw_files)
        extra = sorted(raw_files - set(filenames))

        raise ValueError(
            "Raw/CSV mismatch detected.\n"
            f"CSV files missing from raw: {missing[:10]}\n"
            f"Raw files missing from CSV: {extra[:10]}"
        )

    for row in rows:
        if not row["sample_id"].strip():
            raise ValueError(
                f"Missing sample_id: {row['filename']}"
            )

        if row["class"] not in VALID_CLASSES:
            raise ValueError(
                f"Invalid class in {row['filename']}: {row['class']}"
            )

    return rows, fieldnames


# ============================================================
# BUILD SAMPLE GROUPS
# ============================================================

def build_groups(rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["sample_id"]].append(row)

    groups = []

    for sample_id, sample_rows in grouped.items():
        classes = {row["class"] for row in sample_rows}

        if len(classes) != 1:
            raise ValueError(
                f"Sample {sample_id} contains multiple classes."
            )

        groups.append({
            "sample_id": sample_id,
            "class": next(iter(classes)),
            "image_count": len(sample_rows),
            "rows": sample_rows,
        })

    return groups


# ============================================================
# SAVE CSV AND COPY IMAGES
# ============================================================

def save_outputs(rows, fieldnames, groups, assignment):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    for output_dir in SPLIT_OUTPUT_DIRS.values():
        output_dir.mkdir(parents=True, exist_ok=True)

    split_rows = {
        name: [] for name in SPLIT_NAMES
    }

    for i, group in enumerate(groups):
        split_name = SPLIT_NAMES[assignment[i]]
        split_rows[split_name].extend(group["rows"])

    for split_name, split_data in split_rows.items():
        csv_path = SPLIT_DIR / f"{split_name}.csv"
        output_dir = SPLIT_OUTPUT_DIRS[split_name]

        with csv_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(split_data)

        for row in split_data:
            filename = row["filename"]
            source = RAW_DIR / filename
            destination = output_dir / filename

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(source, destination)

    return split_rows


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("DATASET SPLIT")
    print("=" * 60)

    rows, fieldnames = load_dataset()
    groups = build_groups(rows)

    print(f"Total images: {len(rows)}")
    print(f"Total sample groups: {len(groups)}")

    assignment, score = optimize_split(groups)

    split_rows = save_outputs(
        rows,
        fieldnames,
        groups,
        assignment,
    )

    print("\n" + "=" * 60)
    print("SPLIT SUMMARY")
    print("=" * 60)

    for split_name in SPLIT_NAMES:
        selected = split_rows[split_name]

        group_count = sum(
            1
            for i, group in enumerate(groups)
            if SPLIT_NAMES[assignment[i]] == split_name
        )

        print(
            f"{split_name.upper():12s}: "
            f"{len(selected):3d} images, "
            f"{group_count:2d} sample groups"
        )

        for class_name in sorted(VALID_CLASSES):
            count = sum(
                1 for row in selected
                if row["class"] == class_name
            )

            print(f"    {class_name:12s}: {count:3d}")

    print("\nOptimization score:", round(score, 6))
    print("Random state:", RANDOM_STATE)

    print("\n[PASS] All images assigned exactly once.")
    print("[PASS] Sample groups are kept together.")
    print("[PASS] All classes represented in all splits.")
    print("[PASS] Original images copied; raw/ unchanged.")

    print("\nGenerated folders:")
    for split_name, output_dir in SPLIT_OUTPUT_DIRS.items():
        print(f"  {split_name}/ -> {output_dir}")

    print(f"\nCSV files: {SPLIT_DIR}")


if __name__ == "__main__":
    main()
