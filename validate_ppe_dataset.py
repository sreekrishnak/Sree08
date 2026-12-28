from pathlib import Path
from collections import Counter

BASE = Path(r"E:\CNN\PPE_COMBINED")

SPLITS = ["train", "val", "test"]

CLASS_NAMES = {
    0: "Helmet",
    1: "Mask",
    2: "Gloves",
    3: "Safety Vest",
    4: "Shoes"
}

total_errors = 0

for split in SPLITS:

    print("\n" + "=" * 50)
    print("CHECKING:", split.upper())
    print("=" * 50)

    image_dir = BASE / "images" / split
    label_dir = BASE / "labels" / split

    images = list(image_dir.iterdir())
    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images if p.is_file()}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    print("Images:", len(image_stems))
    print("Labels:", len(label_stems))
    print("Missing labels:", len(missing_labels))
    print("Orphan labels:", len(orphan_labels))

    errors = 0
    empty_files = 0
    class_counts = Counter()

    for label_file in labels:

        lines = label_file.read_text().splitlines()

        if not lines:
            empty_files += 1
            continue

        for line_number, line in enumerate(lines, 1):

            parts = line.split()

            if len(parts) != 5:
                errors += 1
                print("INVALID FORMAT:", label_file.name)
                continue

            try:
                class_id = int(parts[0])

                cx, cy, bw, bh = map(float, parts[1:])

            except ValueError:
                errors += 1
                print("INVALID VALUES:", label_file.name)
                continue

            if class_id not in CLASS_NAMES:
                errors += 1
                print("INVALID CLASS:", label_file.name)
                continue

            if not all(
                0 <= value <= 1
                for value in [cx, cy, bw, bh]
            ):
                errors += 1
                print("INVALID COORDINATES:", label_file.name)
                continue

            if bw <= 0 or bh <= 0:
                errors += 1
                print("INVALID BOX SIZE:", label_file.name)
                continue

            class_counts[class_id] += 1

    total_errors += errors

    print("\nCLASS DISTRIBUTION:")

    for class_id, name in CLASS_NAMES.items():
        print(name, ":", class_counts[class_id])

    print("\nEmpty label files:", empty_files)
    print("Annotation errors:", errors)

    if not missing_labels and not orphan_labels and errors == 0:
        print("\nSTATUS: PASSED")

    else:
        print("\nSTATUS: NEEDS ATTENTION")

print("\n" + "=" * 50)
print("FINAL VALIDATION")
print("=" * 50)

print("Total annotation errors:", total_errors)

if total_errors == 0:
    print("ANNOTATION VALIDATION COMPLETED")
