
import json
import shutil
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

print("=" * 65)
print("          PPE FIVE DATASET COMBINATION")
print("=" * 65)

# ==========================================================
# 1. SOURCE DATASETS
# ==========================================================

DATASETS = [
    Path(r"E:\CNN\ppe.v2i.coco_clean"),
    Path(r"E:\CNN\PPE.v9-v5.coco"),
    Path(r"E:\CNN\ppe_dataset-Folder- ppe_dataset_2- Job 2.coco"),
    Path(r"E:\CNN\ppe_dataset-Uploaded on 12-08-26 at 3-47 pm- Job 2.coco"),
    Path(r"E:\CNN\ppe_v2_temp")
]

OUTPUT = Path(r"E:\CNN\PPE_COMBINED")

SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test"
}

# ==========================================================
# 2. FINAL FIVE CLASSES
# ==========================================================

CLASS_MAP = {
    "helmet": 0,
    "safety-helmet": 0,

    "mask": 1,

    "glove": 2,
    "gloves": 2,

    "vest": 3,
    "safety-vest": 3,

    "boots": 4,
    "boot": 4,
    "shoe": 4,
    "shoes": 4
}

CLASS_NAMES = [
    "Helmet",
    "Mask",
    "Gloves",
    "Safety Vest",
    "Shoes"
]

# ==========================================================
# 3. CHECK SOURCE DATASETS
# ==========================================================

for dataset in DATASETS:
    if not dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset}"
        )

# ==========================================================
# 4. OUTPUT FOLDER CHECK
# ==========================================================

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(
        "\nERROR: PPE_COMBINED already contains files.\n"
        "Rename or back up the existing folder before running again."
    )

for split in ["train", "val", "test"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# ==========================================================
# 5. IMAGE HASH FUNCTION
# ==========================================================

def get_hash(image_path):

    sha = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


# ==========================================================
# 6. READ COCO DATASETS
# ==========================================================

records = []

dataset_reports = defaultdict(Counter)

print("\nREADING ALL FIVE DATASETS...\n")

for dataset in DATASETS:

    print("\n" + "=" * 55)
    print("DATASET:", dataset.name)
    print("=" * 55)

    for source_split, output_split in SPLITS.items():

        split_folder = dataset / source_split

        json_path = (
            split_folder / "_annotations.coco.json"
        )

        if not json_path.exists():

            print("ANNOTATION FILE MISSING:", json_path)
            continue

        with open(
            json_path, "r", encoding="utf-8"
        ) as file:

            coco = json.load(file)

        categories = {
            category["id"]: category["name"].strip().lower()
            for category in coco.get("categories", [])
        }

        image_map = {
            image["id"]: image
            for image in coco.get("images", [])
        }

        annotation_map = defaultdict(list)

        for annotation in coco.get("annotations", []):

            annotation_map[
                annotation["image_id"]
            ].append(annotation)

        print(
            f"\n{source_split.upper()} | "
            f"Images: {len(image_map)} | "
            f"Annotations: {len(coco.get('annotations', []))}"
        )

        for image_id, image_info in image_map.items():

            filename = image_info["file_name"]

            image_path = split_folder / filename

            if not image_path.is_file():

                image_path = (
                    split_folder / Path(filename).name
                )

            if not image_path.is_file():

                dataset_reports[dataset.name]["missing"] += 1

                continue

            width = image_info.get("width", 0)
            height = image_info.get("height", 0)

            if width <= 0 or height <= 0:

                dataset_reports[dataset.name]["invalid_size"] += 1

                continue

            yolo_annotations = []

            for annotation in annotation_map[image_id]:

                category_name = categories.get(
                    annotation["category_id"], ""
                )

                if category_name not in CLASS_MAP:

                    dataset_reports[dataset.name][
                        "unwanted_annotations"
                    ] += 1

                    continue

                class_id = CLASS_MAP[category_name]

                bbox = annotation.get("bbox", [])

                if len(bbox) != 4:
                    continue

                x, y, w, h = map(float, bbox)

                if w <= 0 or h <= 0:
                    continue

                # COCO bounding box clipping

                x1 = max(0.0, x)
                y1 = max(0.0, y)

                x2 = min(float(width), x + w)
                y2 = min(float(height), y + h)

                if x2 <= x1 or y2 <= y1:
                    continue

                # YOLO normalized coordinates

                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height

                box_width = (x2 - x1) / width
                box_height = (y2 - y1) / height

                yolo_annotations.append(
                    (
                        class_id,
                        center_x,
                        center_y,
                        box_width,
                        box_height
                    )
                )

            # Exclude images without target PPE objects

            if not yolo_annotations:

                dataset_reports[dataset.name]["no_target"] += 1

                continue

            image_hash = get_hash(image_path)

            records.append({

                "dataset": dataset.name,

                "split": output_split,

                "path": image_path,

                "filename": Path(filename).name,

                "hash": image_hash,

                "annotations": yolo_annotations

            })

            dataset_reports[dataset.name]["eligible_images"] += 1

            for annotation in yolo_annotations:

                dataset_reports[dataset.name][
                    CLASS_NAMES[annotation[0]]
                ] += 1


# ==========================================================
# 7. DUPLICATE DETECTION
# ==========================================================

print("\n" + "=" * 65)
print("CHECKING DUPLICATE IMAGES")
print("=" * 65)

groups = defaultdict(list)

for record in records:

    groups[record["hash"]].append(record)

unique_records = []

duplicate_count = 0

priority = {
    "test": 0,
    "val": 1,
    "train": 2
}

for image_hash, group in groups.items():

    if len(group) > 1:

        duplicate_count += len(group) - 1

    # Select the highest-priority split.

    selected_split = min(
        (record["split"] for record in group),
        key=lambda x: priority[x]
    )

    candidates = [
        record
        for record in group
        if record["split"] == selected_split
    ]

    # Select one annotation source.
    # Prefer the source containing more target annotations.

    best_record = max(
        candidates,
        key=lambda record: len(record["annotations"])
    )

    unique_records.append(best_record)

print("Eligible records:", len(records))

print("Duplicate copies removed:", duplicate_count)

print("Unique images:", len(unique_records))


# ==========================================================
# 8. CREATE OUTPUT IMAGES AND YOLO LABELS
# ==========================================================

print("\n" + "=" * 65)
print("CREATING YOLO DATASET")
print("=" * 65)

final_counts = Counter()

class_counts = Counter()

used_names = set()

for index, record in enumerate(unique_records):

    split = record["split"]

    image_path = record["path"]

    new_name = (
        record["hash"][:16] + "_" + record["filename"]
    )

    key = (split, new_name.lower())

    if key in used_names:

        new_name = (
            record["hash"] + "_" + record["filename"]
        )

    used_names.add((split, new_name.lower()))

    destination_image = (
        OUTPUT / "images" / split / new_name
    )

    destination_label = (
        OUTPUT / "labels" / split /
        (Path(new_name).stem + ".txt")
    )

    shutil.copy2(
        image_path,
        destination_image
    )

    with open(
        destination_label, "w", encoding="utf-8"
    ) as file:

        for annotation in record["annotations"]:

            class_id, cx, cy, bw, bh = annotation

            file.write(
                f"{class_id} "
                f"{cx:.8f} "
                f"{cy:.8f} "
                f"{bw:.8f} "
                f"{bh:.8f}\n"
            )

            class_counts[
                CLASS_NAMES[class_id]
            ] += 1

    final_counts[split] += 1

    if (index + 1) % 500 == 0:

        print(
            "Processed images:",
            index + 1
        )


# ==========================================================
# 9. CREATE DATA.YAML
# ==========================================================

yaml_content = """path: E:/CNN/PPE_COMBINED

train: images/train
val: images/val
test: images/test

nc: 5

names:
  0: Helmet
  1: Mask
  2: Gloves
  3: Safety Vest
  4: Shoes
"""

with open(
    OUTPUT / "data.yaml",
    "w",
    encoding="utf-8"
) as file:

    file.write(yaml_content)


# ==========================================================
# 10. FINAL REPORT
# ==========================================================

print("\n" + "=" * 65)

print("             FINAL PPE DATASET REPORT")

print("=" * 65)

print("\nIMAGE COUNTS")

for split in ["train", "val", "test"]:

    print(
        f"{split.upper():10}: "
        f"{final_counts[split]}"
    )

print(
    "\nTOTAL UNIQUE IMAGES:",
    sum(final_counts.values())
)

print("\nCLASS ANNOTATION COUNTS")

for class_name in CLASS_NAMES:

    print(
        f"{class_name:15}: "
        f"{class_counts[class_name]}"
    )

print(
    "\nDUPLICATE COPIES REMOVED:",
    duplicate_count
)

print("\nDATASET LOCATION:")

print(OUTPUT)

print("\nYAML FILE:")

print(OUTPUT / "data.yaml")

print("\n" + "=" * 65)

print("PPE DATASET COMBINATION COMPLETED!")

print("=" * 65)