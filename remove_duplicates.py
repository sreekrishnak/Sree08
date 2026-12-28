import os
import json
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict

SOURCE = Path(r"E:\CNN\ppe.v2i.coco")
DEST = Path(r"E:\CNN\ppe.v2i.coco_clean")

SPLITS = ["train", "valid", "test"]

# Preserve original dataset
if DEST.exists():
    raise FileExistsError(
        f"{DEST} already exists. Rename it or choose another destination."
    )

print("PPE DATASET DUPLICATE REMOVAL")
print("=" * 50)

# Copy original dataset
shutil.copytree(SOURCE, DEST)

# Find images and calculate hashes
hash_groups = defaultdict(list)

for split in SPLITS:

    folder = SOURCE / split

    for image in folder.iterdir():

        if image.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        sha = hashlib.sha256(image.read_bytes()).hexdigest()

        hash_groups[sha].append((split, image.name))

# Preserve test first, then validation, then training
priority = {"test": 0, "valid": 1, "train": 2}

removed = defaultdict(set)

for sha, images in hash_groups.items():

    if len(images) <= 1:
        continue

    images.sort(key=lambda x: (priority[x[0]], x[1]))

    keep = images[0]

    print("\nKEEP:", keep)

    for duplicate in images[1:]:

        split, filename = duplicate

        removed[split].add(filename)

        print("REMOVE:", duplicate)

# Update copied images and COCO annotations
for split in SPLITS:

    folder = DEST / split

    json_path = folder / "_annotations.coco.json"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    removed_names = removed[split]

    removed_ids = {
        image["id"]
        for image in data["images"]
        if Path(image["file_name"]).name in removed_names
    }

    # Remove corresponding annotations
    original_annotations = len(data["annotations"])

    data["annotations"] = [
        ann for ann in data["annotations"]
        if ann["image_id"] not in removed_ids
    ]

    deleted_annotations = (
        original_annotations - len(data["annotations"])
    )

    # Remove duplicate image entries
    data["images"] = [
        image for image in data["images"]
        if image["id"] not in removed_ids
    ]

    # Remove duplicate image files from CLEANED COPY
    for filename in removed_names:

        image_path = folder / filename

        if image_path.exists():
            image_path.unlink()

    # Save updated annotations
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"\n{split.upper()}")
    print("Removed images:", len(removed_names))
    print("Removed annotations:", deleted_annotations)
    print("Remaining images:", len(data["images"]))

print("\n" + "=" * 50)
print("DUPLICATE REMOVAL COMPLETED")
print("Clean dataset:", DEST)
print("Original dataset preserved.")