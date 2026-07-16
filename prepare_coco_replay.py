import json
import os
import shutil
import random
from pathlib import Path

# Paths
COCO_IMAGES = "coco_replay/val2017"
COCO_ANN = "coco_replay/annotations/instances_val2017.json"
OUTPUT_DIR = "coco_replay/replay_dataset"
SAMPLE_SIZE = 2000

random.seed(42)

print("Loading COCO annotations...")
with open(COCO_ANN) as f:
    coco = json.load(f)

# Build lookup maps
img_id_to_info = {img["id"]: img for img in coco["images"]}
img_id_to_anns = {}
for ann in coco["annotations"]:
    img_id = ann["image_id"]
    if img_id not in img_id_to_anns:
        img_id_to_anns[img_id] = []
    img_id_to_anns[img_id].append(ann)

# Only keep images that have annotations
annotated_ids = list(img_id_to_anns.keys())
sampled_ids = random.sample(annotated_ids, min(SAMPLE_SIZE, len(annotated_ids)))
print(f"Sampled {len(sampled_ids)} images from COCO")

# Create output dirs
out_images = Path(OUTPUT_DIR) / "images"
out_labels = Path(OUTPUT_DIR) / "labels"
out_images.mkdir(parents=True, exist_ok=True)
out_labels.mkdir(parents=True, exist_ok=True)

# COCO category id to sequential index (0-based for YOLO)
cat_ids = sorted([c["id"] for c in coco["categories"]])
cat_id_to_idx = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}

converted = 0
skipped = 0

for img_id in sampled_ids:
    img_info = img_id_to_info[img_id]
    file_name = img_info["file_name"]
    width = img_info["width"]
    height = img_info["height"]

    src_path = os.path.join(COCO_IMAGES, file_name)
    if not os.path.exists(src_path):
        skipped += 1
        continue

    anns = img_id_to_anns.get(img_id, [])
    if not anns:
        skipped += 1
        continue

    # Convert annotations to YOLO format
    yolo_lines = []
    for ann in anns:
        if ann.get("iscrowd", 0) == 1:
            continue
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2) / width
        cy = (y + h / 2) / height
        nw = w / width
        nh = h / height
        cls_idx = cat_id_to_idx[ann["category_id"]]
        yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    if not yolo_lines:
        skipped += 1
        continue

    # Copy image
    shutil.copy(src_path, out_images / file_name)

    # Write label
    label_name = Path(file_name).stem + ".txt"
    with open(out_labels / label_name, "w") as f:
        f.write("\n".join(yolo_lines))

    converted += 1

print(f"Converted: {converted} images")
print(f"Skipped: {skipped} images")

# Save category names for reference
cat_names = [c["name"] for c in sorted(coco["categories"], key=lambda x: x["id"])]
with open(f"{OUTPUT_DIR}/coco_classes.txt", "w") as f:
    f.write("\n".join(cat_names))

print(f"COCO classes saved to {OUTPUT_DIR}/coco_classes.txt")
print("Done")