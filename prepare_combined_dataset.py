import os
import shutil
import random
from pathlib import Path

random.seed(42)

# Paths
SNAKE_TRAIN_IMAGES = "Data/train/images"
SNAKE_TRAIN_LABELS = "Data/train/labels"
SNAKE_VALID_IMAGES = "Data/valid/images"
SNAKE_VALID_LABELS = "Data/valid/labels"
COCO_IMAGES = "coco_replay/replay_dataset/images"
COCO_LABELS = "coco_replay/replay_dataset/labels"

OUTPUT_DIR = "combined_dataset"
SNAKE_CLASS_IDX = 80  # appended after 80 COCO classes (0-79)

def copy_and_remap(src_images, src_labels, dst_images, dst_labels, remap_class=None, prefix=""):
    Path(dst_images).mkdir(parents=True, exist_ok=True)
    Path(dst_labels).mkdir(parents=True, exist_ok=True)

    image_files = list(Path(src_images).glob("*"))
    count = 0

    for img_path in image_files:
        stem = img_path.stem
        label_path = Path(src_labels) / (stem + ".txt")

        if not label_path.exists():
            continue

        # Copy image with prefix to avoid filename collisions
        new_img_name = prefix + img_path.name
        shutil.copy(img_path, Path(dst_images) / new_img_name)

        # Read and remap labels if needed
        with open(label_path) as f:
            lines = f.read().strip().splitlines()

        new_lines = []
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            if remap_class is not None:
                parts[0] = str(remap_class)
            new_lines.append(" ".join(parts))

        new_label_name = prefix + stem + ".txt"
        with open(Path(dst_labels) / new_label_name, "w") as f:
            f.write("\n".join(new_lines))

        count += 1

    return count

print("Copying COCO replay images (train)...")
coco_count = copy_and_remap(
    COCO_IMAGES, COCO_LABELS,
    f"{OUTPUT_DIR}/train/images", f"{OUTPUT_DIR}/train/labels",
    remap_class=None,  # keep original COCO class indices
    prefix="coco_"
)
print(f"  COCO: {coco_count} images")

print("Copying Snake train images...")
snake_train_count = copy_and_remap(
    SNAKE_TRAIN_IMAGES, SNAKE_TRAIN_LABELS,
    f"{OUTPUT_DIR}/train/images", f"{OUTPUT_DIR}/train/labels",
    remap_class=SNAKE_CLASS_IDX,
    prefix="snake_"
)
print(f"  Snake train: {snake_train_count} images")

print("Copying Snake valid images...")
snake_valid_count = copy_and_remap(
    SNAKE_VALID_IMAGES, SNAKE_VALID_LABELS,
    f"{OUTPUT_DIR}/valid/images", f"{OUTPUT_DIR}/valid/labels",
    remap_class=SNAKE_CLASS_IDX,
    prefix="snake_"
)
print(f"  Snake valid: {snake_valid_count} images")

# Load COCO class names
with open("coco_replay/replay_dataset/coco_classes.txt") as f:
    coco_classes = f.read().strip().splitlines()

# All class names: 80 COCO + snake
all_classes = coco_classes + ["Snake"] 
# Write data.yaml
yaml_content = f"""train: ../combined_dataset/train/images
val: ../combined_dataset/valid/images

nc: {len(all_classes)}
names: {all_classes}
"""

with open(f"{OUTPUT_DIR}/data.yaml", "w") as f:
    f.write(yaml_content)

print(f"\nCombined dataset ready at {OUTPUT_DIR}/")
print(f"Total train images: {coco_count + snake_train_count}")
print(f"Total valid images: {snake_valid_count}")
print(f"Total classes: {len(all_classes)} (80 COCO + 1 Snake)")
print("data.yaml written")