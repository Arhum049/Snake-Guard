with open("coco_replay/replay_dataset/coco_classes.txt") as f:
    names = f.read().strip().splitlines()

yaml = f"""path: coco_replay/replay_dataset
train: images
val: images

nc: {len(names)}
names: {names}
"""

with open("coco_replay/replay_dataset/data.yaml", "w") as f:
    f.write(yaml)

print("data.yaml written")