import urllib.request
import zipfile
import os

os.makedirs("coco_replay", exist_ok=True)

print("Downloading COCO 2017 val images...")
urllib.request.urlretrieve(
    "http://images.cocodataset.org/zips/val2017.zip",
    "coco_replay/val2017.zip"
)

print("Downloading COCO 2017 val annotations...")
urllib.request.urlretrieve(
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "coco_replay/annotations.zip"
)

print("Extracting...")
with zipfile.ZipFile("coco_replay/val2017.zip", 'r') as z:
    z.extractall("coco_replay")
with zipfile.ZipFile("coco_replay/annotations.zip", 'r') as z:
    z.extractall("coco_replay")

print("Done")