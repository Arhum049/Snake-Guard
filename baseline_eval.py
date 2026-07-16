from ultralytics import YOLO
import json

if __name__ == '__main__':
    print("Loading pretrained YOLOv8s...")
    model = YOLO("yolov8s.pt")

    print("Running baseline evaluation on COCO valid set...")
    results = model.val(
        data="coco_replay/replay_dataset/data.yaml",
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        split="val"
    )

    metrics = {
        "map50": results.box.map50,
        "map50_95": results.box.map,
    }

    print(f"\nBaseline mAP@50: {metrics['map50']:.4f}")
    print(f"Baseline mAP@50-95: {metrics['map50_95']:.4f}")

    with open("baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved to baseline_metrics.json")