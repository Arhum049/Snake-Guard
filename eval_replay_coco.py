from ultralytics import YOLO
import json

if __name__ == '__main__':
    model = YOLO("runs/detect/replay_finetune/weights/best.pt")

    print("Evaluating replay model on COCO val set...")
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

    print(f"\nReplay model COCO mAP@50: {metrics['map50']:.4f}")
    print(f"Replay model COCO mAP@50-95: {metrics['map50_95']:.4f}")

    with open("replay_coco_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved to replay_coco_metrics.json")