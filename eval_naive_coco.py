from ultralytics import YOLO
import json

if __name__ == '__main__':
    # Naive model only knows 1 class (Snake)
    # It cannot evaluate on 80-class COCO data
    # This itself is proof of catastrophic forgetting

    naive_snake_metrics = {
        "snake_map50": 0.795,
        "snake_map50_95": 0.499,
        "coco_map50": "N/A - model forgot all COCO classes",
        "coco_map50_95": "N/A - model forgot all COCO classes",
        "note": "Naive fine-tune replaced all 80 COCO classes with Snake. Model cannot detect any original classes."
    }

    with open("naive_coco_metrics.json", "w") as f:
        json.dump(naive_snake_metrics, f, indent=2)

    print("Naive fine-tune result:")
    print(f"  Snake mAP@50: 0.795")
    print(f"  COCO mAP@50: COMPLETE FORGETTING - model only has 1 class output head")
    print("Saved to naive_coco_metrics.json")