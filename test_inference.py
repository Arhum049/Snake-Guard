from ultralytics import YOLO
import cv2
import sys

if __name__ == '__main__':
    model = YOLO("runs/detect/replay_finetune/weights/best.pt")

    # Put your image path here
    image_path = "test_snake.png"  # change this to your image path

    results = model.predict(
        source=image_path,
        device=0,
        conf=0.25,
        save=True,
        save_dir="test_results"
    )

    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            print("Nothing detected")
        else:
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls]
                print(f"Detected: {name} | Confidence: {conf:.2f}")