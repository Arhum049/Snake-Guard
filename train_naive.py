from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8s.pt")

    results = model.train(
        data="Data/data.yaml",
        epochs=30,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        name="naive_finetune",
        pretrained=True,
        freeze=10,
    )

    print("Naive fine-tune complete")