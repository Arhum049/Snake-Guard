from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8s.pt")  # start fresh from pretrained, not from naive

    results = model.train(
        data="combined_dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        name="replay_finetune",
        pretrained=True,
        freeze=10,        # freeze first 10 backbone layers for first phase
    )

    print("Replay fine-tune complete")