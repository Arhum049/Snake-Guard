# SnakeGuard 🐍

**Continual Learning Snake Detection with Zone-Based Alert System**

Fine-tuned YOLOv8s to detect snakes using a replay-based continual learning strategy, preventing catastrophic forgetting of the original 80 COCO classes.

> Demo API and comparison UI are ready. Zone alerts, live video, and React remain on the roadmap.

---

## The Problem This Solves

Snake encounters are a genuine public safety issue, especially in rural India, farms, zoos, and forest department monitoring zones. Existing object detection models (trained on COCO) don't detect snakes at all — snake is completely absent from COCO's 80 classes.

Naively fine-tuning a pretrained model on snake data causes **catastrophic forgetting** — the model learns snakes but forgets everything else. SnakeGuard solves this with an experience replay strategy.

---

## Results

| Training Run | COCO mAP@50 | Snake mAP@50 |
|---|---|---|
| Baseline (pretrained YOLOv8s) | 0.6112 | 0.00 |
| Naive fine-tune (snake only) | Complete forgetting | 0.795 |
| Replay fine-tune (snake + COCO) | **0.8443** | **0.805** |

The replay model learns snake detection while **fully retaining** knowledge of the original 80 COCO classes.

---

## What is Catastrophic Forgetting?

When you fine-tune a pretrained neural network on new data only, the weights shift entirely toward the new task and the model forgets what it previously learned. In our naive fine-tune run, the model went from detecting 80 COCO classes to only knowing 1 class (Snake) — it literally crashed when evaluated on COCO data because its output head no longer had COCO class indices.

## What is Replay?

Replay fixes catastrophic forgetting by mixing old training examples into every new training batch. During fine-tuning on snake images, we simultaneously show the model 2000 sampled COCO images. The model keeps seeing cars, people, dogs etc. so it never forgets them while learning the new snake class.

---

## Tech Stack

- **Model:** YOLOv8s (Ultralytics)
- **Framework:** PyTorch + CUDA 11.8
- **Data:** Roboflow snake detection dataset + COCO 2017 val subset
- **Backend:** FastAPI (image upload + example inference)
- **Frontend:** Static comparison UI served by FastAPI
- **Zone Logic:** Shapely polygon intersection (planned)
- **Deployment:** Docker Compose

---

## Dataset

- **Snake data:** 5933 training images, single class, sourced from Roboflow Universe (CC BY 4.0)
- **COCO replay buffer:** 2000 images sampled from COCO 2017 val set, covering all 80 classes
- **Combined training set:** 7933 images, 81 classes (Snake as class index 80)

Snake images are not included in this repo due to size. Download from [Roboflow](https://universe.roboflow.com/project-rh1jo/snake-detection/dataset/2).

COCO val2017 images available at [cocodataset.org](https://cocodataset.org).

---

## Project Structure

```
Snake-Guard/
├── app/
│   ├── main.py                           # FastAPI routes
│   ├── inference.py                      # SnakeGuard + YOLOv8s inference
│   └── static/                           # Comparison UI
├── models/                               # Place best.pt here (or auto-download)
├── test_image/                           # Example images for the UI
├── Data/
│   └── data.yaml                         # Snake dataset config
├── coco_replay/
│   └── replay_dataset/
│       ├── data.yaml                     # COCO replay config
│       └── coco_classes.txt              # 80 COCO class names
├── combined_dataset/
│   └── data.yaml                         # 81-class combined config
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── baseline_eval.py                      # Evaluate pretrained model before fine-tuning
├── prepare_coco_replay.py                # Convert COCO annotations to YOLOv8 format
├── prepare_combined_dataset.py           # Merge snake + COCO into one training set
├── train_naive.py                        # Run 1: naive fine-tune (shows forgetting)
├── train_replay.py                       # Run 2: replay fine-tune (the solution)
├── eval_naive_coco.py                    # Evaluate naive model on COCO
├── eval_replay_coco.py                   # Evaluate replay model on COCO
├── baseline_metrics.json                 # Baseline mAP scores
├── naive_coco_metrics.json               # Naive fine-tune results
├── replay_coco_metrics.json              # Replay fine-tune results
└── test_inference.py                     # Quick inference test on any image
```

---

## Setup & Reproduction

**Requirements:** Python 3.11, CUDA-capable GPU

```bash
git clone https://github.com/Arhum049/Snake-Guard.git
cd Snake-Guard

python -m venv venv_snake
venv_snake\Scripts\activate  # Windows
# source venv_snake/bin/activate  # Linux/Mac

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

**Reproduce the experiment:**

```bash
# Step 1 - Download COCO val set
python download_coco.py

# Step 2 - Prepare COCO replay buffer
python prepare_coco_replay.py

# Step 3 - Merge datasets
python prepare_combined_dataset.py

# Step 4 - Baseline evaluation
python baseline_eval.py

# Step 5 - Naive fine-tune (demonstrates catastrophic forgetting)
python train_naive.py

# Step 6 - Replay fine-tune (the solution)
python train_replay.py

# Step 7 - Evaluate replay model on COCO
python eval_replay_coco.py
```

---

## Demo API & UI

Compare **SnakeGuard** (81 classes: COCO + Snake) with pretrained **YOLOv8s** (80 COCO classes, no snake) on the same image.

Both models always run. If SnakeGuard finds a snake, the UI highlights that YOLOv8s cannot box it. If not, both annotated images are still shown so you can compare COCO-class detections.

**Weights:** copy `best.pt` into `models/best.pt`, or leave it empty and the app downloads [`best_fixed.pt`](https://huggingface.co/Arhum049/snakeguard-yolov8s) on first start. Pretrained `yolov8s.pt` is downloaded by Ultralytics.

**Example images:** drop files into `test_image/` (`.jpg`, `.png`, `.webp`). They appear in the UI gallery.

**Local:**

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). CUDA is used automatically if PyTorch sees a GPU; set `DEVICE=cpu` to force CPU.

**Docker:**

```bash
docker compose up --build
```

Then open [http://localhost:8000](http://localhost:8000). Compose mounts `./models` and `./test_image`, and runs on CPU. First start needs network to pull weights if `models/best.pt` is missing.

**API:**

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Comparison UI |
| `GET` | `/api/health` | Device and model status |
| `GET` | `/api/examples` | List `test_image/` files |
| `GET` | `/api/examples/{name}` | Serve an example original |
| `POST` | `/api/infer` | Multipart image upload |
| `POST` | `/api/infer/example` | `{ "filename": "..." }` from `test_image/` |

---

## Model Weights

Download the trained replay model: **[HuggingFace — Arhum049/snakeguard-yolov8s](https://huggingface.co/Arhum049/snakeguard-yolov8s)**

Place weights at `models/best.pt` (preferred for the demo API) or `runs/detect/replay_finetune/weights/best.pt` for `test_inference.py`. If neither is present, the API downloads `best_fixed.pt` from HuggingFace into `models/best.pt`.

---

## Continual Learning Strategy

- Started from pretrained YOLOv8s weights (ImageNet + COCO)
- Froze first 10 backbone layers for stability during early training
- Mixed snake images with COCO replay images in every training batch
- Snake remapped to class index 80, sitting after all 80 COCO classes
- 50 epochs total on combined dataset

---

## Roadmap

- [x] Data pipeline — snake dataset + COCO replay buffer
- [x] Baseline evaluation
- [x] Naive fine-tune (catastrophic forgetting demonstration)
- [x] Replay fine-tune (continual learning solution)
- [x] mAP comparison across all three runs
- [x] FastAPI backend — image inference + SnakeGuard vs YOLOv8s comparison
- [ ] WebSocket streaming endpoint
- [ ] Zone-based alert system using Shapely polygon intersection
- [ ] React frontend — live stream view, zone config view
- [x] Docker Compose for the comparison demo

---

## License

Dataset: CC BY 4.0 (Roboflow). Model weights: MIT.  