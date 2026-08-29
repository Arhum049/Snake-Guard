"""FastAPI app: compare SnakeGuard vs pretrained YOLOv8s."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import inference
from app.inference import PROJECT_ROOT, load_models, models_ready, run_inference

STATIC_DIR = Path(__file__).resolve().parent / "static"
EXAMPLES_DIR = PROJECT_ROOT / "test_image"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class ExampleRequest(BaseModel):
    filename: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="SnakeGuard Comparison API",
    description="Side-by-side inference: SnakeGuard (81 classes) vs YOLOv8s (COCO).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_example_path(name: str) -> Path:
    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (EXAMPLES_DIR / name).resolve()
    try:
        path.relative_to(EXAMPLES_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if path.suffix.lower() not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported image type")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Example image not found")
    return path


@app.api_route("/api/health", methods=["GET", "HEAD"])
def health():
    return {
        "status": "ok" if models_ready() else "loading",
        "device": inference.device,
        "snakeguard_weights": (
            str(inference.snakeguard_weights) if inference.snakeguard_weights else None
        ),
        "models_loaded": models_ready(),
    }


@app.get("/api/examples")
def list_examples():
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(EXAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTS:
            files.append({"filename": path.name})
    return {"examples": files}


@app.get("/api/examples/{name}")
def get_example(name: str):
    path = _safe_example_path(name)
    return FileResponse(path)


@app.post("/api/infer")
async def infer_upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported image type")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    try:
        return run_inference(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/infer/example")
def infer_example(body: ExampleRequest):
    path = _safe_example_path(body.filename)
    try:
        return run_inference(path.read_bytes())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.head("/")
def index_head():
    return Response(status_code=200)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
