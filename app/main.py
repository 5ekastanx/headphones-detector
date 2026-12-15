import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.inference import (
    ImageDecodeError,
    decode_image,
    detections_from_result,
    encode_jpeg,
)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best.pt"))
MAX_BYTES = 10 * 1024 * 1024  # 10 МБ


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    label: str
    confidence: float
    box: Box


class ImageSize(BaseModel):
    width: int
    height: int


class PredictResponse(BaseModel):
    count: int
    image: ImageSize
    detections: list[Detection]


class HealthResponse(BaseModel):
    status: str
    classes: list[str]


def load_model():
    # ultralytics импортируем здесь, а не вверху файла.
    # Тогда тесты работают без него: они подменяют эту функцию.
    from ultralytics import YOLO

    return YOLO(str(MODEL_PATH))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    app.state.lock = threading.Lock()
    yield


app = FastAPI(
    title="Headphones detector",
    description="YOLOv8n, дообученная находить наушники на картинке.",
    version="0.1.0",
    lifespan=lifespan,
)


def run_model(file: UploadFile, conf: float):
    """Прочитать файл, проверить, прогнать через модель."""
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Файл больше 10 МБ")
    try:
        img = decode_image(data)
    except ImageDecodeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # Один запрос к модели за раз. Так безопаснее при нескольких запросах сразу.
    with app.state.lock:
        result = app.state.model(img, conf=conf, verbose=False)[0]
    return img, result


# Эндпоинты написаны через def, а не async def.
# Модель считает на CPU и блокирует поток. FastAPI запускает такие функции
# в отдельных потоках, и сервер не замирает.


@app.get("/health", response_model=HealthResponse)
def health():
    names = app.state.model.names
    return {"status": "ok", "classes": [names[i] for i in sorted(names)]}


@app.post("/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
):
    img, result = run_model(file, conf)
    detections = detections_from_result(result)
    height, width = img.shape[:2]
    return {
        "count": len(detections),
        "image": {"width": width, "height": height},
        "detections": detections,
    }


@app.post("/predict/image")
def predict_image(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
):
    _, result = run_model(file, conf)
    return Response(content=encode_jpeg(result.plot()), media_type="image/jpeg")
