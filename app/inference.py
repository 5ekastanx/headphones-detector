"""Чистые функции: байты -> картинка, результат YOLO -> словарь.

Здесь нет FastAPI. Поэтому эти функции легко проверять без сервера и без модели.
"""
import cv2
import numpy as np


class ImageDecodeError(ValueError):
    """Файл не получилось прочитать как картинку."""


def decode_image(data: bytes) -> np.ndarray:
    """Байты файла -> массив BGR, как после cv2.imread."""
    if not data:
        raise ImageDecodeError("Файл пустой")
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("Файл не похож на картинку (нужен jpg или png)")
    return img


def encode_jpeg(img: np.ndarray) -> bytes:
    """Массив BGR -> байты jpg, как cv2.imwrite, но в памяти."""
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("Не удалось закодировать картинку")
    return buf.tobytes()


def detections_from_result(result) -> list[dict]:
    """Результат YOLO -> список словарей, который можно отдать как JSON."""
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
        detections.append(
            {
                "label": result.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )
    return detections
