"""Поддельная модель для тестов: быстрая, без ultralytics и без весов."""
import cv2
import numpy as np


def make_image_bytes(width=300, height=200, ext=".png") -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


class FakeBox:
    def __init__(self, xyxy, conf, cls=0):
        self.xyxy = np.array([xyxy], dtype=float)
        self.conf = np.array([conf], dtype=float)
        self.cls = np.array([cls], dtype=float)


class FakeResult:
    def __init__(self, img, boxes, names):
        self.orig_img = img
        self.boxes = boxes
        self.names = names

    def plot(self):
        out = self.orig_img.copy()
        for b in self.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        return out


class FakeModel:
    """Всегда находит одну рамку с уверенностью 0.9. Порог conf работает."""

    names = {0: "headphones"}

    def __init__(self):
        self.calls = []

    def __call__(self, img, conf=0.25, verbose=False):
        self.calls.append((img.shape, conf))
        boxes = [FakeBox((10, 20, 110, 120), 0.9)]
        boxes = [b for b in boxes if b.conf[0] >= conf]
        return [FakeResult(img, boxes, self.names)]
