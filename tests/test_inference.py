import cv2
import numpy as np

from app.inference import (
    ImageDecodeError,
    decode_image,
    detections_from_result,
    encode_jpeg,
)
from tests.fakes import FakeBox, FakeResult, make_image_bytes


def test_decode_image_shape_is_height_width_channels():
    img = decode_image(make_image_bytes(width=300, height=200))
    assert img.shape == (200, 300, 3)
    assert img.dtype == np.uint8


def test_decode_image_garbage_raises():
    try:
        decode_image(b"this is not an image")
    except ImageDecodeError:
        return
    raise AssertionError("ожидали ImageDecodeError")


def test_decode_image_empty_raises():
    try:
        decode_image(b"")
    except ImageDecodeError:
        return
    raise AssertionError("ожидали ImageDecodeError")


def test_encode_jpeg_roundtrip_keeps_size():
    img = np.zeros((50, 80, 3), dtype=np.uint8)
    data = encode_jpeg(img)
    back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == (50, 80, 3)


def test_detections_from_result_format():
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    result = FakeResult(
        img, [FakeBox((10.04, 20.06, 110, 120), 0.91234)], {0: "headphones"}
    )
    assert detections_from_result(result) == [
        {
            "label": "headphones",
            "confidence": 0.912,
            "box": {"x1": 10.0, "y1": 20.1, "x2": 110.0, "y2": 120.0},
        }
    ]
