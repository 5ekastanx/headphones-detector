import cv2
import numpy as np

import app.main as main
from tests.fakes import make_image_bytes


def post_image(client, data, **params):
    return client.post(
        "/predict", files={"file": ("a.png", data, "image/png")}, params=params
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "classes": ["headphones"]}


def test_predict_returns_box(client, fake_model):
    r = post_image(client, make_image_bytes(width=300, height=200))
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1
    assert body["image"] == {"width": 300, "height": 200}
    det = body["detections"][0]
    assert det["label"] == "headphones"
    assert det["box"]["x2"] > det["box"]["x1"]
    assert det["box"]["y2"] > det["box"]["y1"]
    # shape = (высота, ширина, каналы)
    assert fake_model.calls[0][0] == (200, 300, 3)


def test_predict_conf_filters_boxes(client):
    r = post_image(client, make_image_bytes(), conf=0.95)
    assert r.status_code == 200
    assert r.json()["count"] == 0


def test_predict_conf_out_of_range_is_422(client):
    r = post_image(client, make_image_bytes(), conf=1.5)
    assert r.status_code == 422


def test_predict_without_file_is_422(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_predict_not_an_image_is_400(client):
    r = post_image(client, b"hello, I am text")
    assert r.status_code == 400


def test_predict_empty_file_is_400(client):
    r = post_image(client, b"")
    assert r.status_code == 400


def test_predict_too_large_is_413(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 100)
    r = post_image(client, make_image_bytes(width=300, height=200))
    assert r.status_code == 413


def test_predict_image_returns_jpeg_with_same_size(client):
    r = client.post(
        "/predict/image",
        files={"file": ("a.png", make_image_bytes(width=300, height=200), "image/png")},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (200, 300, 3)
