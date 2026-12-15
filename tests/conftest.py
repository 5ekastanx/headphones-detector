import pytest
from fastapi.testclient import TestClient

import app.main as main
from tests.fakes import FakeModel


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def client(monkeypatch, fake_model):
    # lifespan вызывает load_model(). Подменяем её, и настоящая модель не нужна.
    monkeypatch.setattr(main, "load_model", lambda: fake_model)
    with TestClient(main.app) as c:
        yield c
