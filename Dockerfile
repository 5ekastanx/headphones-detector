FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_AUTOINSTALL=False

# OpenCV в Linux нужны эти системные библиотеки
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# Слой 1: тяжёлые библиотеки. Меняются редко, кэш работает.
# torch берём из CPU-индекса: без GPU-библиотек образ намного меньше.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Слой 2: код и модель. Меняются чаще.
COPY app ./app
COPY models ./models

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# start-period большой: модель грузится несколько секунд
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

# --host 0.0.0.0: сервер слушает все адреса ВНУТРИ контейнера.
# Порт на твоём компьютере открывается позже, командой docker run -p.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
