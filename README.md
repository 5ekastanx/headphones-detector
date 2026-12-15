# Headphones detector

Модель YOLOv8n, дообученная находить наушники на картинке. Обёрнута в API (FastAPI) и в Docker.

Это учебный проект. Ниже честные цифры, включая слабые места.

## Что внутри

- Модель `models/best.pt`: YOLOv8n, дообучена на 40 картинках, один класс `headphones`.
- API на FastAPI: `/health`, `/predict` (JSON), `/predict/image` (картинка с рамками).
- Тесты (pytest) с поддельной моделью: быстрые, без весов и без ultralytics.
- Dockerfile (CPU) и GitHub Actions для тестов.
- Скрипты `scripts/train.py` и `scripts/detect_video.py`.

## Результаты

| Проверка | Результат |
|---|---|
| Валидация (8 картинок, 8 объектов) | precision 0.992, recall 1.0, mAP50 1.0, mAP50-95 0.797 |
| 6 новых картинок с наушниками | найдено 5, уверенность 0.39 – 0.84 |
| Розовые наушники | уверенность 0.19, ниже порога 0.25, рамка скрыта |
| 2 новые картинки без наушников | 1 без рамки, 1 с ложной рамкой (0.41) на чёрной пустой области |
| Видео 15 с, 25 fps (первые 300 кадров) | наушники найдены на 1 кадре из 300 (0.33%) |

В валидации всего 8 картинок. Такая цифра не доказывает, что модель хороша. Тест на новых картинках и видео показывает реальную картину.

## Выводы и ограничения

Модель хорошо находит наушники, особенно чёрные. Я думаю, это потому что больше половины из 40 обучающих картинок были с чёрными наушниками (точно не считал). Возможно, из-за этого модель один раз ошиблась: приняла пустое чёрное место за наушники.


## Быстрый старт (локально, Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Открой http://localhost:8000/docs и попробуй `/predict` прямо в браузере.

Или через командную строку:

```powershell
curl.exe -X POST "http://localhost:8000/predict?conf=0.25" -F "file=@my_photo.jpg"
curl.exe -X POST "http://localhost:8000/predict/image" -F "file=@my_photo.jpg" -o result.jpg
```

## Тесты

```powershell
pytest -q
```

Тесты подменяют модель на поддельную (`tests/fakes.py`). Они проверяют код API: форматы ответов, ошибки, порог `conf`.

## Docker

```powershell
docker build -t headphones-detector .
docker run --rm -p 8000:8000 headphones-detector
```

Потом открой http://localhost:8000/docs. Образ большой, потому что внутри PyTorch (версия для CPU).

Первая сборка долгая: у меня около 20 минут. Следующие быстрее, потому что слои кэшируются.

## API

| Метод | Путь | Что делает |
|---|---|---|
| GET | `/health` | статус сервиса и список классов |
| POST | `/predict` | принимает картинку, возвращает JSON с рамками |
| POST | `/predict/image` | принимает картинку, возвращает jpg с рамками |

Параметры `/predict` и `/predict/image`: `file` (jpg или png, до 10 МБ) и `conf` (порог уверенности, от 0 до 1, по умолчанию 0.25).

Ошибки: `400` (файл не картинка или пустой), `413` (файл больше 10 МБ), `422` (неверные параметры).

Пример ответа `/predict`:

```json
{
  "count": 1,
  "image": {"width": 1080, "height": 831},
  "detections": [
    {"label": "headphones", "confidence": 0.84,
     "box": {"x1": 120.5, "y1": 80.0, "x2": 640.2, "y2": 700.9}}
  ]
}
```

## Как переобучить

Данные в репозиторий не входят: картинки взяты из интернета, публиковать их нельзя. Формат данных смотри в `data.example.yaml`: папки `images/train`, `images/val`, `labels/train`, `labels/val`, разметка в формате YOLO.

```powershell
python scripts/train.py --data C:/path/to/headphones_data/data.yaml
python scripts/detect_video.py --video my.mp4 --out result.mp4 --max-frames 300
```

## Структура 

```
app/            API и вспомогательные функции
models/         веса модели (best.pt, 6.5 МБ)
scripts/        обучение и видео
tests/          тесты
Dockerfile
requirements.txt
```

## Примечания

- Проект использует Ultralytics (лицензия AGPL-3.0). Прочитай условия, если планируешь коммерческое использование.
- Датасет и личные скриншоты не публикуются.
