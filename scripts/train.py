"""Дообучение YOLOv8n на своём наборе (один или несколько классов).

Пример:
    python scripts/train.py --data C:/path/to/headphones_data/data.yaml
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Дообучение YOLOv8n")
    p.add_argument("--data", required=True, help="путь к data.yaml")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", default="headphones")
    args = p.parse_args()

    model = YOLO("yolov8n.pt")  # готовые веса, как в transfer learning
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
    )


# Эта проверка нужна на Windows. Без неё обучение может упасть.
if __name__ == "__main__":
    main()
