"""Прогнать модель по видео и сохранить видео с рамками.

Пример:
    python scripts/detect_video.py --video headphones.mp4 --out result.mp4 --max-frames 300
"""
import argparse

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="YOLO на видео")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="result.mp4")
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-frames", type=int, default=0, help="0 = все кадры")
    args = p.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Не удалось открыть видео: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # размер в VideoWriter: (ширина, высота)
    writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))

    count = 0
    found = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and count >= args.max_frames):
            break
        r = model(frame, conf=args.conf, verbose=False)[0]
        writer.write(r.plot())
        count += 1
        if len(r.boxes) > 0:
            found += 1

    cap.release()
    writer.release()

    if count == 0:
        raise SystemExit("В видео нет кадров")
    percent_found = found / count * 100
    print(f"Кадров: {count}, с находкой: {found} ({percent_found:.2f}%)")
    print(f"Секунд видео обработано: {count / fps:.1f}")


if __name__ == "__main__":
    main()
