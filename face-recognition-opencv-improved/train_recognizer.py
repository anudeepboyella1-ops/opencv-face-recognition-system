#!/usr/bin/env python3
"""Train an LBPH face recognizer from Faces/train/<person>/* image folders."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Faces/train"))
    parser.add_argument("--model", type=Path, default=Path("models/face_trained.yml"))
    parser.add_argument("--labels", type=Path, default=Path("models/labels.txt"))
    args = parser.parse_args()

    if not hasattr(cv2, "face"):
        parser.error("cv2.face unavailable. Install opencv-contrib-python (not opencv-python).")
    if not args.dataset.is_dir():
        parser.error(f"Dataset folder not found: {args.dataset}")

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    samples, labels, names = [], [], []
    for person_dir in sorted(p for p in args.dataset.iterdir() if p.is_dir()):
        label = len(names)
        names.append(person_dir.name)
        for path in sorted(person_dir.glob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable image: {path}")
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = cascade.detectMultiScale(gray, 1.1, 5)
            if len(detected) == 0:
                print(f"No face detected; skipped: {path}")
                continue
            # Use largest detected face per image.
            x, y, w, h = max(detected, key=lambda r: r[2] * r[3])
            samples.append(gray[y:y+h, x:x+w])
            labels.append(label)
    if not samples:
        parser.error("No faces found in dataset images.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(samples, np.asarray(labels, dtype=np.int32))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    recognizer.save(str(args.model))
    args.labels.write_text("\\n".join(names) + "\\n", encoding="utf-8")
    print(f"Trained on {len(samples)} image(s), {len(names)} identity folder(s).")
    print(f"Model: {args.model} | labels: {args.labels}")


if __name__ == "__main__":
    main()
