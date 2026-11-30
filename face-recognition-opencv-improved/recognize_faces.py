#!/usr/bin/env python3
"""Recognize faces in an image using a locally trained LBPH model."""
import argparse
from pathlib import Path
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/face_trained.yml"))
    parser.add_argument("--labels", type=Path, default=Path("models/labels.txt"))
    parser.add_argument("--output", type=Path, default=Path("recognized.jpg"))
    parser.add_argument("--threshold", type=float, default=80.0,
                        help="LBPH distance threshold; smaller is a closer match")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not hasattr(cv2, "face"):
        parser.error("cv2.face unavailable. Install opencv-contrib-python.")
    for file in (args.model, args.labels, args.image):
        if not file.exists():
            parser.error(f"Required file not found: {file}")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Could not read image: {args.image}")
    names = args.labels.read_text(encoding="utf-8").splitlines()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(args.model))
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) /
                                       "haarcascade_frontalface_default.xml"))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5)
    for x, y, w, h in faces:
        label, distance = recognizer.predict(gray[y:y+h, x:x+w])
        name = names[label] if label < len(names) else "Unknown"
        if distance > args.threshold:
            name = "Unknown"
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image, f"{name} ({distance:.1f})", (x, max(20, y-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), image)
    print(f"Detected {len(faces)} face(s); output: {args.output}")
    if args.show:
        cv2.imshow("Face recognition", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
