# OpenCV Face Detection & Recognition

A small image-based face detection and recognition project using OpenCV Haar cascades and LBPH.

## Features
- Detect faces in an image and save an annotated result.
- Train an LBPH recognizer from a folder-per-person dataset.
- Recognize faces from an image with a configurable distance threshold.
- Uses OpenCV's bundled Haar cascade (no external cascade XML required).
- CLI scripts, error handling, and Git-friendly project structure.

> Recognition is approximate and sensitive to lighting, pose, image quality, and training data. Use only images you have permission to process. This is not suitable for high-stakes identity decisions.

## Setup

Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Face detection

```bash
python detect_faces.py path/to/image.jpg --output results/detected.jpg
```

Add `--show` to open a preview window.

## Dataset layout and training

Place training images into one folder per identity:

```text
Faces/
└── train/
    ├── person_a/
    │   ├── image1.jpg
    │   └── image2.jpg
    └── person_b/
        └── image1.jpg
```

Use multiple varied, consented images per person for more robust results.

```bash
python train_recognizer.py
```

Training creates `models/face_trained.yml` and `models/labels.txt`. These generated files are ignored by Git.

## Recognition

```bash
python recognize_faces.py path/to/image.jpg --output results/recognized.jpg
```

The default distance threshold is 80. Lower LBPH distances generally mean a closer match; tune `--threshold` using your own validation images.

## Project structure

```text
.
├── detect_faces.py
├── train_recognizer.py
├── recognize_faces.py
├── requirements.txt
├── README.md
├── .gitignore
├── Faces/train/       # local dataset; not committed
└── models/            # generated model and labels; not committed
```

## Git

```bash
git init
git add .
git commit -m "Improve OpenCV face detection and recognition project"
```
