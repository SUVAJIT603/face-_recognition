from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "lfw_funneled"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "lfw_lbph.yml"
LABELS_PATH = MODEL_DIR / "labels.txt"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import preprocess_face

def main():
    if not DATASET.exists():
        print("Dataset not found. Put archive.zip in project root and run: python extract_dataset.py")
        return
    if not hasattr(cv2, "face"):
        print("cv2.face is missing. Install opencv-contrib-python, not opencv-python.")
        return

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    images, labels = [], []
    names = sorted(p.name for p in DATASET.iterdir() if p.is_dir())
    label_names = []
    used = 0

    print(f"Scanning {len(names)} identity folders...")
    for name in names:
        folder = DATASET / name
        person_faces = []
        for image_path in folder.glob("*.jpg"):
            img = cv2.imread(str(image_path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(faces):
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                face = img[y:y+h, x:x+w]
            else:
                # LFW-funneled images are already face-centered; fallback to full image.
                face = img
            person_faces.append(preprocess_face(face))
        # Keep identities with at least two samples for a minimally useful LBPH model.
        if len(person_faces) >= 2:
            label = len(label_names)
            label_names.append(name)
            images.extend(person_faces)
            labels.extend([label] * len(person_faces))
            used += len(person_faces)

    if len(label_names) < 2:
        print("Not enough identities with at least two images. Check that the LFW dataset extracted correctly.")
        return

    MODEL_DIR.mkdir(exist_ok=True)
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(images, np.asarray(labels, dtype=np.int32))
    recognizer.write(str(MODEL_PATH))
    LABELS_PATH.write_text("\\n".join(label_names), encoding="utf-8")
    print("Training completed.")
    print(f"Identities: {len(label_names)} | Face images: {used}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Labels saved: {LABELS_PATH}")

if __name__ == "__main__":
    main()
