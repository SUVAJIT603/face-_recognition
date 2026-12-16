from pathlib import Path
from datetime import datetime
import csv
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "lfw_lbph.yml"
LABELS_PATH = ROOT / "models" / "labels.txt"
ALLOWLIST_PATH = ROOT / "authorized_names.txt"
LOG_PATH = ROOT / "logs" / "access_log.csv"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import preprocess_face

# LBPH distance: lower is a closer match. This is a demo threshold, not a security guarantee.
DISTANCE_THRESHOLD = 65.0

def load_allowlist():
    if not ALLOWLIST_PATH.exists():
        return set()
    return {line.strip() for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")}

def log_event(name, status, distance):
    LOG_PATH.parent.mkdir(exist_ok=True)
    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "identity", "decision", "lbph_distance"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), name, status,
                         "" if distance is None else f"{distance:.2f}"])

def main():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print("Trained model not found. Run: python src/train_model.py")
        return
    if not hasattr(cv2, "face"):
        print("cv2.face is missing. Install opencv-contrib-python.")
        return

    labels = LABELS_PATH.read_text(encoding="utf-8").splitlines()
    allowed = load_allowlist()
    if not allowed:
        print("WARNING: authorized_names.txt is empty. All detected identities will be DENIED.")
        print("Add one or more exact identity folder names to authorized_names.txt.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open webcam. Check camera permission or try another camera index.")
        return

    print("Webcam started. Press q to quit.")
    logged_events = set()
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read from webcam.")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            processed = preprocess_face(face)
            predicted_label, distance = recognizer.predict(processed)

            known = 0 <= predicted_label < len(labels) and distance <= DISTANCE_THRESHOLD
            identity = labels[predicted_label] if known else "Unknown"
            authorized = known and identity in allowed
            status = "ACCESS GRANTED" if authorized else "ACCESS DENIED"
            color = (0, 180, 0) if authorized else (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, identity, (x, max(25, y-35)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(frame, status, (x, y+h+25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(frame, f"LBPH distance: {distance:.1f}", (x, y+h+50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Log only when a face is visible; for a demo this records each frame.
            # To reduce log volume, logging can be changed to only record state changes.
            event_key = (identity, status)
            if event_key not in logged_events:
                log_event(identity, status, float(distance))
                logged_events.add(event_key)

        cv2.imshow("Real-Time Face Access Control - Press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
