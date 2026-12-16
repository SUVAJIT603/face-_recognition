# Real-Time Face Detection and Recognition System for Access Control

A student project using the **Labeled Faces in the Wild (LFW)** dataset, Python and OpenCV.

## Features
- Live webcam face detection.
- Face preprocessing: CLAHE lighting correction and Gaussian noise reduction.
- Face recognition using OpenCV LBPH (Local Binary Patterns Histograms).
- Access decision using an editable authorized-person allowlist.
- Unknown faces are shown as `ACCESS DENIED`.
- Saves a simple access log in `logs/access_log.csv`.

> **Important:** This is an academic demonstration, not a production security system. LFW is a public research dataset, not an access-control enrollment database. Obtain consent before enrolling real people. This demo does not include liveness/anti-spoofing and must not be used to protect real premises.

## 1. Requirements
- Windows 10/11, macOS or Linux
- Python 3.10–3.12 recommended
- Webcam
- The supplied `archive.zip` containing `lfw-funneled.tgz`

Python 3.13 may not be supported by every OpenCV-contrib wheel. If installation fails, use Python 3.11 or 3.12.

## 2. Project setup

Extract this project ZIP. Copy your supplied `archive.zip` into the project folder (same folder as this README).

Open a terminal in this folder and run:

### Windows
```bat
py -3.11 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python extract_dataset.py
python src\\train_model.py
python src\\run_access_control.py
```

### macOS / Linux
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python extract_dataset.py
python src/train_model.py
python src/run_access_control.py
```

If you already have the LFW folder extracted, place it at:
`dataset/lfw_funneled/`

## 3. Authorize a person
Open `authorized_names.txt`. Add the exact folder name of each identity that should be allowed, one per line.

Example:
```text
George_HW_Bush
```

For your own test, you can use a person who has multiple images in the LFW dataset. The folder name is the identity label. The program only grants access when the recognized identity is also listed in this file.

**Note:** This sample name is only for demonstrating the allowlist logic. Replace it with identities you are permitted to use.

## 4. Run
```bash
python src/run_access_control.py
```
Press `q` to close the webcam window.

## 5. Preprocessing used
1. Convert the face crop to grayscale.
2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve local contrast in uneven lighting.
3. Apply Gaussian blur to reduce small image noise.
4. Resize the face image to a fixed 200 × 200 size before recognition.

## 6. System workflow
Webcam → Haar Cascade face detection → face crop → CLAHE lighting correction → Gaussian noise removal → LBPH recognition → authorized-name check → Access Granted / Access Denied → CSV log.

## 7. Main files
- `extract_dataset.py` – extracts the supplied dataset archive.
- `src/preprocessing.py` – lighting correction and noise removal.
- `src/train_model.py` – prepares LFW faces and trains the LBPH model.
- `src/run_access_control.py` – live webcam detection, recognition and access decision.
- `authorized_names.txt` – allowlist of identities.
- `models/` – trained model files are generated here.
- `logs/access_log.csv` – access events are recorded here.

## 8. Limitations
- Recognition accuracy depends on lighting, camera quality, pose and the dataset.
- LBPH is a classical baseline, not a state-of-the-art face recognition model.
- The distance threshold is a demo setting and may need adjustment.
- Public celebrity images should not be treated as permission to identify or admit those people.
- For real deployment, use informed consent, secure storage, liveness detection, access review and a safer authentication fallback.
