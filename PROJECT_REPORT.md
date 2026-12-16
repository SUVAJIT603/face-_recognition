# PROJECT REPORT

## Project Title
Real-Time Face Detection and Recognition System for Access Control

## 1. Introduction
This project develops a real-time face-based access-control demonstration using a webcam. The system detects faces, improves the captured face image, compares it with identities learned from the Labeled Faces in the Wild (LFW) dataset, and displays an access decision.

## 2. Objective
- Detect faces from a live video feed.
- Recognize a face using a trained model.
- Improve image quality through lighting correction and noise removal.
- Grant access only when the recognized identity appears in an authorized allowlist.
- Record access decisions in a CSV log.

## 3. Dataset
The project uses the Labeled Faces in the Wild (LFW) dataset. The supplied archive contains `lfw-funneled.tgz` and LFW pair-list text files. The training program uses the identity folders and JPG images in `lfw_funneled`. Only identities with at least two usable images are included in training.

## 4. Tools and Technologies
- Python
- OpenCV-contrib
- NumPy
- Haar Cascade face detector
- LBPH face recognizer
- Webcam

## 5. Methodology
1. Capture a frame from the webcam.
2. Convert the frame to grayscale and detect faces using Haar Cascade.
3. Crop each detected face.
4. Apply CLAHE to improve local contrast and compensate for uneven lighting.
5. Apply Gaussian Blur to reduce small-scale noise.
6. Resize the processed face to 200 × 200 pixels.
7. Predict the identity using the trained LBPH recognizer.
8. Compare the predicted identity with the authorized-name allowlist.
9. Display `ACCESS GRANTED` or `ACCESS DENIED`.
10. Save the event and recognition distance in a CSV log.

## 6. System Architecture
Webcam → Face Detection → Face Cropping → Lighting Correction (CLAHE) → Noise Removal (Gaussian Blur) → LBPH Recognition → Allowlist Verification → Access Decision → CSV Log.

## 7. Expected Output
- A rectangle is drawn around each detected face.
- A recognized identity or `Unknown` is displayed.
- `ACCESS GRANTED` appears for a recognized identity present in the allowlist.
- `ACCESS DENIED` appears for unknown or unauthorized identities.
- Events are stored in `logs/access_log.csv`.

## 8. Result
The project provides a working prototype of real-time face detection and recognition with image preprocessing and allowlist-based access decisions. Actual performance must be measured under different lighting, camera and pose conditions. No accuracy percentage is claimed without a controlled test.

## 9. Limitations and Future Scope
- LBPH is a basic recognition algorithm and may confuse similar-looking faces.
- Recognition can be affected by pose, expression, lighting and camera quality.
- The distance threshold requires evaluation on a validation set.
- LFW is a research dataset and does not represent real authorized users.
- Future improvements include liveness detection, stronger face embeddings, encrypted templates, database integration, and multi-factor authentication.

## 10. Conclusion
The project demonstrates the complete pipeline of live face detection, image preprocessing, face recognition and access decision-making using the LFW dataset. It is suitable as an academic prototype and requires additional safeguards before any real-world deployment.
