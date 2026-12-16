import cv2

FACE_SIZE = (200, 200)

def preprocess_face(face_bgr):
    """Grayscale -> CLAHE lighting correction -> Gaussian noise reduction -> resize."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if len(face_bgr.shape) == 3 else face_bgr
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    corrected = clahe.apply(gray)
    denoised = cv2.GaussianBlur(corrected, (3, 3), 0)
    return cv2.resize(denoised, FACE_SIZE, interpolation=cv2.INTER_AREA)
