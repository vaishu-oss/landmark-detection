"""
Facial Landmark Detection using TensorFlow
===========================================

A single-file facial landmark detection project. It uses MediaPipe's
Face Mesh solution (built on TensorFlow Lite under the hood) to detect
468 3D facial landmarks (eyes, eyebrows, nose, lips, jawline, etc.) in
images or real-time video.

Requirements:
    pip install mediapipe opencv-python numpy

Usage:
    # Detect landmarks in a single image and save the result
    python landmark_detection.py --image path/to/face.jpg --output result.jpg

    # Run real-time detection on your webcam (press 'q' to quit)
    python landmark_detection.py --webcam

    # Show landmark numbers/dots only (no face mesh lines)
    python landmark_detection.py --image face.jpg --dots-only

    # Detect landmarks for multiple faces in one image (default max is 1)
    python landmark_detection.py --image group.jpg --max-faces 5
"""

import argparse
import sys
import time

import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Key facial regions and their landmark indices (subset of the 468-point mesh)
KEY_REGIONS = {
    "left_eye": [33, 133, 160, 159, 158, 157, 173, 246],
    "right_eye": [362, 263, 387, 386, 385, 384, 398, 466],
    "nose_tip": [1],
    "mouth_outer": [61, 291, 0, 17, 78, 308],
    "left_eyebrow": [70, 63, 105, 66, 107],
    "right_eyebrow": [300, 293, 334, 296, 336],
    "jawline": [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152],
}


class LandmarkDetector:
    """Wraps MediaPipe's Face Mesh model for facial landmark detection."""

    def __init__(self, max_faces: int = 1, min_detection_confidence: float = 0.5,
                 static_image_mode: bool = True):
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def detect(self, image_bgr: np.ndarray):
        """Run landmark detection on a single BGR image.

        Returns a list of faces, each a list of (x, y, z) pixel-scale
        landmark coordinates (z is relative depth).
        """
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        faces = []
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                points = [
                    (int(lm.x * w), int(lm.y * h), lm.z)
                    for lm in face_landmarks.landmark
                ]
                faces.append(points)
        return faces

    def close(self):
        self.face_mesh.close()


def draw_full_mesh(image_bgr, face_landmarks_raw):
    """Draw the full MediaPipe face mesh (tessellation + contours + irises)."""
    mp_drawing.draw_landmarks(
        image=image_bgr,
        landmark_list=face_landmarks_raw,
        connections=mp_face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
    )
    mp_drawing.draw_landmarks(
        image=image_bgr,
        landmark_list=face_landmarks_raw,
        connections=mp_face_mesh.FACEMESH_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
    )
    mp_drawing.draw_landmarks(
        image=image_bgr,
        landmark_list=face_landmarks_raw,
        connections=mp_face_mesh.FACEMESH_IRISES,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style(),
    )


def draw_dots_only(image_bgr, points, radius=1, color=(0, 255, 0)):
    """Draw just the raw landmark points as small dots."""
    for (x, y, _z) in points:
        cv2.circle(image_bgr, (x, y), radius, color, -1)


def annotate_key_regions(image_bgr, points):
    """Highlight key facial regions (eyes, nose, mouth, eyebrows, jaw)."""
    colors = {
        "left_eye": (255, 0, 0), "right_eye": (255, 0, 0),
        "nose_tip": (0, 0, 255), "mouth_outer": (0, 255, 255),
        "left_eyebrow": (255, 255, 0), "right_eyebrow": (255, 255, 0),
        "jawline": (200, 200, 200),
    }
    for region, indices in KEY_REGIONS.items():
        color = colors.get(region, (0, 255, 0))
        for idx in indices:
            if idx < len(points):
                x, y, _z = points[idx]
                cv2.circle(image_bgr, (x, y), 2, color, -1)


def run_on_image(detector: LandmarkDetector, image_path: str, output_path: str,
                  dots_only: bool):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: could not read image at '{image_path}'")
        sys.exit(1)

    # Re-run with MediaPipe's raw output so we can use its drawing utils too
    h, w = image.shape[:2]
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    start = time.time()
    results = detector.face_mesh.process(image_rgb)
    elapsed = time.time() - start

    count = 0
    if results.multi_face_landmarks:
        count = len(results.multi_face_landmarks)
        for face_landmarks in results.multi_face_landmarks:
            if dots_only:
                points = [(int(lm.x * w), int(lm.y * h), lm.z)
                          for lm in face_landmarks.landmark]
                draw_dots_only(image, points)
            else:
                draw_full_mesh(image, face_landmarks)
                points = [(int(lm.x * w), int(lm.y * h), lm.z)
                          for lm in face_landmarks.landmark]
                annotate_key_regions(image, points)

    cv2.imwrite(output_path, image)
    print(f"Detected {count} face(s) with 468 landmarks each in {elapsed:.2f}s.")
    print(f"Saved annotated image to '{output_path}'.")


def run_on_webcam(max_faces: int, dots_only: bool, camera_index: int = 0):
    detector = LandmarkDetector(max_faces=max_faces, static_image_mode=False)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        sys.exit(1)

    print("Starting webcam landmark detection. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.face_mesh.process(image_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                if dots_only:
                    points = [(int(lm.x * w), int(lm.y * h), lm.z)
                              for lm in face_landmarks.landmark]
                    draw_dots_only(frame, points)
                else:
                    draw_full_mesh(frame, face_landmarks)

        now = time.time()
        fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Facial Landmark Detection (press 'q' to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


def main():
    parser = argparse.ArgumentParser(
        description="Facial landmark detection using MediaPipe Face Mesh."
    )
    parser.add_argument("--image", type=str, help="Path to an input image file.")
    parser.add_argument("--output", type=str, default="output.jpg",
                         help="Path to save the annotated image (default: output.jpg).")
    parser.add_argument("--webcam", action="store_true",
                         help="Run real-time detection using the webcam.")
    parser.add_argument("--camera-index", type=int, default=0,
                         help="Webcam device index (default: 0).")
    parser.add_argument("--max-faces", type=int, default=1,
                         help="Maximum number of faces to detect (default: 1).")
    parser.add_argument("--dots-only", action="store_true",
                         help="Draw only landmark dots instead of the full mesh.")
    args = parser.parse_args()

    if not args.image and not args.webcam:
        parser.error("Please provide --image <path> or use --webcam.")

    if args.webcam:
        run_on_webcam(args.max_faces, args.dots_only, args.camera_index)
    else:
        detector = LandmarkDetector(max_faces=args.max_faces, static_image_mode=True)
        run_on_image(detector, args.image, args.output, args.dots_only)
        detector.close()


if __name__ == "__main__":
    main()
