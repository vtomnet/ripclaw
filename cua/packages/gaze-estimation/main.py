#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "mediapipe",
#     "numpy",
#     "onnxruntime",
#     "opencv-python",
# ]
# ///

import os
import sys
import time
import tkinter as tk

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import onnxruntime as ort

CAMERA_MATRIX = np.array(
    [
        [1.49454593e03, 0.0, 9.55794289e02],
        [0.0, 1.49048883e03, 5.18040731e02],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

CAMERA_DISTORTION = np.array(
    [[0.08599595, -0.37972518, -0.0059906, -0.00468435, 0.45227431]],
    dtype=np.float64,
)


class MixedNormalizer:
    def __init__(
        self,
        eye_roi_size=(60, 36),
        equalization="Hist",
        base_path=".",
    ):
        model_file = os.path.join(
            base_path, "Models", "OpencvDNN", "res10_300x300_ssd_iter_140000.caffemodel"
        )
        model_config_file = os.path.join(
            base_path, "Models", "OpencvDNN", "deploy.prototxt.txt"
        )

        self.detector = cv2.dnn.readNetFromCaffe(model_config_file, model_file)
        # Initialize MediaPipe Face Landmarker
        # Download the face landmarker model from:
        # https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
        model_path = os.path.join(base_path, "Models", "face_landmarker.task")

        if not os.path.exists(model_path):
            print(f"Warning: MediaPipe face landmarker model not found at {model_path}")
            print(
                "Please download from: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )

        # Configure MediaPipe Face Landmarker options
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.IMAGE,
        )

        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        self.confidence_threshold = 0.5

        self.camera_calibration = None
        self.camera_matrix = None
        self.camera_distortion = None

        self.focal_length_norm = 960
        self.distance_norm = 600
        self.eye_roi_size = eye_roi_size

        self.generic_3d_face_coordinates = np.array(
            [
                [
                    -45.0967681126441,
                    -21.3128582097374,
                    21.3128582097374,
                    45.0967681126441,
                    -26.2995769055718,
                    26.2995769055718,
                ],
                [
                    -0.483773045049757,
                    0.483773045049757,
                    0.483773045049757,
                    -0.483773045049757,
                    68.5950352778326,
                    68.5950352778326,
                ],
                [
                    2.39702984214363,
                    -2.39702984214363,
                    -2.39702984214363,
                    2.39702984214363,
                    -9.86076131526265 * (10**-32),
                    -9.86076131526265 * (10**-32),
                ],
            ]
        )
        self.generic_3d_face_coordinates_T = self.generic_3d_face_coordinates.T

        self.equalization = equalization
        self.clahe = cv2.createCLAHE() if self.equalization == "Clahe" else None

    def set_calibration_parameters(self, camera_matrix, camera_distortion):
        self.camera_matrix = camera_matrix
        self.camera_distortion = camera_distortion

    def undistort_image(self, img):
        return cv2.undistort(img, self.camera_matrix, self.camera_distortion)

    def estimate_head_pose(self, face_2d):
        _, rot_vec, trans_vec = cv2.solvePnP(
            self.generic_3d_face_coordinates_T,
            face_2d,
            self.camera_matrix,
            self.camera_distortion,
            flags=cv2.SOLVEPNP_EPNP,
        )
        _, rot_vec, trans_vec = cv2.solvePnP(
            self.generic_3d_face_coordinates_T,
            face_2d,
            self.camera_matrix,
            self.camera_distortion,
            rot_vec,
            trans_vec,
            True,
        )

        return rot_vec, trans_vec

    def retrieve_eyes(self, rot_vec, trans_vec):
        head_translation = trans_vec.reshape((3, 1))
        head_rotation = cv2.Rodrigues(rot_vec)[0]

        face_landmarks_3d = (
            np.dot(head_rotation, self.generic_3d_face_coordinates) + head_translation
        )

        right_eye = 0.5 * (face_landmarks_3d[:, 0] + face_landmarks_3d[:, 1]).reshape(
            (3, 1)
        )
        left_eye = 0.5 * (face_landmarks_3d[:, 2] + face_landmarks_3d[:, 3]).reshape(
            (3, 1)
        )

        return [right_eye, left_eye], head_rotation

    def normalize_eye(self, eye, head_rotation, img_gray):
        distance = np.linalg.norm(eye)
        z_scale = self.distance_norm / distance

        camera_norm = np.array(
            [
                [self.focal_length_norm, 0, self.eye_roi_size[0] / 2],
                [0, self.focal_length_norm, self.eye_roi_size[1] / 2],
                [0, 0, 1.0],
            ]
        )

        scaling_matrix = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, z_scale],
            ]
        )

        forward = (eye / distance).reshape(3)
        down = np.cross(forward, head_rotation[:, 0])
        down /= np.linalg.norm(down)
        right = np.cross(down, forward)
        right /= np.linalg.norm(right)

        rotation_matrix = np.c_[right, down, forward].T

        transformation_matrix = np.dot(
            np.dot(camera_norm, scaling_matrix),
            np.dot(rotation_matrix, np.linalg.inv(self.camera_matrix)),
        )

        img_warped = cv2.warpPerspective(
            img_gray, transformation_matrix, self.eye_roi_size
        )

        if self.equalization == "Hist":
            img_warped = cv2.equalizeHist(img_warped)
        elif self.equalization == "Clahe" and self.clahe is not None:
            img_warped = self.clahe.apply(img_warped)

        return img_warped

    def detect_face(self, img):
        img_height, img_width = img.shape[:2]
        img_blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 117.0, 123.0)
        )

        self.detector.setInput(img_blob)

        faces = self.detector.forward()
        for idx in range(faces.shape[2]):
            confidence = faces[0, 0, idx, 2]

            if confidence > self.confidence_threshold:
                x1 = faces[0, 0, idx, 3]
                y1 = faces[0, 0, idx, 4]
                x2 = faces[0, 0, idx, 5]
                y2 = faces[0, 0, idx, 6]

                # Convert to bounding box coordinates (x, y, width, height)
                bounding_box = {
                    "x": int(x1 * img_width),
                    "y": int(y1 * img_height),
                    "width": int((x2 - x1) * img_width),
                    "height": int((y2 - y1) * img_height),
                }

                face_grid_2d = np.array(
                    [
                        [x1, y1],
                        [x2, y1],
                        [x1, y2],
                        [x2, y2],
                    ],
                    dtype=np.float64,
                )

                return bounding_box, face_grid_2d

        raise Exception("[MixedNormalizer] - No face could be detected!")

    def get_face_landmarks(self, img_rgb):
        """Get face landmarks using MediaPipe Face Landmarker"""
        # Convert OpenCV BGR image to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        # Detect face landmarks
        detection_result = self.face_landmarker.detect(mp_image)

        if detection_result.face_landmarks:
            # Return the first detected face landmarks
            face_landmarks = detection_result.face_landmarks[0]

            # Convert MediaPipe landmarks to numpy array (similar to dlib format)
            landmarks = []
            img_height, img_width = img_rgb.shape[:2]

            # MediaPipe returns normalized coordinates, convert to pixel coordinates
            for landmark in face_landmarks:
                x = int(landmark.x * img_width)
                y = int(landmark.y * img_height)
                landmarks.append([x, y])

            return np.array(landmarks, dtype=np.float64)
        else:
            raise Exception("[MixedNormalizer] - No face landmarks could be detected!")


def detect_screen_resolution():
    root = tk.Tk()
    root.withdraw()
    width = root.winfo_screenwidth()
    height = root.winfo_screenheight()
    return width, height


def create_normalizer():
    normalizer = MixedNormalizer(base_path=BASE_PATH)
    normalizer.set_calibration_parameters(CAMERA_MATRIX, CAMERA_DISTORTION)
    return normalizer


def shape_to_np(landmarks_array, dtype="int"):
    # MediaPipe landmarks are already in numpy array format
    # This function now just ensures the correct dtype
    return landmarks_array.astype(dtype)


def normalize_frame(normalizer, frame_bgr):
    undistorted = normalizer.undistort_image(frame_bgr)
    bounding_box, _ = normalizer.detect_face(undistorted)

    # Convert BGR to RGB for MediaPipe
    rgb_img = cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB)

    # Get landmarks using MediaPipe instead of dlib
    landmarks = normalizer.get_face_landmarks(rgb_img)

    # MediaPipe face landmarks mapping to approximate dlib landmarks:
    # dlib 36-41: right eye, dlib 42-47: left eye
    # dlib 48-67: mouth landmarks
    # MediaPipe has different landmark indices, we need to map them
    # Using MediaPipe landmarks for eye corners and mouth corners
    # These indices are approximate mappings to key facial points
    face_2d = np.array(
        [
            landmarks[33],  # Right eye inner corner (approx dlib 36)
            landmarks[133],  # Right eye outer corner (approx dlib 39)
            landmarks[362],  # Left eye inner corner (approx dlib 42)
            landmarks[263],  # Left eye outer corner (approx dlib 45)
            landmarks[61],  # Right mouth corner (approx dlib 48)
            landmarks[291],  # Left mouth corner (approx dlib 54)
        ],
        dtype=np.float64,
    )

    gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)
    rot_vec, trans_vec = normalizer.estimate_head_pose(face_2d)
    eyes, head_rotation = normalizer.retrieve_eyes(rot_vec, trans_vec)
    processed_eyes = [
        normalizer.normalize_eye(eye, head_rotation, gray) for eye in eyes
    ]
    return processed_eyes


MODEL_ONNX_PATH = "Models/rn_sw_attention.onnx"
BASE_PATH = os.path.abspath(os.path.dirname(__file__))


def load_onnx_model(onnx_path=MODEL_ONNX_PATH, providers=None):
    if providers is None:
        providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    input_names = [inp.name for inp in sess.get_inputs()]
    output_names = [out.name for out in sess.get_outputs()]
    print("ONNX model inputs:", input_names)
    print("ONNX model outputs:", output_names)
    return sess, input_names, output_names[0]


def load_rage_net_model_onnx(onnx_path=MODEL_ONNX_PATH):
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX model not found at {onnx_path}. Convert first.")
    sess, input_names, output_name = load_onnx_model(onnx_path)
    return sess, input_names, output_name


def preprocess_eye(eye_img):
    eye = cv2.resize(eye_img, (36, 60), interpolation=cv2.INTER_LINEAR)
    eye = eye.astype(np.float32) / 255.0
    eye = (eye - 128.0) / 128.0
    eye = np.expand_dims(eye, axis=-1)  # (60,36,1)
    eye = np.expand_dims(eye, axis=0)  # (1,60,36,1)
    return eye


def main():
    # load onnx session
    try:
        sess, input_names, output_name = load_rage_net_model_onnx(MODEL_ONNX_PATH)
    except Exception as exc:
        print(f"Could not load ONNX model: {exc}")
        sys.exit(1)

    normalizer = create_normalizer()

    try:
        screen_width, screen_height = detect_screen_resolution()
    except RuntimeError as exc:
        print(f"Screen resolution detection failed: {exc}")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error opening webcam")
        sys.exit()

    frame_rate = 30
    prev = 0
    gaze_display = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)

    while True:
        time_elapsed = time.time() - prev
        if time_elapsed > 1.0 / frame_rate:
            prev = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            gaze_point = None
            try:
                right_eye_img, left_eye_img = normalize_frame(normalizer, frame)
                right_eye_proc = preprocess_eye(right_eye_img).astype(np.float32)
                left_eye_proc = preprocess_eye(left_eye_img).astype(np.float32)

                # ONNX runtime expects a dict: {input_name: numpy_array}
                # Determine correct input order by inspecting input_names. Commonly
                # they will be ["eye_right_input", "eye_left_input"] as set in conversion script.
                ort_inputs = {
                    input_names[0]: right_eye_proc,
                    input_names[1]: left_eye_proc,
                }

                # Run inference
                pred = sess.run([output_name], ort_inputs)[0]  # shape (1,2)
                gaze_x = float(pred[0][0]) * screen_width
                gaze_y = float(pred[0][1]) * screen_height
                gaze_point = (
                    int(np.clip(gaze_x, 0, screen_width - 1)),
                    int(np.clip(gaze_y, 0, screen_height - 1)),
                )

                print(f"Gaze point: ({gaze_x:.2f}, {gaze_y:.2f})")
            except Exception as exc:
                print(f"Tracking lost: {exc}")

            cv2.imshow("Webcam", frame)
            gaze_display[:] = 0
            if gaze_point is not None:
                cv2.circle(gaze_display, gaze_point, 15, (0, 0, 255), -1)
            cv2.imshow("Gaze Point", gaze_display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
