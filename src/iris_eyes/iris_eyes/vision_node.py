"""Camera perception node for faces and simple hand gestures."""
from __future__ import annotations

import base64
import json
import os
import platform
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node

from iris_msgs.msg import FaceDetection, FaceDetectionArray, Gesture, VisionObject, VisionScene


MOBILENET_SSD_LABELS = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "dining_table",
    "dog",
    "horse",
    "motorbike",
    "person",
    "potted_plant",
    "sheep",
    "sofa",
    "train",
    "tv_monitor",
]

COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic_light",
    "fire_hydrant", "stop_sign", "parking_meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove", "skateboard", "surfboard", "tennis_racket", "bottle",
    "wine_glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair", "couch", "potted_plant", "bed",
    "dining_table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell_phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy_bear", "hair_drier", "toothbrush",
]

PREFERRED_YOLO_ONNX_FILES = ("yolo26l.onnx", "yolo26s.onnx", "yolo26n.onnx", "yolo11n.onnx")
YOLO_INPUT_SIZE = 640
YOLO_NMS_THRESHOLD = 0.45
ROBOFLOW_DEFAULT_API_URL = "https://serverless.roboflow.com"
DEFAULT_IGNORED_OBJECT_LABELS = {"bicycle"}
STRICT_OBJECT_LABEL_RULES = {"bicycle": (0.82, 0.018)}
MIN_NAMED_OBJECT_AREA_RATIO = 0.003

TRAFFIC_SAFETY_LABELS = {
    "bicycle", "bus", "car", "forklift", "motorbike", "motorcycle", "scooter", "train", "truck", "van", "vehicle",
}
DANGER_SAFETY_LABELS = {"fire", "flame", "smoke", "knife", "scissors", "weapon"}

SUMMARY_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "person", "eye", "smile", "hand", "object", "near_object"}


def _try_import_cv2():
    try:
        import cv2
    except Exception:
        return None
    return cv2


def _try_import_mediapipe():
    try:
        import mediapipe as mp
    except Exception:
        return None
    return mp


def _format_object_counts(objects: List[VisionObject], limit: int) -> List[str]:
    counts: dict[str, int] = {}
    ordered_labels: List[str] = []
    for item in objects:
        label = item.label.replace("_", " ")
        if label not in counts:
            ordered_labels.append(label)
            counts[label] = 0
        counts[label] += 1
    return [_format_count(label, counts[label]) for label in ordered_labels[:limit]]


def _format_count(label: str, count: int) -> str:
    if count == 1:
        return label
    if label.endswith("s"):
        return f"{count} {label}"
    return f"{count} {label}s"


def _default_ignored_object_labels() -> set[str]:
    if os.getenv("IRIS_OBJECT_ALLOW_BICYCLES", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return set()
    return set(DEFAULT_IGNORED_OBJECT_LABELS)


def _parse_detection_label_set(value: str) -> set[str]:
    labels: set[str] = set()
    for item in value.replace(";", ",").split(","):
        label = item.strip().lower().replace(" ", "_")
        if label:
            labels.add(label)
            if label.endswith("s") and len(label) > 3:
                labels.add(label[:-1])
    return labels


class VisionNode(Node):
    def __init__(self) -> None:
        super().__init__("vision_node")
        self.declare_parameter("camera_index", 0)
        self.declare_parameter("camera_backend", "auto")
        self.declare_parameter("frame_width", 640)
        self.declare_parameter("frame_height", 480)
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("simulate", False)
        self.declare_parameter("show_preview", False)
        self.declare_parameter("min_face_size_px", 60)
        self.declare_parameter("gesture_confidence", 0.82)
        self.declare_parameter("scene_detection_enabled", True)
        self.declare_parameter("object_min_area_ratio", 0.025)
        self.declare_parameter("near_object_area_ratio", 0.12)
        self.declare_parameter("object_detection", "on")
        self.declare_parameter("object_model_dir", "~/iris_models/object_detection")
        self.declare_parameter("yolo_model_file", "")
        self.declare_parameter("roboflow_model_id", os.getenv("IRIS_ROBOFLOW_MODEL_ID", ""))
        self.declare_parameter("roboflow_api_key", os.getenv("IRIS_ROBOFLOW_API_KEY", os.getenv("ROBOFLOW_API_KEY", "")))
        self.declare_parameter("roboflow_api_url", os.getenv("IRIS_ROBOFLOW_API_URL", ROBOFLOW_DEFAULT_API_URL))
        self.declare_parameter("roboflow_timeout", float(os.getenv("IRIS_ROBOFLOW_TIMEOUT", "8.0")))
        self.declare_parameter("roboflow_interval", float(os.getenv("IRIS_ROBOFLOW_INTERVAL", "3.0")))
        self.declare_parameter("object_confidence", float(os.getenv("IRIS_OBJECT_CONFIDENCE", "0.55")))
        self.declare_parameter("object_ignore_labels", os.getenv("IRIS_OBJECT_IGNORE_LABELS", ""))

        self.simulate = bool(self.get_parameter("simulate").value)
        self.show_preview = bool(self.get_parameter("show_preview").value)
        self.scene_detection_enabled = bool(self.get_parameter("scene_detection_enabled").value)
        self.object_min_area_ratio = float(self.get_parameter("object_min_area_ratio").value)
        self.near_object_area_ratio = float(self.get_parameter("near_object_area_ratio").value)
        self.object_detection = str(self.get_parameter("object_detection").value or "auto").lower()
        self.object_model_dir = Path(str(self.get_parameter("object_model_dir").value or "~/iris_models/object_detection")).expanduser()
        self.yolo_model_file = str(self.get_parameter("yolo_model_file").value or "").strip()
        self.roboflow_model_id = str(self.get_parameter("roboflow_model_id").value or "").strip().strip("/")
        self.roboflow_api_key = str(self.get_parameter("roboflow_api_key").value or "").strip()
        self.roboflow_api_url = str(self.get_parameter("roboflow_api_url").value or ROBOFLOW_DEFAULT_API_URL).strip().rstrip("/")
        self.roboflow_timeout = max(0.5, float(self.get_parameter("roboflow_timeout").value))
        self.roboflow_interval = max(1.0, float(self.get_parameter("roboflow_interval").value))
        self.object_confidence = float(self.get_parameter("object_confidence").value)
        self.object_ignore_labels = _default_ignored_object_labels() | _parse_detection_label_set(str(self.get_parameter("object_ignore_labels").value or ""))
        self._cv2 = _try_import_cv2()
        self._mp = _try_import_mediapipe()
        self._hands = self._create_hands()
        self._cascades: dict[str, Any] = {}
        self._motion_model = None
        self._object_net = None
        self._object_detector_kind = "none"
        self._object_detector_name = "none"
        self._last_roboflow_at = 0.0
        self._last_roboflow_objects: List[VisionObject] = []
        self._roboflow_last_error = ""
        self._face_detector = self._create_face_detector()
        self._camera_backend = "none"
        self._picamera2 = None
        self._capture = self._open_camera()

        self._faces_pub = self.create_publisher(FaceDetectionArray, "/vision/faces", 10)
        self._gesture_pub = self.create_publisher(Gesture, "/gesture/detected", 10)
        self._scene_pub = self.create_publisher(VisionScene, "/vision/scene", 10)

        rate_hz = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / rate_hz, self._tick)
        mode = "simulated" if self.simulate or (self._capture is None and self._picamera2 is None) else self._camera_backend
        self.get_logger().info(f"vision_node up in {mode} mode @ {rate_hz} Hz")

    def _create_hands(self):
        if self._mp is None:
            self.get_logger().warn("mediapipe unavailable; hand gestures disabled")
            return None
        return self._mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def _create_face_detector(self):
        if self._cv2 is None:
            self.get_logger().warn("opencv unavailable; using simulated/no face detection")
            return None
        cascade_files = {
            "face": "haarcascade_frontalface_default.xml",
            "profile_face": "haarcascade_profileface.xml",
            "upper_body": "haarcascade_upperbody.xml",
            "full_body": "haarcascade_fullbody.xml",
            "eye": "haarcascade_eye_tree_eyeglasses.xml",
            "smile": "haarcascade_smile.xml",
        }
        self._cascades = {}
        for label, file_name in cascade_files.items():
            detector = self._cv2.CascadeClassifier(self._cv2.data.haarcascades + file_name)
            if not detector.empty():
                self._cascades[label] = detector
        self._motion_model = self._cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=32, detectShadows=False)
        self._object_net = self._load_object_detector()
        detector = self._cascades.get("face")
        if detector is None:
            self.get_logger().warn("OpenCV face cascade not found; face detection disabled")
            return None
        return detector

    def _load_object_detector(self):
        if self.object_detection == "off":
            return None
        if self._roboflow_configured():
            self.get_logger().info(f"object recognition backend: Roboflow Universe ({self.roboflow_model_id}) with local fallback")
        yolo_model = self._select_yolo_model()
        if yolo_model is not None:
            try:
                net = self._cv2.dnn.readNetFromONNX(str(yolo_model))
                self._object_detector_kind = "yolo"
                self._object_detector_name = f"YOLO ONNX ({yolo_model.name})"
                self.get_logger().info(f"object recognition backend: {self._object_detector_name}")
                return net
            except Exception as exc:
                if self.object_detection == "on":
                    self.get_logger().warn(f"YOLO object recognition unavailable: {exc}")
        prototxt = self.object_model_dir / "MobileNetSSD_deploy.prototxt"
        model = self.object_model_dir / "MobileNetSSD_deploy.caffemodel"
        if not prototxt.exists() or not model.exists():
            if self.object_detection == "on":
                self.get_logger().warn(f"object recognition model missing under {self.object_model_dir}")
            return None
        try:
            net = self._cv2.dnn.readNetFromCaffe(str(prototxt), str(model))
            self._object_detector_kind = "mobilenet_ssd"
            self._object_detector_name = "MobileNet SSD"
            self.get_logger().info("object recognition backend: MobileNet SSD")
            return net
        except Exception as exc:
            if self.object_detection == "on":
                self.get_logger().warn(f"object recognition unavailable: {exc}")
            return None

    def _select_yolo_model(self) -> Path | None:
        candidates: List[Path] = []
        if self.yolo_model_file:
            configured = Path(self.yolo_model_file).expanduser()
            candidates.append(configured if configured.is_absolute() else self.object_model_dir / configured)
        candidates.extend(self.object_model_dir / name for name in PREFERRED_YOLO_ONNX_FILES)
        for path in candidates:
            if path.exists():
                return path
        return None

    def _roboflow_configured(self) -> bool:
        return bool(self.roboflow_model_id and self.roboflow_api_key and self.roboflow_api_url)

    def _open_camera(self):
        if self.simulate or self._cv2 is None:
            return None
        index = int(self.get_parameter("camera_index").value)
        errors = []
        for backend in self._backend_order():
            try:
                if backend == "picamera2" and self._open_picamera2(index):
                    return None
                if backend == "opencv":
                    capture = self._open_opencv(index)
                    if capture is not None:
                        return capture
            except Exception as exc:
                errors.append(f"{backend}: {exc}")
        detail = "; ".join(errors) if errors else f"camera {index} unavailable"
        self.get_logger().warn(f"{detail}; publishing simulated faces")
        self.simulate = True
        return None

    def _backend_order(self) -> List[str]:
        backend = str(self.get_parameter("camera_backend").value or "auto").lower()
        if backend in {"opencv", "picamera2"}:
            return [backend]
        if platform.system().lower() == "linux":
            return ["picamera2", "opencv"]
        return ["opencv"]

    def _open_opencv(self, index: int):
        capture = self._cv2.VideoCapture(index)
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(self._cv2.CAP_PROP_FRAME_WIDTH, int(self.get_parameter("frame_width").value))
        capture.set(self._cv2.CAP_PROP_FRAME_HEIGHT, int(self.get_parameter("frame_height").value))
        self._camera_backend = "opencv"
        return capture

    def _open_picamera2(self, index: int) -> bool:
        from picamera2 import Picamera2

        width = int(self.get_parameter("frame_width").value)
        height = int(self.get_parameter("frame_height").value)
        camera = Picamera2(camera_num=index)
        config = camera.create_preview_configuration(main={"size": (width, height), "format": "RGB888"})
        camera.configure(config)
        camera.start()
        self._picamera2 = camera
        self._camera_backend = "picamera2"
        return True

    def _tick(self) -> None:
        frame = self._read_frame()
        if frame is None:
            self._publish_simulated()
            return

        faces = self._detect_faces(frame)
        gesture = self._detect_gesture(frame)
        scene = self._detect_scene(frame, faces, gesture) if self.scene_detection_enabled else None
        self._publish_faces(faces)
        if gesture is not None:
            self._gesture_pub.publish(gesture)
        if scene is not None:
            self._scene_pub.publish(scene)
        if self.show_preview:
            self._draw_preview(frame, faces, gesture, scene)

    def _read_frame(self):
        if self._picamera2 is not None:
            return self._picamera2.capture_array()
        if self._capture is None:
            return None
        ok, frame = self._capture.read()
        if not ok:
            self.get_logger().warn("camera frame read failed; switching to simulated faces")
            self.simulate = True
            return None
        return frame

    def _publish_simulated(self) -> None:
        faces = []
        if self.simulate:
            face = FaceDetection()
            face.id = 0
            face.x = 0.36
            face.y = 0.18
            face.width = 0.28
            face.height = 0.42
            face.confidence = 1.0
            face.gaze_target = Point(x=0.5, y=0.4, z=0.0)
            faces.append(face)
        self._publish_faces(faces)
        if self.scene_detection_enabled:
            scene = VisionScene()
            scene.header.stamp = self.get_clock().now().to_msg()
            scene.header.frame_id = "camera"
            scene.people_count = len(faces)
            scene.face_count = len(faces)
            scene.summary = "I see a simulated face for testing; camera input is unavailable."
            self._scene_pub.publish(scene)

    def _detect_faces(self, frame) -> List[FaceDetection]:
        if self._cv2 is None or self._face_detector is None:
            return []
        height, width = frame.shape[:2]
        gray = self._frame_to_gray(frame)
        min_size = int(self.get_parameter("min_face_size_px").value)
        rects = self._face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_size, min_size),
        )
        faces: List[FaceDetection] = []
        for face_id, (x, y, w, h) in enumerate(rects):
            detection = FaceDetection()
            detection.id = face_id
            detection.x = float(x) / width
            detection.y = float(y) / height
            detection.width = float(w) / width
            detection.height = float(h) / height
            detection.confidence = 0.9
            detection.gaze_target = Point(
                x=detection.x + detection.width * 0.5,
                y=detection.y + detection.height * 0.45,
                z=0.0,
            )
            faces.append(detection)
        return faces

    def _detect_scene(self, frame, faces: List[FaceDetection], gesture: Optional[Gesture]) -> VisionScene:
        gray = self._frame_to_gray(frame)
        frame_height, frame_width = gray.shape[:2]
        objects: List[VisionObject] = []
        face_rects = [self._rect_from_face(face, frame_width, frame_height) for face in faces]

        for rect in face_rects:
            objects.append(self._object_from_rect("face", rect, frame_width, frame_height, 0.9))
        for rect in self._detect_profile_faces(gray, frame_width):
            if not self._overlaps_any(rect, face_rects, 0.35):
                objects.append(self._object_from_rect("profile_face", rect, frame_width, frame_height, 0.72))
        for label, min_size, confidence in (("upper_body", (70, 90), 0.64), ("full_body", (70, 130), 0.62)):
            for rect in self._detect_cascade_rects(label, gray, scale_factor=1.05, min_neighbors=4, min_size=min_size):
                objects.append(self._object_from_rect(label, rect, frame_width, frame_height, confidence))
        for rect in face_rects:
            objects.extend(self._detect_face_parts(gray, rect, frame_width, frame_height))
        if gesture is not None:
            objects.append(self._object_from_gesture(gesture))
        objects.extend(self._detect_named_objects(frame, frame_width, frame_height))

        edges = self._cv2.Canny(gray, 60, 150)
        motion_level = self._motion_level(gray, frame_width, frame_height)
        edge_density = float(self._cv2.countNonZero(edges)) / float(max(1, frame_width * frame_height))
        objects.extend(self._detect_near_objects(edges, frame_width, frame_height))
        objects = sorted(objects, key=lambda item: (not item.near, -item.area, item.label))[:18]

        scene = VisionScene()
        scene.header.stamp = self.get_clock().now().to_msg()
        scene.header.frame_id = "camera"
        scene.objects = objects
        scene.face_count = sum(1 for item in objects if item.label in {"face", "profile_face"})
        scene.body_count = sum(1 for item in objects if item.label in {"upper_body", "full_body"})
        person_count = sum(1 for item in objects if item.label == "person")
        scene.hand_count = sum(1 for item in objects if item.label == "hand")
        scene.nearby_object_count = sum(1 for item in objects if item.near or item.label == "near_object")
        scene.people_count = max(scene.face_count, scene.body_count, person_count)
        scene.brightness = float(gray.mean()) / 255.0
        scene.motion_level = motion_level
        scene.edge_density = edge_density
        scene.summary = self._summarize_scene(objects, scene.people_count, scene.face_count, scene.body_count, person_count, scene.hand_count, scene.nearby_object_count, scene.brightness, motion_level)
        return scene

    def _detect_cascade_rects(
        self,
        label: str,
        gray,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (40, 40),
    ) -> List[tuple[int, int, int, int]]:
        detector = self._cascades.get(label)
        if detector is None:
            return []
        rects = detector.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
        return [tuple(int(value) for value in rect) for rect in rects]

    def _detect_profile_faces(self, gray, frame_width: int) -> List[tuple[int, int, int, int]]:
        rects = self._detect_cascade_rects("profile_face", gray, min_neighbors=4, min_size=(55, 55))
        if self._cascades.get("profile_face") is None:
            return rects
        flipped = self._cv2.flip(gray, 1)
        for left, top, box_width, box_height in self._detect_cascade_rects("profile_face", flipped, min_neighbors=4, min_size=(55, 55)):
            rects.append((frame_width - left - box_width, top, box_width, box_height))
        return rects

    def _detect_face_parts(self, gray, face_rect: tuple[int, int, int, int], frame_width: int, frame_height: int) -> List[VisionObject]:
        left, top, box_width, box_height = face_rect
        detections: List[VisionObject] = []
        upper_face = gray[top : top + int(box_height * 0.62), left : left + box_width]
        lower_top = top + int(box_height * 0.45)
        lower_face = gray[lower_top : top + box_height, left : left + box_width]
        for eye_left, eye_top, eye_width, eye_height in self._detect_cascade_rects("eye", upper_face, min_neighbors=5, min_size=(14, 14))[:2]:
            detections.append(self._object_from_rect("eye", (left + eye_left, top + eye_top, eye_width, eye_height), frame_width, frame_height, 0.68))
        for smile_left, smile_top, smile_width, smile_height in self._detect_cascade_rects("smile", lower_face, scale_factor=1.7, min_neighbors=18, min_size=(22, 12))[:1]:
            detections.append(self._object_from_rect("smile", (left + smile_left, lower_top + smile_top, smile_width, smile_height), frame_width, frame_height, 0.58))
        return detections

    def _detect_named_objects(self, frame, frame_width: int, frame_height: int) -> List[VisionObject]:
        if self.object_detection == "off":
            return []
        bgr = self._frame_to_bgr(frame)
        objects: List[VisionObject] = []
        objects.extend(self._detect_roboflow_objects(bgr, frame_width, frame_height, time.monotonic()))
        if self._object_net is None:
            return self._dedupe_named_objects(objects)
        if self._object_detector_kind == "yolo":
            objects.extend(self._detect_yolo_objects(bgr, frame_width, frame_height))
            return self._dedupe_named_objects(objects)
        blob = self._cv2.dnn.blobFromImage(bgr, 0.007843, (300, 300), 127.5)
        self._object_net.setInput(blob)
        detections = self._object_net.forward()
        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])
            if confidence < self.object_confidence:
                continue
            class_id = int(detections[0, 0, index, 1])
            if class_id <= 0 or class_id >= len(MOBILENET_SSD_LABELS):
                continue
            left = int(max(0.0, detections[0, 0, index, 3]) * frame_width)
            top = int(max(0.0, detections[0, 0, index, 4]) * frame_height)
            right = int(min(1.0, detections[0, 0, index, 5]) * frame_width)
            bottom = int(min(1.0, detections[0, 0, index, 6]) * frame_height)
            box_width = max(1, right - left)
            box_height = max(1, bottom - top)
            objects.append(self._object_from_rect(MOBILENET_SSD_LABELS[class_id], (left, top, box_width, box_height), frame_width, frame_height, confidence))
        return self._dedupe_named_objects(objects)

    def _detect_roboflow_objects(self, bgr, frame_width: int, frame_height: int, now: float) -> List[VisionObject]:
        if not self._roboflow_configured():
            return []
        if self._last_roboflow_at and now - self._last_roboflow_at < self.roboflow_interval:
            return list(self._last_roboflow_objects)
        self._last_roboflow_at = now
        try:
            ok, encoded = self._cv2.imencode(".jpg", bgr, [int(self._cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                return list(self._last_roboflow_objects)
            body = base64.b64encode(bytes(encoded)).decode("ascii").encode("ascii")
            request = urllib.request.Request(
                self._roboflow_endpoint(),
                data=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.roboflow_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            objects = self._parse_roboflow_predictions(payload, frame_width, frame_height)
            self._last_roboflow_objects = self._dedupe_named_objects(objects)
            self._roboflow_last_error = ""
        except Exception as exc:
            message = str(exc)
            if message != self._roboflow_last_error and self.object_detection == "on":
                self.get_logger().warn(f"Roboflow Universe object recognition unavailable: {message}")
            self._roboflow_last_error = message
        return list(self._last_roboflow_objects)

    def _roboflow_endpoint(self) -> str:
        endpoint = self.roboflow_model_id if self.roboflow_model_id.startswith(("http://", "https://")) else f"{self.roboflow_api_url}/{self.roboflow_model_id}"
        query = urllib.parse.urlencode({"api_key": self.roboflow_api_key, "confidence": int(max(1, min(99, self.object_confidence * 100)))})
        separator = "&" if "?" in endpoint else "?"
        return f"{endpoint}{separator}{query}"

    def _parse_roboflow_predictions(self, payload: Any, frame_width: int, frame_height: int) -> List[VisionObject]:
        if not isinstance(payload, dict):
            return []
        predictions = payload.get("predictions")
        if not isinstance(predictions, list):
            return []
        image = payload.get("image") if isinstance(payload.get("image"), dict) else {}
        source_width = float(image.get("width") or frame_width)
        source_height = float(image.get("height") or frame_height)
        scale_x = float(frame_width) / max(1.0, source_width)
        scale_y = float(frame_height) / max(1.0, source_height)
        objects: List[VisionObject] = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                continue
            label = _normalize_detection_label(str(prediction.get("class") or prediction.get("class_name") or prediction.get("label") or ""))
            if not label:
                continue
            confidence = float(prediction.get("confidence") or prediction.get("score") or 0.0)
            if confidence < self.object_confidence:
                continue
            center_x = float(prediction.get("x") or 0.0) * scale_x
            center_y = float(prediction.get("y") or 0.0) * scale_y
            box_width = float(prediction.get("width") or 0.0) * scale_x
            box_height = float(prediction.get("height") or 0.0) * scale_y
            left = max(0, min(frame_width - 1, int(center_x - box_width * 0.5)))
            top = max(0, min(frame_height - 1, int(center_y - box_height * 0.5)))
            width = max(1, min(frame_width - left, int(box_width)))
            height = max(1, min(frame_height - top, int(box_height)))
            objects.append(self._object_from_rect(label, (left, top, width, height), frame_width, frame_height, confidence))
        return objects

    def _detect_yolo_objects(self, bgr, frame_width: int, frame_height: int) -> List[VisionObject]:
        blob = self._cv2.dnn.blobFromImage(bgr, 1 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False)
        self._object_net.setInput(blob)
        output = self._object_net.forward()
        rows = self._yolo_rows(output)
        if rows.size == 0:
            return []
        boxes: List[List[int]] = []
        scores: List[float] = []
        class_ids: List[int] = []
        feature_count = int(rows.shape[1])
        has_objectness = feature_count > len(COCO_LABELS) + 4
        class_offset = 5 if has_objectness else 4
        class_count = min(len(COCO_LABELS), feature_count - class_offset)
        if class_count <= 0:
            return []
        for row in rows:
            class_scores = row[class_offset : class_offset + class_count]
            class_id = int(row[class_offset : class_offset + class_count].argmax())
            objectness = float(row[4]) if has_objectness else 1.0
            confidence = objectness * float(class_scores[class_id])
            if confidence < self.object_confidence:
                continue
            center_x, center_y, box_width, box_height = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if max(abs(center_x), abs(center_y), abs(box_width), abs(box_height)) <= 2.0:
                left = int((center_x - box_width / 2) * frame_width)
                top = int((center_y - box_height / 2) * frame_height)
                width = int(box_width * frame_width)
                height = int(box_height * frame_height)
            else:
                left = int((center_x - box_width / 2) * frame_width / YOLO_INPUT_SIZE)
                top = int((center_y - box_height / 2) * frame_height / YOLO_INPUT_SIZE)
                width = int(box_width * frame_width / YOLO_INPUT_SIZE)
                height = int(box_height * frame_height / YOLO_INPUT_SIZE)
            left = max(0, min(frame_width - 1, left))
            top = max(0, min(frame_height - 1, top))
            width = max(1, min(frame_width - left, width))
            height = max(1, min(frame_height - top, height))
            boxes.append([left, top, width, height])
            scores.append(confidence)
            class_ids.append(class_id)
        indices = self._cv2.dnn.NMSBoxes(boxes, scores, self.object_confidence, YOLO_NMS_THRESHOLD)
        if len(indices) == 0:
            return []
        objects: List[VisionObject] = []
        for index in indices.flatten()[:10]:
            objects.append(self._object_from_rect(COCO_LABELS[class_ids[int(index)]], tuple(boxes[int(index)]), frame_width, frame_height, scores[int(index)]))
        return objects

    def _yolo_rows(self, output) -> Any:
        array = output[0] if isinstance(output, (list, tuple)) else output
        rows = array.squeeze()
        if len(rows.shape) != 2:
            return rows[:0]
        if rows.shape[0] <= len(COCO_LABELS) + 8 and rows.shape[1] > rows.shape[0]:
            rows = rows.T
        return rows

    def _dedupe_named_objects(self, objects: List[VisionObject]) -> List[VisionObject]:
        kept: List[VisionObject] = []
        for item in sorted(objects, key=lambda detection: detection.confidence, reverse=True):
            if not self._plausible_named_object(item):
                continue
            if any(item.label == other.label and self._normalized_iou(item, other) > 0.42 for other in kept):
                continue
            kept.append(item)
        return kept[:10]

    def _plausible_named_object(self, item: VisionObject) -> bool:
        if item.label in self.object_ignore_labels:
            return False
        strict_rule = STRICT_OBJECT_LABEL_RULES.get(item.label)
        if strict_rule is not None:
            min_confidence, min_area = strict_rule
            if item.confidence < max(self.object_confidence, min_confidence) or item.area < min_area:
                return False
        if item.area >= MIN_NAMED_OBJECT_AREA_RATIO:
            return True
        return item.confidence >= max(0.75, self.object_confidence + 0.18)

    def _detect_near_objects(self, edges, frame_width: int, frame_height: int) -> List[VisionObject]:
        kernel = self._cv2.getStructuringElement(self._cv2.MORPH_RECT, (5, 5))
        closed = self._cv2.morphologyEx(edges, self._cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _hierarchy = self._cv2.findContours(closed, self._cv2.RETR_EXTERNAL, self._cv2.CHAIN_APPROX_SIMPLE)
        detections: List[VisionObject] = []
        frame_area = float(max(1, frame_width * frame_height))
        for contour in contours:
            contour_area = float(self._cv2.contourArea(contour))
            area_ratio = contour_area / frame_area
            if area_ratio < self.object_min_area_ratio:
                continue
            left, top, box_width, box_height = self._cv2.boundingRect(contour)
            if box_width > frame_width * 0.94 and box_height > frame_height * 0.94:
                continue
            label = "near_object" if area_ratio >= self.near_object_area_ratio else "object"
            confidence = min(0.84, 0.36 + area_ratio * 3.0)
            detections.append(self._object_from_rect(label, (left, top, box_width, box_height), frame_width, frame_height, confidence, area_ratio))
        return sorted(detections, key=lambda item: item.area, reverse=True)[:6]

    def _motion_level(self, gray, frame_width: int, frame_height: int) -> float:
        if self._motion_model is None:
            return 0.0
        mask = self._motion_model.apply(gray)
        _threshold_value, mask = self._cv2.threshold(mask, 200, 255, self._cv2.THRESH_BINARY)
        return float(self._cv2.countNonZero(mask)) / float(max(1, frame_width * frame_height))

    def _rect_from_face(self, face: FaceDetection, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        return (
            int(face.x * frame_width),
            int(face.y * frame_height),
            int(face.width * frame_width),
            int(face.height * frame_height),
        )

    def _object_from_gesture(self, gesture: Gesture) -> VisionObject:
        size = 0.14
        detection = VisionObject()
        detection.label = "hand"
        detection.x = max(0.0, float(gesture.location.x) - size * 0.5)
        detection.y = max(0.0, float(gesture.location.y) - size * 0.5)
        detection.width = size
        detection.height = size
        detection.confidence = float(gesture.confidence)
        detection.area = size * size
        detection.zone = self._zone_for_normalized_rect(detection.x, detection.y, detection.width, detection.height)
        detection.near = False
        return detection

    def _object_from_rect(
        self,
        label: str,
        rect: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
        confidence: float,
        contour_area_ratio: float | None = None,
    ) -> VisionObject:
        left, top, box_width, box_height = rect
        area = contour_area_ratio if contour_area_ratio is not None else float(box_width * box_height) / float(max(1, frame_width * frame_height))
        detection = VisionObject()
        detection.label = label
        detection.x = float(left) / frame_width
        detection.y = float(top) / frame_height
        detection.width = float(box_width) / frame_width
        detection.height = float(box_height) / frame_height
        detection.confidence = confidence
        detection.area = area
        detection.zone = self._zone_for_normalized_rect(detection.x, detection.y, detection.width, detection.height)
        detection.near = area >= self.near_object_area_ratio or label == "near_object"
        return detection

    def _zone_for_normalized_rect(self, left: float, top: float, box_width: float, box_height: float) -> str:
        center_x = left + box_width * 0.5
        center_y = top + box_height * 0.5
        horizontal = "left" if center_x < 0.38 else "right" if center_x > 0.62 else "center"
        vertical = "upper" if center_y < 0.36 else "lower" if center_y > 0.66 else "middle"
        return horizontal if vertical == "middle" else f"{vertical}_{horizontal}"

    def _overlaps_any(self, rect: tuple[int, int, int, int], others: List[tuple[int, int, int, int]], threshold: float) -> bool:
        return any(self._intersection_over_union(rect, other) >= threshold for other in others)

    def _normalized_iou(self, detection_a: VisionObject, detection_b: VisionObject) -> float:
        left_a, top_a = detection_a.x, detection_a.y
        right_a, bottom_a = detection_a.x + detection_a.width, detection_a.y + detection_a.height
        left_b, top_b = detection_b.x, detection_b.y
        right_b, bottom_b = detection_b.x + detection_b.width, detection_b.y + detection_b.height
        inter_left = max(left_a, left_b)
        inter_top = max(top_a, top_b)
        inter_right = min(right_a, right_b)
        inter_bottom = min(bottom_a, bottom_b)
        inter_area = max(0.0, inter_right - inter_left) * max(0.0, inter_bottom - inter_top)
        union_area = detection_a.width * detection_a.height + detection_b.width * detection_b.height - inter_area
        return inter_area / max(1e-6, union_area)

    def _intersection_over_union(self, rect_a: tuple[int, int, int, int], rect_b: tuple[int, int, int, int]) -> float:
        left_a, top_a, width_a, height_a = rect_a
        left_b, top_b, width_b, height_b = rect_b
        inter_left = max(left_a, left_b)
        inter_top = max(top_a, top_b)
        inter_right = min(left_a + width_a, left_b + width_b)
        inter_bottom = min(top_a + height_a, top_b + height_b)
        inter_area = max(0, inter_right - inter_left) * max(0, inter_bottom - inter_top)
        union_area = width_a * height_a + width_b * height_b - inter_area
        return float(inter_area) / float(max(1, union_area))

    def _summarize_scene(
        self,
        objects: List[VisionObject],
        people_count: int,
        face_count: int,
        body_count: int,
        person_count: int,
        hand_count: int,
        nearby_object_count: int,
        brightness: float,
        motion_level: float,
    ) -> str:
        parts: List[str] = []
        if face_count:
            parts.append(f"{face_count} face{'s' if face_count != 1 else ''}")
        if body_count:
            parts.append(f"{body_count} body shape{'s' if body_count != 1 else ''}")
        if person_count and not face_count and not body_count:
            parts.append(f"{person_count} person{'s' if person_count != 1 else ''}")
        if hand_count:
            parts.append(f"{hand_count} hand{'s' if hand_count != 1 else ''}")
        named = _format_object_counts([item for item in objects if item.label not in SUMMARY_EXCLUDED_OBJECT_LABELS], limit=6)
        if named:
            parts.append(", ".join(named))
        if people_count and not face_count and not body_count:
            parts.append(f"{people_count} person-shaped region{'s' if people_count != 1 else ''}")
        if nearby_object_count:
            parts.append(f"{nearby_object_count} nearby object{'s' if nearby_object_count != 1 else ''}")
        if not parts:
            parts.append("the live camera view, but no clear people or nearby objects yet")
        light = "bright" if brightness > 0.62 else "dim" if brightness < 0.28 else "moderate"
        motion = "high" if motion_level > 0.12 else "some" if motion_level > 0.035 else "low"
        strongest = next((item for item in objects if item.near), objects[0] if objects else None)
        focus = f"; closest focus is {strongest.label.replace('_', ' ')} at {strongest.zone}" if strongest is not None else ""
        safety = _scene_safety_cues(objects, motion_level)
        safety_text = f" Safety cues: {safety}." if safety != "none" else ""
        return f"I see {', '.join(parts)}{focus}; light is {light}; motion is {motion}.{safety_text}"

    def _detect_gesture(self, frame) -> Optional[Gesture]:
        if self._cv2 is None or self._hands is None:
            return None
        rgb = self._frame_to_rgb(frame)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        hand = result.multi_hand_landmarks[0]
        name = self._classify_hand(hand.landmark)
        if name is None:
            return None
        cx = sum(point.x for point in hand.landmark) / len(hand.landmark)
        cy = sum(point.y for point in hand.landmark) / len(hand.landmark)
        msg = Gesture()
        msg.name = name
        msg.confidence = float(self.get_parameter("gesture_confidence").value)
        msg.location = Point(x=float(cx), y=float(cy), z=0.0)
        return msg

    def _classify_hand(self, landmarks: List[Any]) -> Optional[str]:
        extended = {
            "index": landmarks[8].y < landmarks[6].y,
            "middle": landmarks[12].y < landmarks[10].y,
            "ring": landmarks[16].y < landmarks[14].y,
            "pinky": landmarks[20].y < landmarks[18].y,
        }
        thumb_far = abs(landmarks[4].x - landmarks[9].x) > abs(landmarks[3].x - landmarks[9].x)
        count = sum(1 for value in extended.values() if value)
        if count == 4 and thumb_far:
            return "open_palm"
        if extended["index"] and extended["middle"] and not extended["ring"] and not extended["pinky"]:
            return "peace"
        if extended["index"] and count == 1:
            return "point"
        if count == 0 and thumb_far:
            return "thumbs_up"
        if count == 0:
            return "fist"
        return None

    def _frame_to_gray(self, frame):
        if len(frame.shape) == 2:
            return frame
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2GRAY)
        if self._camera_backend == "picamera2":
            return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2GRAY)
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)

    def _frame_to_rgb(self, frame):
        if len(frame.shape) == 2:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2RGB)
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2RGB)
        if self._camera_backend == "picamera2":
            return frame
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)

    def _frame_to_bgr(self, frame):
        if len(frame.shape) == 2:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2BGR)
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2BGR)
        if self._camera_backend == "picamera2":
            return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
        return frame

    def _frame_for_preview(self, frame):
        if self._camera_backend == "picamera2" and len(frame.shape) == 3:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
        return frame

    def _publish_faces(self, faces: List[FaceDetection]) -> None:
        msg = FaceDetectionArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        msg.faces = faces
        self._faces_pub.publish(msg)

    def _draw_preview(self, frame, faces: List[FaceDetection], gesture: Optional[Gesture], scene: Optional[VisionScene]) -> None:
        if self._cv2 is None:
            return
        frame = self._frame_for_preview(frame)
        height, width = frame.shape[:2]
        for face in faces:
            x = int(face.x * width)
            y = int(face.y * height)
            w = int(face.width * width)
            h = int(face.height * height)
            self._cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 220, 120), 2)
        if gesture is not None:
            self._cv2.putText(
                frame,
                gesture.name,
                (20, 40),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (80, 220, 120),
                2,
            )
        if scene is not None:
            for item in scene.objects:
                if item.label in {"face", "hand"}:
                    continue
                left = int(item.x * width)
                top = int(item.y * height)
                box_width = int(item.width * width)
                box_height = int(item.height * height)
                color = (70, 90, 245) if item.near else (220, 180, 80)
                self._cv2.rectangle(frame, (left, top), (left + box_width, top + box_height), color, 2 if item.near else 1)
                label = f"{item.label.replace('_', ' ')} {int(item.confidence * 100)}%"
                if item.near:
                    label = f"NEAR {label}"
                self._draw_preview_label(frame, label, left, max(18, top - 6), color)
            light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
            motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
            safety = _scene_safety_cues(list(scene.objects), float(scene.motion_level))
            lines = [
                f"Iris ROS vision | {self._object_detector_name if self._object_net is not None else 'vision only'}",
                f"people {scene.people_count} | objects {len(scene.objects)} | light {light} | motion {motion}",
                scene.summary[:92],
            ]
            if safety != "none":
                lines.append(f"Safety: {safety}"[:92])
            self._draw_preview_panel(frame, lines)
        self._cv2.imshow("Iris eyes", frame)
        self._cv2.waitKey(1)

    def _draw_preview_label(self, frame, text: str, left: int, baseline: int, color) -> None:
        font = self._cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thickness = 1
        (text_width, text_height), _baseline = self._cv2.getTextSize(text, font, scale, thickness)
        frame_height, frame_width = frame.shape[:2]
        x = max(0, min(left, frame_width - text_width - 8))
        y = max(text_height + 6, min(baseline, frame_height - 6))
        self._cv2.rectangle(frame, (x, y - text_height - 6), (x + text_width + 8, y + 4), (14, 18, 22), -1)
        self._cv2.rectangle(frame, (x, y - text_height - 6), (x + text_width + 8, y + 4), color, 1)
        self._cv2.putText(frame, text, (x + 4, y - 3), font, scale, (245, 245, 245), thickness, self._cv2.LINE_AA)

    def _draw_preview_panel(self, frame, lines: List[str]) -> None:
        font = self._cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.46
        thickness = 1
        sizes = [self._cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
        panel_width = min(frame.shape[1] - 20, max((size[0] for size in sizes), default=0) + 20)
        panel_height = 16 + len(lines) * 20
        self._cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (14, 18, 22), -1)
        self._cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (80, 220, 210), 1)
        for index, line in enumerate(lines):
            color = (245, 245, 245) if index == 0 else (210, 220, 215)
            self._cv2.putText(frame, line[:96], (20, 34 + index * 20), font, scale, color, thickness, self._cv2.LINE_AA)

    def destroy_node(self) -> bool:
        if self._capture is not None:
            self._capture.release()
        if self._picamera2 is not None:
            self._picamera2.stop()
            self._picamera2.close()
        if self._hands is not None:
            self._hands.close()
        if self._cv2 is not None and self.show_preview:
            self._cv2.destroyAllWindows()
        return super().destroy_node()


def _normalize_detection_label(label: str) -> str:
    cleaned = "_".join((label or "").strip().lower().replace("-", " ").split())
    return cleaned[:64]


def _scene_safety_cues(objects: List[VisionObject], motion_level: float) -> str:
    cues: List[str] = []
    for item in objects:
        label = item.label.replace("_", " ").lower()
        tokens = set(label.split())
        is_traffic = bool(tokens & TRAFFIC_SAFETY_LABELS) or label in TRAFFIC_SAFETY_LABELS
        is_danger = bool(tokens & DANGER_SAFETY_LABELS) or label in DANGER_SAFETY_LABELS
        if is_traffic and (item.near or item.area >= 0.10 or "center" in item.zone):
            motion = " with high scene motion" if motion_level > 0.12 else ""
            cues.append(f"{label} is prominent at {item.zone}{motion}; advise moving aside or stepping back if it is approaching")
        elif is_danger and (item.near or item.area >= 0.04):
            cues.append(f"{label} is visible at {item.zone}; advise keeping distance and asking an adult if needed")
    return "; ".join(cues[:3]) if cues else "none"


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()