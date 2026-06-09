"""Camera capture, object detection, scene summaries, and eye targets.

``CameraTracker`` hides the differences between a USB camera, Raspberry Pi
camera, Poppy REST camera frames, and simulation. It produces both a simple eye
target for the face and richer scene context for the brain/Deepgram prompts.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

from iris_desktop.types import EyeTarget, VisionDetection, VisionScene
from iris_desktop.vision_ai import OllamaVisionAnalyzer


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
DEFAULT_OBJECT_CONFIDENCE = 0.55
MIN_NAMED_OBJECT_AREA_RATIO = 0.003
STRICT_OBJECT_LABEL_RULES = {"bicycle": (0.82, 0.018)}
DEFAULT_IGNORED_OBJECT_LABELS = {"bicycle"}

TRAFFIC_SAFETY_LABELS = {
    "bicycle", "bus", "car", "forklift", "motorbike", "motorcycle", "scooter", "train", "truck", "van", "vehicle",
}
DANGER_SAFETY_LABELS = {"fire", "flame", "smoke", "knife", "scissors", "weapon"}

SUMMARY_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "person", "eye", "smile", "hand", "object", "near_object"}
PROMPT_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "eye", "smile", "hand", "object", "near_object"}


class CameraTracker:
    """Background camera reader plus lightweight perception pipeline."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        simulate: bool = False,
        backend: str = "auto",
        camera_url: str = "",
        camera_timeout: float = 2.0,
        camera_flip: str = "none",
        camera_preview: str = "off",
        camera_preview_title: str = "Iris live camera",
        camera_preview_width: int = 960,
        camera_preview_height: int = 720,
        detection_interval: float = 0.08,
        object_detection_interval: float = 0.75,
        object_min_area_ratio: float = 0.025,
        near_object_area_ratio: float = 0.12,
        object_detection: str = "auto",
        object_model_dir: str | Path | None = None,
        yolo_model_file: str | Path | None = None,
        roboflow_model_id: str | None = None,
        roboflow_api_key: str | None = None,
        roboflow_api_url: str | None = None,
        roboflow_timeout: float = 8.0,
        roboflow_interval: float = 3.0,
        object_confidence: float = DEFAULT_OBJECT_CONFIDENCE,
        object_ignore_labels: str | list[str] | tuple[str, ...] | set[str] = "",
        hand_detection: str = "off",
        vision_ai: str = "auto",
        vision_ai_model: str = "moondream:latest",
        vision_ai_url: str = "http://127.0.0.1:11434",
        vision_ai_timeout: float = 18.0,
        vision_ai_interval: float = 3.5,
    ) -> None:
        self.simulate = simulate
        self.backend = "none"
        self.requested_backend = backend
        self.camera_url = (camera_url or "").strip()
        self.camera_timeout = max(0.2, float(camera_timeout))
        self.camera_flip = _normalize_camera_flip(camera_flip)
        self.camera_preview = _camera_preview_enabled(camera_preview)
        self.camera_preview_title = camera_preview_title or "Iris live camera"
        self.camera_preview_width = max(320, int(camera_preview_width))
        self.camera_preview_height = max(240, int(camera_preview_height))
        self.width = width
        self.height = height
        self.detection_interval = detection_interval
        self.object_detection_interval = max(0.0, float(object_detection_interval))
        self.object_min_area_ratio = object_min_area_ratio
        self.near_object_area_ratio = near_object_area_ratio
        self.object_detection = (object_detection or "auto").lower()
        self.object_model_dir = Path(object_model_dir or Path.home() / ".iris" / "models" / "object_detection").expanduser()
        self.yolo_model_file = str(yolo_model_file or os.getenv("IRIS_YOLO_MODEL_FILE", "")).strip()
        self.roboflow_model_id = str(roboflow_model_id or os.getenv("IRIS_ROBOFLOW_MODEL_ID", "")).strip().strip("/")
        self.roboflow_api_key = str(roboflow_api_key or os.getenv("IRIS_ROBOFLOW_API_KEY", os.getenv("ROBOFLOW_API_KEY", ""))).strip()
        self.roboflow_api_url = str(roboflow_api_url or os.getenv("IRIS_ROBOFLOW_API_URL", ROBOFLOW_DEFAULT_API_URL)).strip().rstrip("/")
        self.roboflow_timeout = max(0.5, float(roboflow_timeout))
        self.roboflow_interval = max(1.0, float(roboflow_interval))
        self.object_confidence = max(0.01, min(0.99, float(object_confidence)))
        self.object_ignore_labels = _default_ignored_object_labels() | _parse_detection_label_set(object_ignore_labels)
        self.hand_detection = (hand_detection or "off").lower()
        self._vision_ai = OllamaVisionAnalyzer(vision_ai, vision_ai_url, vision_ai_model, vision_ai_timeout, vision_ai_interval)
        self._cv2 = None
        self._capture = None
        self._http_camera: HttpCameraSource | None = None
        self._pending_frame = None
        self._picamera2 = None
        self._detector = None
        self._cascades: dict[str, Any] = {}
        self._hands = None
        self._object_net = None
        self._object_detector_kind = "none"
        self._object_detector_name = "none"
        self._last_roboflow_at = 0.0
        self._last_roboflow_objects: list[VisionDetection] = []
        self._roboflow_last_error = ""
        self._motion_model = None
        self._last_target = EyeTarget()
        self._last_scene = VisionScene()
        self._last_frame: Any = None
        self._last_detection_at = 0.0
        self._last_object_detection_at = 0.0
        self._last_named_objects: list[VisionDetection] = []
        self._preview_failed = False
        self._preview_window_ready = False
        self._state_lock = threading.RLock()
        self._background_stop = threading.Event()
        self._background_thread: Optional[threading.Thread] = None
        self._frame_count = 0
        self._dropped_frames = 0
        self._last_frame_at = 0.0
        self._fps_estimate = 0.0
        self._last_analysis_ms = 0.0
        if not simulate:
            self._open(camera_index)
        if self.simulate:
            print("Camera tracking backend: none")
        print(self._vision_ai.startup_status())

    @property
    def scene(self) -> VisionScene:
        with self._state_lock:
            return self._last_scene

    @property
    def target(self) -> EyeTarget:
        with self._state_lock:
            return self._last_target

    def start_background(self, rate_hz: float = 5.0) -> bool:
        if self.simulate or rate_hz <= 0:
            return False
        if self._background_thread is not None and self._background_thread.is_alive():
            return True
        self._background_stop.clear()
        self._background_thread = threading.Thread(target=self._background_loop, args=(float(rate_hz),), daemon=True)
        self._background_thread.start()
        print(f"Camera tracking background loop: {rate_hz:.1f} Hz")
        return True

    def stop_background(self, timeout: float = 1.0) -> None:
        """Signal the background tracking loop to stop and join its thread."""
        self._background_stop.set()
        thread = self._background_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, timeout))
        self._background_thread = None

    def _background_loop(self, rate_hz: float) -> None:
        period = 1.0 / max(0.5, rate_hz)
        while not self._background_stop.is_set():
            started_at = time.monotonic()
            try:
                self._poll_once()
            except Exception as exc:
                self._set_scene(VisionScene(summary=f"camera analysis error: {exc.__class__.__name__}"))
            elapsed = time.monotonic() - started_at
            self._background_stop.wait(max(0.01, period - elapsed))

    def describe_scene(self) -> str:
        if not self.simulate and self._background_thread is None and self.scene.summary in {"camera idle", "camera frame unavailable"}:
            self.poll()
        return self.scene.summary

    def describe_for_prompt(self, user_text: str = "", wait_for_ai: bool = True) -> str:
        summary = self.describe_scene()
        scene = self.scene
        named_objects = [item for item in scene.objects if item.label not in PROMPT_EXCLUDED_OBJECT_LABELS]
        unnamed_objects = [item for item in scene.objects if item.label in {"object", "near_object"}]
        if named_objects:
            details = "; ".join(_format_detection_detail(item) for item in named_objects[:10])
        else:
            details = "no named VOC objects detected in the latest frame"
        if unnamed_objects:
            generic_details = "; ".join(_format_detection_detail(item) for item in unnamed_objects[:6])
        else:
            generic_details = "no large unnamed object regions detected"
        safety = _scene_safety_cues(scene.objects, scene.motion_level)
        light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
        motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
        known_labels = COCO_LABELS if self._object_detector_kind == "yolo" else MOBILENET_SSD_LABELS[1:]
        known_classes = ", ".join(label.replace("_", " ") for label in known_labels)
        detector_names = []
        if self._roboflow_configured():
            detector_names.append(f"Roboflow Universe ({self.roboflow_model_id})")
        if self._object_net is not None:
            detector_names.append(self._object_detector_name)
        status = "loaded" if detector_names else "not loaded"
        detector_name = "; ".join(detector_names) if detector_names else "none"
        if self._roboflow_configured():
            known_classes = f"custom labels returned by Roboflow model {self.roboflow_model_id}; local fallback labels include {known_classes}"
        local_context = (
            "Latest local vision context from Iris's local OpenCV camera pipeline.\n"
            f"Object model status: {status}. Detector: {detector_name}. It can name these classes when loaded: {known_classes}.\n"
            f"Scene summary: {summary}\n"
            f"People and body cues: people={scene.people_count}, faces={scene.face_count}, bodies={scene.body_count}, hands={scene.hand_count}.\n"
            f"Lighting and motion: light={light}, motion={motion}, brightness={scene.brightness:.2f}, motion_level={scene.motion_level:.3f}.\n"
            f"Named object detections: {details}.\n"
            f"Unnamed visual regions: {generic_details}.\n"
            f"Safety cues: {safety}.\n"
            "Use these detections as evidence when answering what Iris can see or when giving advice about visible things. "
            "Only name objects listed in named detections or the AI visual description. "
            "If a label is missing, filtered, ignored, or low confidence, say Iris does not see it clearly. "
            "Call generic regions unknown objects or shapes, and say you are not identifying who a person is."
        )
        ai_context = self._ai_vision_context(user_text, local_context, wait_for_ai)
        if not ai_context:
            return local_context
        return f"{local_context}\n\n{ai_context}"

    def describe_for_online_prompt(self, user_text: str = "") -> str:
        summary = self.describe_scene()
        scene = self.scene
        named_objects = [item for item in scene.objects if item.label not in PROMPT_EXCLUDED_OBJECT_LABELS]
        object_text = ", ".join(_format_detection_detail(item) for item in named_objects[:8]) or "no named objects in the current YOLO/OpenCV frame"
        generic_text = f"{scene.nearby_object_count} nearby unknown regions" if scene.nearby_object_count else "no clear nearby unknown regions"
        safety = _scene_safety_cues(scene.objects, scene.motion_level)
        light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
        motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
        detector = self._object_detector_name if self._object_detector_name != "none" else "no object detector loaded"
        detector_status = "YOLO live preview detections" if self._object_detector_kind == "yolo" else "OpenCV camera detections"
        frame_age = max(0.0, time.monotonic() - self._last_detection_at) if self._last_detection_at else 0.0
        self._vision_ai.describe_in_background(self._latest_frame_jpeg(), user_text, summary)
        ai_result = self._vision_ai.cached_result()
        if self._vision_ai.cached_result_is_recent():
            ai_text = ai_result.text
        elif self._vision_ai.enabled:
            ai_text = "refreshing; do not guess exact object identities beyond the current detections"
        else:
            ai_text = "disabled"
        return (
            "LIVE CAMERA SNAPSHOT FROM THE SAME CAMERA PREVIEW WINDOW. "
            f"Detector: {detector} ({detector_status}), latest frame age about {frame_age:.1f}s. "
            f"Summary: {summary}. "
            f"People: faces={scene.face_count}, bodies={scene.body_count}, people={scene.people_count}, hands={scene.hand_count}. "
            f"Light={light}, motion={motion}. "
            f"Named objects: {object_text}. Unknown regions: {generic_text}. "
            f"Safety cues: {safety}. "
            f"AI vision: {ai_text}. "
            "If faces, bodies, or people are greater than zero, say that a person or face is visible and do not deny seeing the user. "
            "Answer the user's vision question only from this live snapshot, the YOLO detections, and the AI vision description. "
            "If the object is not visible or uncertain, say you are unsure."
        )

    def _open(self, camera_index: int) -> None:
        candidates = self._backend_order()
        errors = []
        for candidate in candidates:
            try:
                if candidate == "picamera2" and self._open_picamera2(camera_index):
                    print("Camera tracking backend: picamera2")
                    return
                if candidate in {"poppy-rest", "http"} and self._open_http_camera(candidate):
                    print(f"Camera tracking backend: {candidate}")
                    return
                if candidate == "opencv" and self._open_opencv(camera_index):
                    print("Camera tracking backend: opencv")
                    return
            except Exception as exc:
                errors.append(f"{candidate}: {exc}")
        if errors:
            print("Camera tracking unavailable: " + "; ".join(errors))
        self.simulate = True

    def _backend_order(self) -> list[str]:
        backend = (self.requested_backend or "auto").lower()
        if backend in {"opencv", "picamera2", "poppy-rest", "http"}:
            return [backend]
        local = ["picamera2", "opencv"] if platform.system().lower() == "linux" else ["opencv"]
        if self.camera_url:
            return ["poppy-rest", *local]
        if platform.system().lower() == "linux":
            return ["picamera2", "opencv"]
        return local

    def _load_detector(self) -> bool:
        import cv2

        self._cv2 = cv2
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
            cascade_path = Path(cv2.data.haarcascades) / file_name
            if not cascade_path.exists():
                continue
            detector = cv2.CascadeClassifier(str(cascade_path))
            if not detector.empty():
                self._cascades[label] = detector
        self._detector = self._cascades.get("face")
        self._motion_model = cv2.createBackgroundSubtractorMOG2(history=90, varThreshold=32, detectShadows=False)
        self._hands = self._create_hands()
        self._object_net = self._load_object_detector()
        return True

    def _load_object_detector(self):
        if self.object_detection == "off":
            return None
        if self._roboflow_configured():
            print(f"Object recognition backend: Roboflow Universe ({self.roboflow_model_id}) with local fallback")
        yolo_model = self._select_yolo_model()
        if yolo_model is not None:
            try:
                net = self._cv2.dnn.readNetFromONNX(str(yolo_model))
                self._object_detector_kind = "yolo"
                self._object_detector_name = f"YOLO ONNX ({yolo_model.name})"
                print(f"Object recognition backend: {self._object_detector_name}")
                return net
            except Exception as exc:
                if self.object_detection == "on":
                    print(f"YOLO object recognition unavailable: {exc}")
        prototxt = self.object_model_dir / "MobileNetSSD_deploy.prototxt"
        model = self.object_model_dir / "MobileNetSSD_deploy.caffemodel"
        if not prototxt.exists() or not model.exists():
            if self.object_detection == "on":
                print(f"Object recognition model missing under {self.object_model_dir}")
            return None
        try:
            net = self._cv2.dnn.readNetFromCaffe(str(prototxt), str(model))
            self._object_detector_kind = "mobilenet_ssd"
            self._object_detector_name = "MobileNet SSD"
            print("Object recognition backend: MobileNet SSD")
            return net
        except Exception as exc:
            if self.object_detection == "on":
                print(f"Object recognition unavailable: {exc}")
            return None

    def _select_yolo_model(self) -> Path | None:
        candidates: list[Path] = []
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

    def _create_hands(self):
        if self.hand_detection == "off":
            return None
        try:
            import mediapipe as mp
        except Exception:
            if self.hand_detection == "on":
                print("Hand tracking unavailable: mediapipe is not installed")
            return None
        return mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def _open_opencv(self, camera_index: int) -> bool:
        if self._detector is None and not self._load_detector():
            return False
        assert self._cv2 is not None
        for api_preference in self._opencv_api_preferences():
            capture = self._cv2.VideoCapture(camera_index, api_preference) if api_preference is not None else self._cv2.VideoCapture(camera_index)
            if not capture.isOpened():
                capture.release()
                continue
            capture.set(self._cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(self._cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if hasattr(self._cv2, "CAP_PROP_BUFFERSIZE"):
                capture.set(self._cv2.CAP_PROP_BUFFERSIZE, 1)
            if self._warm_up_capture(capture):
                self._capture = capture
                self.backend = "opencv"
                self.simulate = False
                return True
            capture.release()
        return False

    def _opencv_api_preferences(self) -> list[int | None]:
        if platform.system().lower() != "windows":
            return [None]
        preferences = [getattr(self._cv2, "CAP_DSHOW", None), getattr(self._cv2, "CAP_MSMF", None), None]
        unique: list[int | None] = []
        for preference in preferences:
            if preference not in unique:
                unique.append(preference)
        return unique

    def _warm_up_capture(self, capture: Any) -> bool:
        for _attempt in range(12):
            ok, frame = capture.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                self._pending_frame = frame
                return True
        return False

    def _open_picamera2(self, camera_index: int) -> bool:
        if self._detector is None and not self._load_detector():
            return False
        from picamera2 import Picamera2

        camera = Picamera2(camera_num=camera_index)
        config = camera.create_preview_configuration(main={"size": (self.width, self.height), "format": "RGB888"})
        camera.configure(config)
        camera.start()
        self._picamera2 = camera
        self.backend = "picamera2"
        self.simulate = False
        return True

    def _open_http_camera(self, backend: str) -> bool:
        if not self.camera_url:
            return False
        if self._detector is None and not self._load_detector():
            return False
        assert self._cv2 is not None
        source = HttpCameraSource(
            self.camera_url,
            self.width,
            self.height,
            self.camera_timeout,
            self._cv2,
            poppy_rest=backend == "poppy-rest",
        )
        frame = source.read()
        if frame is None:
            source.close()
            return False
        self._http_camera = source
        self._pending_frame = frame
        self.backend = backend
        self.simulate = False
        if source.active_url:
            print(f"Poppy camera source: {source.active_url}")
        return True

    def poll(self) -> EyeTarget:
        if self._background_thread is not None:
            return self.target
        return self._poll_once()

    def _poll_once(self) -> EyeTarget:
        if self.simulate or self._cv2 is None:
            self._set_scene(VisionScene(summary="camera unavailable"))
            return EyeTarget()
        now = time.monotonic()
        if now - self._last_detection_at < self.detection_interval:
            return self.target
        self._last_detection_at = now
        frame = self._read_frame()
        if frame is None:
            self._dropped_frames += 1
            target = self._settle_to_center()
            self._set_state(target, VisionScene(summary="camera frame unavailable"))
            return target
        frame = self._apply_camera_transform(frame)
        self._set_latest_frame(frame)
        self._record_frame_stats(now)
        height, width = frame.shape[:2]
        gray = self._frame_to_gray(frame)
        face_rects = self._detect_cascade_rects("face", gray, min_size=(60, 60))
        scene = self._analyze_scene(frame, gray, face_rects)
        self._show_preview(frame, scene)
        if not face_rects:
            target = self._settle_to_center()
            self._set_state(target, scene)
            return target
        left, top, box_width, box_height = max(face_rects, key=lambda item: item[2] * item[3])
        target = EyeTarget((left + box_width * 0.5) / width, (top + box_height * 0.45) / height)
        target = self._smooth(target)
        self._set_state(target, scene)
        self._last_analysis_ms = (time.monotonic() - now) * 1000.0
        return target

    def _record_frame_stats(self, now: float) -> None:
        self._frame_count += 1
        if self._last_frame_at > 0.0:
            delta = now - self._last_frame_at
            if delta > 0:
                instant_fps = 1.0 / delta
                # Exponential moving average keeps the estimate smooth and cheap.
                self._fps_estimate = instant_fps if self._fps_estimate <= 0 else (self._fps_estimate * 0.8 + instant_fps * 0.2)
        self._last_frame_at = now

    def camera_stats(self) -> dict[str, float]:
        """Return live camera throughput stats for diagnostics/status reporting."""
        with self._state_lock:
            return {
                "fps": round(self._fps_estimate, 1),
                "frames": float(self._frame_count),
                "dropped": float(self._dropped_frames),
                "analysis_ms": round(self._last_analysis_ms, 1),
            }

    def _set_state(self, target: EyeTarget, scene: VisionScene) -> None:
        with self._state_lock:
            self._last_target = target
            self._last_scene = scene

    def _set_scene(self, scene: VisionScene) -> None:
        with self._state_lock:
            self._last_scene = scene

    def _set_latest_frame(self, frame: Any) -> None:
        try:
            copied = frame.copy()
        except Exception:
            copied = frame
        with self._state_lock:
            self._last_frame = copied

    def _latest_frame_jpeg(self, max_width: int = 768, quality: int = 82) -> Optional[bytes]:
        if self._cv2 is None:
            return None
        with self._state_lock:
            if self._last_frame is None:
                return None
            try:
                frame = self._last_frame.copy()
            except Exception:
                frame = self._last_frame
        bgr = self._frame_to_bgr(frame)
        height, width = bgr.shape[:2]
        if width > max_width:
            scale = max_width / float(width)
            bgr = self._cv2.resize(bgr, (max_width, max(1, int(height * scale))))
        encode_params = [int(self._cv2.IMWRITE_JPEG_QUALITY), int(max(40, min(95, quality)))]
        ok, encoded = self._cv2.imencode(".jpg", bgr, encode_params)
        if not ok:
            return None
        return bytes(encoded)

    def _ai_vision_context(self, user_text: str, local_context: str, wait_for_ai: bool = True) -> str:
        image_jpeg = self._latest_frame_jpeg()
        if wait_for_ai:
            result = self._vision_ai.describe(image_jpeg, user_text, local_context)
        else:
            result = self._vision_ai.cached_result()
            self._vision_ai.describe_in_background(image_jpeg, user_text, local_context)
        if result.text:
            return (
                f"Open-vocabulary AI vision context from local Ollama model {result.model}:\n"
                f"{result.text}\n"
                "Prefer this AI vision context over fixed MobileNet labels when they conflict, while still saying when uncertain."
            )
        if not wait_for_ai and self._vision_ai.enabled:
            return (
                "Open-vocabulary AI vision is refreshing from the latest camera frame. "
                "Do not guess exact objects beyond the OpenCV detections until the AI vision context is available."
            )
        if result.status in {"disabled", "no current camera frame"}:
            return ""
        if self._vision_ai.mode == "auto":
            return ""
        return f"Open-vocabulary AI vision model status: {result.status}."

    def _analyze_scene(self, frame: Any, gray: Any, face_rects: list[tuple[int, int, int, int]]) -> VisionScene:
        height, width = gray.shape[:2]
        objects: list[VisionDetection] = []

        for rect in face_rects:
            objects.append(self._detection_from_rect("face", rect, width, height, 0.9))
        for rect in self._detect_profile_faces(gray, width):
            if not self._overlaps_any(rect, face_rects, 0.35):
                objects.append(self._detection_from_rect("profile_face", rect, width, height, 0.72))
        for label, min_size, confidence in (("upper_body", (70, 90), 0.64), ("full_body", (70, 130), 0.62)):
            for rect in self._detect_cascade_rects(label, gray, scale_factor=1.05, min_neighbors=4, min_size=min_size):
                objects.append(self._detection_from_rect(label, rect, width, height, confidence))
        for face_rect in face_rects:
            objects.extend(self._detect_face_parts(gray, face_rect, width, height))
        objects.extend(self._detect_hands(frame, width, height))
        named_objects = self._detect_named_objects(frame, width, height)
        objects.extend(named_objects)

        edges = self._cv2.Canny(gray, 60, 150)
        motion_level = self._motion_level(gray, width, height)
        edge_density = float(self._cv2.countNonZero(edges)) / float(max(1, width * height))
        if self.object_detection == "auto" and not named_objects:
            objects.extend(self._detect_near_objects(edges, width, height))

        objects = sorted(objects, key=lambda item: (not item.near, -item.area, item.label))[:18]
        face_count = sum(1 for item in objects if item.label in {"face", "profile_face"})
        body_count = sum(1 for item in objects if item.label in {"upper_body", "full_body"})
        person_count = sum(1 for item in objects if item.label == "person")
        hand_count = sum(1 for item in objects if item.label == "hand")
        nearby_object_count = sum(1 for item in objects if item.near or item.label == "near_object")
        people_count = max(face_count, body_count, person_count)
        brightness = float(gray.mean()) / 255.0
        summary = self._summarize_scene(objects, people_count, face_count, body_count, person_count, hand_count, nearby_object_count, brightness, motion_level)
        return VisionScene(
            objects=objects,
            people_count=people_count,
            face_count=face_count,
            body_count=body_count,
            hand_count=hand_count,
            nearby_object_count=nearby_object_count,
            brightness=brightness,
            motion_level=motion_level,
            edge_density=edge_density,
            summary=summary,
        )

    def _detect_cascade_rects(
        self,
        label: str,
        gray: Any,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (40, 40),
    ) -> list[tuple[int, int, int, int]]:
        detector = self._cascades.get(label)
        if detector is None:
            return []
        rects = detector.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
        return [tuple(int(value) for value in rect) for rect in rects]

    def _detect_profile_faces(self, gray: Any, frame_width: int) -> list[tuple[int, int, int, int]]:
        rects = self._detect_cascade_rects("profile_face", gray, min_neighbors=4, min_size=(55, 55))
        if self._cascades.get("profile_face") is None:
            return rects
        flipped = self._cv2.flip(gray, 1)
        for left, top, box_width, box_height in self._detect_cascade_rects("profile_face", flipped, min_neighbors=4, min_size=(55, 55)):
            rects.append((frame_width - left - box_width, top, box_width, box_height))
        return rects

    def _detect_face_parts(self, gray: Any, face_rect: tuple[int, int, int, int], frame_width: int, frame_height: int) -> list[VisionDetection]:
        left, top, box_width, box_height = face_rect
        detections: list[VisionDetection] = []
        upper_face = gray[top : top + int(box_height * 0.62), left : left + box_width]
        lower_top = top + int(box_height * 0.45)
        lower_face = gray[lower_top : top + box_height, left : left + box_width]
        for eye_left, eye_top, eye_width, eye_height in self._detect_cascade_rects("eye", upper_face, min_neighbors=5, min_size=(14, 14))[:2]:
            detections.append(self._detection_from_rect("eye", (left + eye_left, top + eye_top, eye_width, eye_height), frame_width, frame_height, 0.68))
        for smile_left, smile_top, smile_width, smile_height in self._detect_cascade_rects("smile", lower_face, scale_factor=1.7, min_neighbors=18, min_size=(22, 12))[:1]:
            detections.append(self._detection_from_rect("smile", (left + smile_left, lower_top + smile_top, smile_width, smile_height), frame_width, frame_height, 0.58))
        return detections

    def _detect_named_objects(self, frame: Any, frame_width: int, frame_height: int) -> list[VisionDetection]:
        if self.object_detection == "off":
            return []
        now = time.monotonic()
        if self._last_object_detection_at and now - self._last_object_detection_at < self.object_detection_interval:
            return list(self._last_named_objects)
        bgr = self._frame_to_bgr(frame)
        objects: list[VisionDetection] = []
        objects.extend(self._detect_roboflow_objects(bgr, frame_width, frame_height, now))
        if self._object_net is None:
            self._last_object_detection_at = now
            self._last_named_objects = self._dedupe_named_objects(objects)
            return list(self._last_named_objects)
        if self._object_detector_kind == "yolo":
            objects.extend(self._detect_yolo_objects(bgr, frame_width, frame_height))
            self._last_object_detection_at = now
            self._last_named_objects = self._dedupe_named_objects(objects)
            return list(self._last_named_objects)
        blob = self._cv2.dnn.blobFromImage(bgr, 0.007843, (300, 300), 127.5)
        self._object_net.setInput(blob)
        detections = self._object_net.forward()
        objects: list[VisionDetection] = []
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
            objects.append(self._detection_from_rect(MOBILENET_SSD_LABELS[class_id], (left, top, box_width, box_height), frame_width, frame_height, confidence))
        self._last_object_detection_at = now
        self._last_named_objects = self._dedupe_named_objects(objects)
        return list(self._last_named_objects)

    def _detect_roboflow_objects(self, bgr: Any, frame_width: int, frame_height: int, now: float) -> list[VisionDetection]:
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
            if self.roboflow_api_key:
                message = message.replace(self.roboflow_api_key, "***")
            if message != self._roboflow_last_error and self.object_detection == "on":
                print(f"Roboflow Universe object recognition unavailable: {message}")
            self._roboflow_last_error = message
        return list(self._last_roboflow_objects)

    def _roboflow_endpoint(self) -> str:
        endpoint = self.roboflow_model_id if self.roboflow_model_id.startswith(("http://", "https://")) else f"{self.roboflow_api_url}/{self.roboflow_model_id}"
        query = urllib.parse.urlencode({"api_key": self.roboflow_api_key, "confidence": int(max(1, min(99, self.object_confidence * 100)))})
        separator = "&" if "?" in endpoint else "?"
        return f"{endpoint}{separator}{query}"

    def _parse_roboflow_predictions(self, payload: Any, frame_width: int, frame_height: int) -> list[VisionDetection]:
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
        objects: list[VisionDetection] = []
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
            objects.append(self._detection_from_rect(label, (left, top, width, height), frame_width, frame_height, confidence))
        return objects

    def _detect_yolo_objects(self, bgr: Any, frame_width: int, frame_height: int) -> list[VisionDetection]:
        blob = self._cv2.dnn.blobFromImage(bgr, 1 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False)
        self._object_net.setInput(blob)
        output = self._object_net.forward()
        rows = self._yolo_rows(output)
        if rows.size == 0:
            return []
        boxes: list[list[int]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        feature_count = int(rows.shape[1])
        has_objectness = feature_count > len(COCO_LABELS) + 4
        class_offset = 5 if has_objectness else 4
        class_count = min(len(COCO_LABELS), feature_count - class_offset)
        if class_count <= 0:
            return []
        for row in rows:
            class_scores = row[class_offset : class_offset + class_count]
            class_id = int(np.argmax(class_scores))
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
        objects: list[VisionDetection] = []
        for index in np.array(indices).flatten()[:10]:
            objects.append(self._detection_from_rect(COCO_LABELS[class_ids[int(index)]], tuple(boxes[int(index)]), frame_width, frame_height, scores[int(index)]))
        return objects

    def _yolo_rows(self, output: Any) -> np.ndarray:
        array = output[0] if isinstance(output, (list, tuple)) else output
        rows = np.asarray(array, dtype=np.float32)
        rows = np.squeeze(rows)
        if rows.ndim != 2:
            return np.empty((0, 0), dtype=np.float32)
        if rows.shape[0] <= len(COCO_LABELS) + 8 and rows.shape[1] > rows.shape[0]:
            rows = rows.T
        return rows

    def _dedupe_named_objects(self, objects: list[VisionDetection]) -> list[VisionDetection]:
        kept: list[VisionDetection] = []
        for item in sorted(objects, key=lambda detection: detection.confidence, reverse=True):
            if not self._plausible_named_object(item):
                continue
            if any(item.label == other.label and self._normalized_iou(item, other) > 0.42 for other in kept):
                continue
            kept.append(item)
        return kept[:10]

    def _plausible_named_object(self, item: VisionDetection) -> bool:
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

    def _detect_hands(self, frame: Any, frame_width: int, frame_height: int) -> list[VisionDetection]:
        if self._hands is None:
            return []
        rgb = self._frame_to_rgb(frame)
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return []
        detections: list[VisionDetection] = []
        for hand in result.multi_hand_landmarks[:2]:
            min_x = max(0.0, min(point.x for point in hand.landmark))
            max_x = min(1.0, max(point.x for point in hand.landmark))
            min_y = max(0.0, min(point.y for point in hand.landmark))
            max_y = min(1.0, max(point.y for point in hand.landmark))
            left = int(min_x * frame_width)
            top = int(min_y * frame_height)
            box_width = max(1, int((max_x - min_x) * frame_width))
            box_height = max(1, int((max_y - min_y) * frame_height))
            detections.append(self._detection_from_rect("hand", (left, top, box_width, box_height), frame_width, frame_height, 0.74))
        return detections

    def _detect_near_objects(self, edges: Any, frame_width: int, frame_height: int) -> list[VisionDetection]:
        kernel = self._cv2.getStructuringElement(self._cv2.MORPH_RECT, (5, 5))
        closed = self._cv2.morphologyEx(edges, self._cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _hierarchy = self._cv2.findContours(closed, self._cv2.RETR_EXTERNAL, self._cv2.CHAIN_APPROX_SIMPLE)
        detections: list[VisionDetection] = []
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
            detections.append(self._detection_from_rect(label, (left, top, box_width, box_height), frame_width, frame_height, confidence, area_ratio))
        return sorted(detections, key=lambda item: item.area, reverse=True)[:6]

    def _motion_level(self, gray: Any, frame_width: int, frame_height: int) -> float:
        if self._motion_model is None:
            return 0.0
        mask = self._motion_model.apply(gray)
        _threshold_value, mask = self._cv2.threshold(mask, 200, 255, self._cv2.THRESH_BINARY)
        return float(self._cv2.countNonZero(mask)) / float(max(1, frame_width * frame_height))

    def _detection_from_rect(
        self,
        label: str,
        rect: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
        confidence: float,
        contour_area_ratio: float | None = None,
    ) -> VisionDetection:
        left, top, box_width, box_height = rect
        area = contour_area_ratio if contour_area_ratio is not None else float(box_width * box_height) / float(max(1, frame_width * frame_height))
        return VisionDetection(
            label=label,
            x=float(left) / frame_width,
            y=float(top) / frame_height,
            width=float(box_width) / frame_width,
            height=float(box_height) / frame_height,
            confidence=confidence,
            area=area,
            zone=self._zone_for_rect(left, top, box_width, box_height, frame_width, frame_height),
            near=area >= self.near_object_area_ratio or label == "near_object",
        )

    def _zone_for_rect(self, left: int, top: int, box_width: int, box_height: int, frame_width: int, frame_height: int) -> str:
        center_x = (left + box_width * 0.5) / max(1, frame_width)
        center_y = (top + box_height * 0.5) / max(1, frame_height)
        horizontal = "left" if center_x < 0.38 else "right" if center_x > 0.62 else "center"
        vertical = "upper" if center_y < 0.36 else "lower" if center_y > 0.66 else "middle"
        return horizontal if vertical == "middle" else f"{vertical}_{horizontal}"

    def _overlaps_any(self, rect: tuple[int, int, int, int], others: list[tuple[int, int, int, int]], threshold: float) -> bool:
        return any(self._intersection_over_union(rect, other) >= threshold for other in others)

    def _normalized_iou(self, detection_a: VisionDetection, detection_b: VisionDetection) -> float:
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
        objects: list[VisionDetection],
        people_count: int,
        face_count: int,
        body_count: int,
        person_count: int,
        hand_count: int,
        nearby_object_count: int,
        brightness: float,
        motion_level: float,
    ) -> str:
        parts: list[str] = []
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

    def _read_frame(self) -> Optional[Any]:
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            return frame
        if self.backend == "picamera2" and self._picamera2 is not None:
            return self._picamera2.capture_array()
        if self.backend in {"poppy-rest", "http"} and self._http_camera is not None:
            return self._http_camera.read()
        if self._capture is not None:
            ok, frame = self._capture.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                return frame
        return None

    def _apply_camera_transform(self, frame: Any) -> Any:
        if self.camera_flip == "none" or self._cv2 is None:
            return frame
        flip_code = {"horizontal": 1, "vertical": 0, "rotate-180": -1}.get(self.camera_flip)
        if flip_code is None:
            return frame
        return self._cv2.flip(frame, flip_code)

    def _show_preview(self, frame: Any, scene: VisionScene | None = None) -> None:
        if not self.camera_preview or self._cv2 is None or self._preview_failed:
            return
        try:
            bgr = self._frame_to_bgr(frame)
            height, width = bgr.shape[:2]
            scale = min(self.camera_preview_width / float(width), self.camera_preview_height / float(height))
            if scale > 0 and abs(scale - 1.0) > 0.05:
                bgr = self._cv2.resize(bgr, (max(1, int(width * scale)), max(1, int(height * scale))))
            if scene is not None:
                self._draw_preview_overlay(bgr, scene)
            if not self._preview_window_ready:
                self._cv2.namedWindow(self.camera_preview_title, getattr(self._cv2, "WINDOW_NORMAL", 0))
                self._cv2.resizeWindow(self.camera_preview_title, bgr.shape[1], bgr.shape[0])
                self._preview_window_ready = True
            self._cv2.imshow(self.camera_preview_title, bgr)
            self._cv2.waitKey(1)
        except Exception as exc:
            self._preview_failed = True
            print(f"Camera preview unavailable: {exc}")

    def _draw_preview_overlay(self, frame: Any, scene: VisionScene) -> None:
        height, width = frame.shape[:2]
        for item in scene.objects[:16]:
            left = int(item.x * width)
            top = int(item.y * height)
            box_width = max(1, int(item.width * width))
            box_height = max(1, int(item.height * height))
            color = self._preview_color(item)
            thickness = 2 if item.near else 1
            self._cv2.rectangle(frame, (left, top), (left + box_width, top + box_height), color, thickness)
            label = f"{item.label.replace('_', ' ')} {int(item.confidence * 100)}%"
            if item.near:
                label = f"NEAR {label}"
            self._draw_preview_label(frame, label, left, max(18, top - 6), color)

        detector_names = []
        if self._roboflow_configured():
            detector_names.append(f"Roboflow {self.roboflow_model_id}")
        if self._object_net is not None:
            detector_names.append(self._object_detector_name)
        detector = " + ".join(detector_names) if detector_names else "vision only"
        light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
        motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
        safety = _scene_safety_cues(scene.objects, scene.motion_level)
        lines = [
            f"Iris vision | {detector}",
            f"people {scene.people_count} | objects {len(scene.objects)} | light {light} | motion {motion}",
        ]
        lines.extend(_wrap_preview_text(scene.summary, 78)[:2])
        if safety != "none":
            lines.extend(_wrap_preview_text(f"Safety: {safety}", 78)[:2])
        self._draw_preview_panel(frame, lines)

    def _preview_color(self, item: VisionDetection) -> tuple[int, int, int]:
        label = item.label.lower()
        if item.near:
            return (70, 90, 245)
        if label in {"face", "profile_face", "person", "upper_body", "full_body", "hand"}:
            return (80, 220, 120)
        if any(token in label for token in ("car", "truck", "bus", "train", "vehicle", "knife", "fire", "smoke")):
            return (70, 170, 255)
        return (220, 190, 80)

    def _draw_preview_label(self, frame: Any, text: str, left: int, baseline: int, color: tuple[int, int, int]) -> None:
        font = self._cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.46
        thickness = 1
        (text_width, text_height), _baseline = self._cv2.getTextSize(text, font, scale, thickness)
        frame_height, frame_width = frame.shape[:2]
        x = max(0, min(left, frame_width - text_width - 8))
        y = max(text_height + 6, min(baseline, frame_height - 6))
        self._cv2.rectangle(frame, (x, y - text_height - 6), (x + text_width + 8, y + 4), (14, 18, 22), -1)
        self._cv2.rectangle(frame, (x, y - text_height - 6), (x + text_width + 8, y + 4), color, 1)
        self._cv2.putText(frame, text, (x + 4, y - 3), font, scale, (245, 245, 245), thickness, self._cv2.LINE_AA)

    def _draw_preview_panel(self, frame: Any, lines: list[str]) -> None:
        if not lines:
            return
        font = self._cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        thickness = 1
        sizes = [self._cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
        panel_width = min(frame.shape[1] - 20, max((size[0] for size in sizes), default=0) + 20)
        panel_height = 16 + len(lines) * 20
        self._cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (14, 18, 22), -1)
        self._cv2.rectangle(frame, (10, 10), (10 + panel_width, 10 + panel_height), (80, 220, 210), 1)
        for index, line in enumerate(lines):
            color = (245, 245, 245) if index == 0 else (210, 220, 215)
            self._cv2.putText(frame, line[:96], (20, 34 + index * 20), font, scale, color, thickness, self._cv2.LINE_AA)

    def _frame_to_gray(self, frame: Any) -> Any:
        assert self._cv2 is not None
        if len(frame.shape) == 2:
            return frame
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2GRAY)
        if self.backend == "picamera2":
            return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2GRAY)
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)

    def _frame_to_bgr(self, frame: Any) -> Any:
        assert self._cv2 is not None
        if len(frame.shape) == 2:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2BGR)
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2BGR)
        if self.backend == "picamera2":
            return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR)
        return frame

    def _frame_to_rgb(self, frame: Any) -> Any:
        assert self._cv2 is not None
        if len(frame.shape) == 2:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_GRAY2RGB)
        channels = frame.shape[2]
        if channels == 4:
            return self._cv2.cvtColor(frame, self._cv2.COLOR_BGRA2RGB)
        if self.backend == "picamera2":
            return frame
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)

    def _smooth(self, target: EyeTarget) -> EyeTarget:
        alpha = 0.35
        last_target = self.target
        return EyeTarget(
            last_target.x + (target.x - last_target.x) * alpha,
            last_target.y + (target.y - last_target.y) * alpha,
        )

    def _settle_to_center(self) -> EyeTarget:
        return self._smooth(EyeTarget())

    def close(self) -> None:
        if self._background_thread is not None:
            self._background_stop.set()
            self._background_thread.join(timeout=1.0)
        if self._capture is not None:
            self._capture.release()
        if self._http_camera is not None:
            self._http_camera.close()
        if self._picamera2 is not None:
            self._picamera2.stop()
            self._picamera2.close()
        if self._hands is not None:
            self._hands.close()
        if self.camera_preview and self._cv2 is not None and not self._preview_failed:
            try:
                self._cv2.destroyWindow(self.camera_preview_title)
            except Exception:
                pass


class HttpCameraSource:
    """Read still frames or stream frames from a Poppy/HTTP camera endpoint."""

    def __init__(self, url: str, width: int, height: int, timeout: float, cv2_module: Any, poppy_rest: bool = False) -> None:
        self.url = (url or "").strip().rstrip("/")
        self.width = int(width)
        self.height = int(height)
        self.timeout = float(timeout)
        self._cv2 = cv2_module
        self._capture = None
        self._active_url = ""
        self._candidates = _camera_url_candidates(self.url, poppy_rest)

    @property
    def active_url(self) -> str:
        return self._active_url

    def read(self) -> Optional[Any]:
        if self._capture is not None:
            ok, frame = self._capture.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                return frame
            self._capture.release()
            self._capture = None
        candidates = [self._active_url] if self._active_url else []
        candidates.extend(url for url in self._candidates if url != self._active_url)
        for url in candidates:
            frame = self._read_one(url)
            if frame is not None:
                self._active_url = url
                return self._resize_frame(frame)
        return None

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _read_one(self, url: str) -> Optional[Any]:
        if _looks_like_stream_url(url):
            frame = self._read_stream(url)
            if frame is not None:
                return frame
        request = urllib.request.Request(url, headers={"Accept": "image/jpeg,image/png,application/json,*/*"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                raw = response.read(12_000_000)
        except (urllib.error.URLError, TimeoutError, OSError):
            return None
        return self._decode_payload(raw, content_type, url)

    def _read_stream(self, url: str) -> Optional[Any]:
        if self._capture is None:
            capture = self._cv2.VideoCapture(url)
            if not capture.isOpened():
                capture.release()
                return None
            self._capture = capture
        ok, frame = self._capture.read()
        if ok and frame is not None and getattr(frame, "size", 0):
            return frame
        return None

    def _decode_payload(self, raw: bytes, content_type: str, url: str) -> Optional[Any]:
        if not raw:
            return None
        if "image" in content_type.lower() or raw.startswith(b"\xff\xd8") or raw.startswith(b"\x89PNG"):
            return self._decode_image_bytes(raw)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return self._decode_image_bytes(raw)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return self._decode_image_bytes(raw)
        return self._decode_json_frame(payload, url)

    def _decode_image_bytes(self, raw: bytes) -> Optional[Any]:
        array = np.frombuffer(raw, dtype=np.uint8)
        frame = self._cv2.imdecode(array, self._cv2.IMREAD_COLOR)
        if frame is None or not getattr(frame, "size", 0):
            return None
        return frame

    def _decode_json_frame(self, payload: Any, url: str) -> Optional[Any]:
        value = _extract_camera_value(payload)
        if isinstance(value, str):
            return self._decode_string_frame(value, url)
        if isinstance(value, list):
            return self._decode_array_frame(value)
        if isinstance(value, dict):
            data = _extract_camera_value(value)
            if isinstance(data, str):
                return self._decode_string_frame(data, url)
            if isinstance(data, list):
                return self._decode_array_frame(data)
        return None

    def _decode_string_frame(self, value: str, url: str) -> Optional[Any]:
        text = value.strip()
        if not text:
            return None
        if text.startswith("http://") or text.startswith("https://") or text.startswith("/"):
            return self._read_one(urllib.parse.urljoin(url, text))
        if "," in text and text.lower().startswith("data:image"):
            text = text.split(",", 1)[1]
        try:
            return self._decode_image_bytes(base64.b64decode(text, validate=False))
        except Exception:
            return None

    def _decode_array_frame(self, value: list[Any]) -> Optional[Any]:
        try:
            array = np.asarray(value, dtype=np.uint8)
        except Exception:
            return None
        if array.size == 0:
            return None
        if array.ndim == 1:
            frame = self._reshape_flat_array(array)
            return frame
        if array.ndim in {2, 3}:
            return array
        return None

    def _resize_frame(self, frame: Any) -> Any:
        if frame is None or self.width <= 0 or self.height <= 0:
            return frame
        height, width = frame.shape[:2]
        if width == self.width and height == self.height:
            return frame
        return self._cv2.resize(frame, (self.width, self.height))

    def _reshape_flat_array(self, array: Any) -> Optional[Any]:
        pixels = max(1, self.width * self.height)
        if array.size == pixels:
            return array.reshape((self.height, self.width))
        if array.size == pixels * 3:
            return array.reshape((self.height, self.width, 3))
        if array.size == pixels * 4:
            return array.reshape((self.height, self.width, 4))
        return None


def _normalize_camera_flip(value: str) -> str:
    normalized = (value or "none").strip().lower().replace("_", "-")
    aliases = {"both": "rotate-180", "180": "rotate-180", "upside-down": "rotate-180", "inverted": "rotate-180"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"none", "horizontal", "vertical", "rotate-180"}:
        return "none"
    return normalized


def _camera_preview_enabled(value: str) -> bool:
    return (value or "off").strip().lower() in {"1", "true", "yes", "on", "show"}


def _camera_url_candidates(url: str, poppy_rest: bool) -> list[str]:
    if not url:
        return []
    candidates = [url]
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or ""
    if poppy_rest or path in {"", "/"}:
        base = url.rstrip("/")
        candidates.extend(
            f"{base}{path}"
            for path in (
                "/sensors/camera/frame.png",
                "/sensors/camera/registers/frame/value.json",
                "/sensors/camera/registers/image/value.json",
                "/sensors/camera/registers/last_frame/value.json",
                "/sensors/camera/frame.jpg",
                "/sensors/camera/image.jpg",
                "/camera/frame.jpg",
                "/camera/snapshot.jpg",
                "/snapshot.jpg",
                "/image.jpg",
                "/video_feed",
                "/stream.mjpg",
                "/mjpg/video.mjpg",
            )
        )
    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in unique:
            unique.append(candidate)
    return unique


def _looks_like_stream_url(url: str) -> bool:
    lowered = url.lower()
    return any(token in lowered for token in ("mjpg", "mjpeg", "video_feed", "stream"))


def _extract_camera_value(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    for key in ("value", "frame", "image", "last_frame", "data", "result"):
        if key in payload:
            return payload[key]
    if {"width", "height", "data"}.issubset(payload):
        return payload["data"]
    return payload


def _format_object_counts(objects: list[VisionDetection], limit: int) -> list[str]:
    counts: dict[str, int] = {}
    ordered_labels: list[str] = []
    for item in objects:
        label = item.label.replace("_", " ")
        if label not in counts:
            ordered_labels.append(label)
            counts[label] = 0
        counts[label] += 1
    return [_format_count(label, counts[label]) for label in ordered_labels[:limit]]


def _format_detection_detail(item: VisionDetection) -> str:
    label = item.label.replace("_", " ")
    proximity = "near " if item.near and not label.startswith("near ") else ""
    return f"{proximity}{label} at {item.zone}, confidence {item.confidence:.2f}, area {item.area:.2f}"


def _normalize_detection_label(label: str) -> str:
    cleaned = "_".join((label or "").strip().lower().replace("-", " ").split())
    return cleaned[:64]


def _default_ignored_object_labels() -> set[str]:
    if os.getenv("IRIS_OBJECT_ALLOW_BICYCLES", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return set()
    return set(DEFAULT_IGNORED_OBJECT_LABELS)


def _parse_detection_label_set(value: str | list[str] | tuple[str, ...] | set[str]) -> set[str]:
    if isinstance(value, str):
        raw_labels = value.replace(";", ",").split(",")
    else:
        raw_labels = list(value)
    labels: set[str] = set()
    for raw_label in raw_labels:
        label = _normalize_detection_label(str(raw_label))
        if not label:
            continue
        labels.add(label)
        if label.endswith("s") and len(label) > 3:
            labels.add(label[:-1])
    return labels


def _scene_safety_cues(objects: list[VisionDetection], motion_level: float) -> str:
    cues: list[str] = []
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


def _wrap_preview_text(text: str, limit: int) -> list[str]:
    words = (text or "").replace("\n", " ").split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word[:limit]
    if current:
        lines.append(current)
    return lines or [""]


def _format_count(label: str, count: int) -> str:
    if count == 1:
        return label
    if label.endswith("s"):
        return f"{count} {label}"
    return f"{count} {label}s"