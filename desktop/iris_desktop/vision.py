from __future__ import annotations

import platform
import threading
import time
from pathlib import Path
from typing import Any, Optional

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

SUMMARY_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "person", "eye", "smile", "hand", "object", "near_object"}
PROMPT_EXCLUDED_OBJECT_LABELS = {"face", "profile_face", "upper_body", "full_body", "eye", "smile", "hand", "object", "near_object"}


class CameraTracker:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        simulate: bool = False,
        backend: str = "auto",
        detection_interval: float = 0.08,
        object_detection_interval: float = 0.75,
        object_min_area_ratio: float = 0.025,
        near_object_area_ratio: float = 0.12,
        object_detection: str = "auto",
        object_model_dir: str | Path | None = None,
        object_confidence: float = 0.35,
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
        self.width = width
        self.height = height
        self.detection_interval = detection_interval
        self.object_detection_interval = max(0.0, float(object_detection_interval))
        self.object_min_area_ratio = object_min_area_ratio
        self.near_object_area_ratio = near_object_area_ratio
        self.object_detection = (object_detection or "auto").lower()
        self.object_model_dir = Path(object_model_dir or Path.home() / ".iris" / "models" / "object_detection").expanduser()
        self.object_confidence = object_confidence
        self.hand_detection = (hand_detection or "off").lower()
        self._vision_ai = OllamaVisionAnalyzer(vision_ai, vision_ai_url, vision_ai_model, vision_ai_timeout, vision_ai_interval)
        self._cv2 = None
        self._capture = None
        self._pending_frame = None
        self._picamera2 = None
        self._detector = None
        self._cascades: dict[str, Any] = {}
        self._hands = None
        self._object_net = None
        self._motion_model = None
        self._last_target = EyeTarget()
        self._last_scene = VisionScene()
        self._last_frame: Any = None
        self._last_detection_at = 0.0
        self._last_object_detection_at = 0.0
        self._last_named_objects: list[VisionDetection] = []
        self._state_lock = threading.RLock()
        self._background_stop = threading.Event()
        self._background_thread: Optional[threading.Thread] = None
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
        status = "loaded" if self._object_net is not None else "not loaded"
        light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
        motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
        known_classes = ", ".join(label.replace("_", " ") for label in MOBILENET_SSD_LABELS[1:])
        local_context = (
            "Latest local vision context from Iris's local OpenCV camera pipeline.\n"
            f"Object model status: {status}. MobileNet SSD can only name these classes when loaded: {known_classes}.\n"
            f"Scene summary: {summary}\n"
            f"People and body cues: people={scene.people_count}, faces={scene.face_count}, bodies={scene.body_count}, hands={scene.hand_count}.\n"
            f"Lighting and motion: light={light}, motion={motion}, brightness={scene.brightness:.2f}, motion_level={scene.motion_level:.3f}.\n"
            f"Named object detections: {details}.\n"
            f"Unnamed visual regions: {generic_details}.\n"
            "Use these detections as evidence when answering what Iris can see or when giving advice about visible things. "
            "Only name objects listed in named detections, call generic regions unknown objects or shapes, and say you are not identifying who a person is."
        )
        ai_context = self._ai_vision_context(user_text, local_context, wait_for_ai)
        if not ai_context:
            return local_context
        return f"{local_context}\n\n{ai_context}"

    def describe_for_online_prompt(self, user_text: str = "") -> str:
        summary = self.describe_scene()
        scene = self.scene
        named_objects = [item for item in scene.objects if item.label not in PROMPT_EXCLUDED_OBJECT_LABELS]
        object_text = ", ".join(_format_detection_detail(item) for item in named_objects[:4]) or "no named objects"
        generic_text = f"{scene.nearby_object_count} nearby unknown regions" if scene.nearby_object_count else "no clear nearby unknown regions"
        light = "bright" if scene.brightness > 0.62 else "dim" if scene.brightness < 0.28 else "moderate"
        motion = "high" if scene.motion_level > 0.12 else "some" if scene.motion_level > 0.035 else "low"
        self._vision_ai.describe_in_background(self._latest_frame_jpeg(), user_text, summary)
        ai_result = self._vision_ai.cached_result()
        if self._vision_ai.cached_result_is_recent():
            ai_text = ai_result.text
        elif self._vision_ai.enabled:
            ai_text = "refreshing; do not guess exact object identities beyond the current detections"
        else:
            ai_text = "disabled"
        return (
            "LIVE CAMERA SNAPSHOT. "
            f"Summary: {summary}. "
            f"People: faces={scene.face_count}, bodies={scene.body_count}, people={scene.people_count}, hands={scene.hand_count}. "
            f"Light={light}, motion={motion}. "
            f"Named objects: {object_text}. Unknown regions: {generic_text}. "
            f"AI vision: {ai_text}. "
            "Answer the user's vision question only from this snapshot. If the object is not visible or uncertain, say you are unsure."
        )

    def _open(self, camera_index: int) -> None:
        candidates = self._backend_order()
        errors = []
        for candidate in candidates:
            try:
                if candidate == "picamera2" and self._open_picamera2(camera_index):
                    print("Camera tracking backend: picamera2")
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
        if backend in {"opencv", "picamera2"}:
            return [backend]
        if platform.system().lower() == "linux":
            return ["picamera2", "opencv"]
        return ["opencv"]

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
        prototxt = self.object_model_dir / "MobileNetSSD_deploy.prototxt"
        model = self.object_model_dir / "MobileNetSSD_deploy.caffemodel"
        if not prototxt.exists() or not model.exists():
            if self.object_detection == "on":
                print(f"Object recognition model missing under {self.object_model_dir}")
            return None
        try:
            net = self._cv2.dnn.readNetFromCaffe(str(prototxt), str(model))
            print("Object recognition backend: MobileNet SSD")
            return net
        except Exception as exc:
            if self.object_detection == "on":
                print(f"Object recognition unavailable: {exc}")
            return None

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
            target = self._settle_to_center()
            self._set_state(target, VisionScene(summary="camera frame unavailable"))
            return target
        self._set_latest_frame(frame)
        height, width = frame.shape[:2]
        gray = self._frame_to_gray(frame)
        face_rects = self._detect_cascade_rects("face", gray, min_size=(60, 60))
        scene = self._analyze_scene(frame, gray, face_rects)
        if not face_rects:
            target = self._settle_to_center()
            self._set_state(target, scene)
            return target
        left, top, box_width, box_height = max(face_rects, key=lambda item: item[2] * item[3])
        target = EyeTarget((left + box_width * 0.5) / width, (top + box_height * 0.45) / height)
        target = self._smooth(target)
        self._set_state(target, scene)
        return target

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
        objects.extend(self._detect_named_objects(frame, width, height))

        edges = self._cv2.Canny(gray, 60, 150)
        motion_level = self._motion_level(gray, width, height)
        edge_density = float(self._cv2.countNonZero(edges)) / float(max(1, width * height))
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
        if self._object_net is None:
            return []
        now = time.monotonic()
        if self._last_object_detection_at and now - self._last_object_detection_at < self.object_detection_interval:
            return list(self._last_named_objects)
        bgr = self._frame_to_bgr(frame)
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

    def _dedupe_named_objects(self, objects: list[VisionDetection]) -> list[VisionDetection]:
        kept: list[VisionDetection] = []
        for item in sorted(objects, key=lambda detection: detection.confidence, reverse=True):
            if any(item.label == other.label and self._normalized_iou(item, other) > 0.42 for other in kept):
                continue
            kept.append(item)
        return kept[:10]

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
        return f"I see {', '.join(parts)}{focus}; light is {light}; motion is {motion}."

    def _read_frame(self) -> Optional[Any]:
        if self.backend == "picamera2" and self._picamera2 is not None:
            return self._picamera2.capture_array()
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            return frame
        if self._capture is not None:
            ok, frame = self._capture.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                return frame
        return None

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
        if self._picamera2 is not None:
            self._picamera2.stop()
            self._picamera2.close()
        if self._hands is not None:
            self._hands.close()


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


def _format_count(label: str, count: int) -> str:
    if count == 1:
        return label
    if label.endswith("s"):
        return f"{count} {label}"
    return f"{count} {label}s"