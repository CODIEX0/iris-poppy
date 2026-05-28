import { useCallback, useEffect, useRef, useState, type MutableRefObject } from "react";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "@tensorflow/tfjs";

import type { VisionDetection, VisionMetrics } from "../lib/types";
import { detectRoboflowVision, fetchRoboflowVisionStatus, type RoboflowVisionFrame } from "../lib/api";
import { createYoloDetector, type YoloDetector } from "../lib/yolo";

type VisionStatus = "idle" | "loading" | "ready" | "detecting" | "error";

const DEFAULT_METRICS: VisionMetrics = {
  detector: "YOLOv26 ONNX",
  summary: "Camera idle.",
  lighting: "unknown",
  motion: "unknown",
  brightness: 0,
  motionLevel: 0,
  frameSize: "0x0"
};

const ROBOFLOW_INTERVAL_MS = 2600;
const TRAFFIC_SAFETY_LABELS = new Set(["bicycle", "bus", "car", "forklift", "motorbike", "motorcycle", "scooter", "train", "truck", "van", "vehicle"]);
const DANGER_SAFETY_LABELS = new Set(["fire", "flame", "smoke", "knife", "scissors", "weapon"]);

export function useCameraVision() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const roboflowCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previousFrameRef = useRef<Uint8Array | null>(null);
  const yoloModelRef = useRef<YoloDetector | null>(null);
  const cocoModelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const roboflowEnabledRef = useRef(false);
  const roboflowCheckedRef = useRef(false);
  const roboflowLastAtRef = useRef(0);
  const detectorNameRef = useRef(DEFAULT_METRICS.detector);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<number | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [status, setStatus] = useState<VisionStatus>("idle");
  const [error, setError] = useState("");
  const [detections, setDetections] = useState<VisionDetection[]>([]);
  const [metrics, setMetrics] = useState<VisionMetrics>(DEFAULT_METRICS);

  const detect = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      return;
    }
    const width = video.videoWidth || 1;
    const height = video.videoHeight || 1;
    let nextDetections: VisionDetection[] = [];
    if (yoloModelRef.current) {
      nextDetections = await yoloModelRef.current.detect(video);
    } else if (cocoModelRef.current) {
      const predictions = await cocoModelRef.current.detect(video, 12, 0.52);
      nextDetections = predictions.map((prediction, index) => {
        const bbox = prediction.bbox as [number, number, number, number];
        const area = Math.min(1, Math.max(0, (bbox[2] * bbox[3]) / (width * height)));
        return {
          id: `${prediction.class}-${index}-${Math.round(prediction.score * 100)}`,
          label: prediction.class,
          score: prediction.score,
          bbox,
          zone: zoneForBox(bbox, width, height),
          area,
          near: area > 0.18
        };
      });
    } else {
      return;
    }
    if (roboflowEnabledRef.current && Date.now() - roboflowLastAtRef.current >= ROBOFLOW_INTERVAL_MS) {
      const frame = captureRoboflowFrame(video, roboflowCanvasRef);
      if (frame) {
        roboflowLastAtRef.current = Date.now();
        try {
          const roboflowDetections = await detectRoboflowVision(frame);
          if (roboflowDetections.length) {
            nextDetections = mergeDetections(roboflowDetections, nextDetections);
            detectorNameRef.current = `${detectorNameRef.current} + Roboflow Universe`;
          }
        } catch {
          roboflowEnabledRef.current = false;
        }
      }
    }
    const nextMetrics = analyzeFrame(video, analysisCanvasRef, previousFrameRef, nextDetections, detectorNameRef.current);
    setDetections(nextDetections);
    setMetrics(nextMetrics);
    setStatus("detecting");
  }, []);

  const start = useCallback(async () => {
    try {
      setError("");
      setStatus("loading");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      if (!roboflowCheckedRef.current) {
        try {
          const status = await fetchRoboflowVisionStatus();
          roboflowEnabledRef.current = Boolean(status.configured);
        } catch {
          roboflowEnabledRef.current = false;
        }
        roboflowCheckedRef.current = true;
      }
      if (!yoloModelRef.current && !cocoModelRef.current) {
        try {
          yoloModelRef.current = await createYoloDetector();
          detectorNameRef.current = yoloModelRef.current.detector;
        } catch {
          cocoModelRef.current = await cocoSsd.load({ base: "lite_mobilenet_v2" });
          detectorNameRef.current = "COCO-SSD lite_mobilenet_v2";
        }
      }
      setEnabled(true);
      setStatus("ready");
      await detect();
      intervalRef.current = window.setInterval(() => {
        void detect();
      }, 900);
    } catch (caught) {
      setStatus("error");
      setEnabled(false);
      setError(caught instanceof Error ? caught.message : "Camera unavailable");
    }
  }, [detect]);

  const stop = useCallback(() => {
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setEnabled(false);
    setStatus("idle");
    setDetections([]);
    setMetrics(DEFAULT_METRICS);
    previousFrameRef.current = null;
    roboflowLastAtRef.current = 0;
  }, []);

  useEffect(() => stop, [stop]);

  return { videoRef, enabled, status, error, detections, metrics, start, stop };
}

function analyzeFrame(
  video: HTMLVideoElement,
  canvasRef: MutableRefObject<HTMLCanvasElement | null>,
  previousFrameRef: MutableRefObject<Uint8Array | null>,
  detections: VisionDetection[],
  detector: string
): VisionMetrics {
  const sampleWidth = 96;
  const sampleHeight = 54;
  const canvas = canvasRef.current || document.createElement("canvas");
  canvasRef.current = canvas;
  canvas.width = sampleWidth;
  canvas.height = sampleHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    return DEFAULT_METRICS;
  }
  context.drawImage(video, 0, 0, sampleWidth, sampleHeight);
  const data = context.getImageData(0, 0, sampleWidth, sampleHeight).data;
  const grayscale = new Uint8Array(sampleWidth * sampleHeight);
  let lightTotal = 0;
  let motionTotal = 0;
  const previousFrame = previousFrameRef.current;

  for (let index = 0; index < grayscale.length; index += 1) {
    const dataIndex = index * 4;
    const gray = Math.round(data[dataIndex] * 0.2126 + data[dataIndex + 1] * 0.7152 + data[dataIndex + 2] * 0.0722);
    grayscale[index] = gray;
    lightTotal += gray;
    if (previousFrame) {
      motionTotal += Math.abs(gray - previousFrame[index]);
    }
  }

  previousFrameRef.current = grayscale;
  const brightness = lightTotal / grayscale.length / 255;
  const motionLevel = previousFrame ? motionTotal / grayscale.length / 255 : 0;
  const lighting = brightness > 0.62 ? "bright" : brightness < 0.28 ? "dim" : "moderate";
  const motion = motionLevel > 0.12 ? "high" : motionLevel > 0.035 ? "some" : "low";
  return {
    detector,
    summary: summarizeScene(detections, lighting, motion),
    lighting,
    motion,
    brightness,
    motionLevel,
    frameSize: `${video.videoWidth || 0}x${video.videoHeight || 0}`
  };
}

function summarizeScene(detections: VisionDetection[], lighting: string, motion: string): string {
  const safety = safetyCues(detections, motion);
  if (!detections.length) {
    return `No named objects detected, with ${lighting} lighting and ${motion} motion.`;
  }
  const counts = detections.reduce<Record<string, number>>((accumulator, item) => {
    accumulator[item.label] = (accumulator[item.label] || 0) + 1;
    return accumulator;
  }, {});
  const labels = Object.entries(counts)
    .sort((left, right) => right[1] - left[1])
    .slice(0, 4)
    .map(([label, count]) => (count === 1 ? label : `${count} ${label}s`));
  const near = detections.filter((item) => item.near).map((item) => item.label);
  const nearText = near.length ? ` Near objects: ${Array.from(new Set(near)).slice(0, 3).join(", ")}.` : "";
  const safetyText = safety ? ` ${safety}` : "";
  return `Detected ${labels.join(", ")} with ${lighting} lighting and ${motion} motion.${nearText}${safetyText}`;
}

function captureRoboflowFrame(video: HTMLVideoElement, canvasRef: MutableRefObject<HTMLCanvasElement | null>): RoboflowVisionFrame | null {
  const videoWidth = video.videoWidth || 0;
  const videoHeight = video.videoHeight || 0;
  if (!videoWidth || !videoHeight) {
    return null;
  }
  const maxWidth = 960;
  const scale = Math.min(1, maxWidth / videoWidth);
  const imageWidth = Math.max(1, Math.round(videoWidth * scale));
  const imageHeight = Math.max(1, Math.round(videoHeight * scale));
  const canvas = canvasRef.current || document.createElement("canvas");
  canvasRef.current = canvas;
  canvas.width = imageWidth;
  canvas.height = imageHeight;
  const context = canvas.getContext("2d");
  if (!context) {
    return null;
  }
  context.drawImage(video, 0, 0, imageWidth, imageHeight);
  return { image: canvas.toDataURL("image/jpeg", 0.82), imageWidth, imageHeight, videoWidth, videoHeight };
}

function mergeDetections(primary: VisionDetection[], fallback: VisionDetection[]): VisionDetection[] {
  const kept: VisionDetection[] = [];
  for (const item of [...primary, ...fallback].sort((left, right) => right.score - left.score)) {
    if (kept.some((other) => item.label === other.label && iou(item.bbox, other.bbox) > 0.42)) {
      continue;
    }
    kept.push(item);
  }
  return kept.slice(0, 16);
}

function iou(leftBox: [number, number, number, number], rightBox: [number, number, number, number]) {
  const [leftX, leftY, leftWidth, leftHeight] = leftBox;
  const [rightX, rightY, rightWidth, rightHeight] = rightBox;
  const interLeft = Math.max(leftX, rightX);
  const interTop = Math.max(leftY, rightY);
  const interRight = Math.min(leftX + leftWidth, rightX + rightWidth);
  const interBottom = Math.min(leftY + leftHeight, rightY + rightHeight);
  const interArea = Math.max(0, interRight - interLeft) * Math.max(0, interBottom - interTop);
  const unionArea = leftWidth * leftHeight + rightWidth * rightHeight - interArea;
  return interArea / Math.max(1, unionArea);
}

function safetyCues(detections: VisionDetection[], motion: string) {
  const cues = detections.flatMap((item) => {
    const label = item.label.toLowerCase().replace(/[_-]+/g, " ");
    const tokens = new Set(label.split(/\s+/));
    const traffic = [...tokens].some((token) => TRAFFIC_SAFETY_LABELS.has(token)) || TRAFFIC_SAFETY_LABELS.has(label);
    const danger = [...tokens].some((token) => DANGER_SAFETY_LABELS.has(token)) || DANGER_SAFETY_LABELS.has(label);
    if (traffic && (item.near || item.area >= 0.1 || item.zone.includes("center"))) {
      return [`Safety cue: ${label} is prominent at ${item.zone}${motion === "high" ? " with high motion" : ""}; move aside or step back if it is approaching.`];
    }
    if (danger && (item.near || item.area >= 0.04)) {
      return [`Safety cue: ${label} is visible at ${item.zone}; keep distance.`];
    }
    return [];
  });
  return cues.slice(0, 2).join(" ");
}

function zoneForBox([left, top, width, height]: [number, number, number, number], videoWidth: number, videoHeight: number) {
  const centerX = (left + width * 0.5) / videoWidth;
  const centerY = (top + height * 0.5) / videoHeight;
  const horizontal = centerX < 0.38 ? "left" : centerX > 0.62 ? "right" : "center";
  const vertical = centerY < 0.36 ? "upper" : centerY > 0.66 ? "lower" : "middle";
  return vertical === "middle" ? horizontal : `${vertical} ${horizontal}`;
}