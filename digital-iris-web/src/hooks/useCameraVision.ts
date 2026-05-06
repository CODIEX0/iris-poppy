import { useCallback, useEffect, useRef, useState, type MutableRefObject } from "react";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "@tensorflow/tfjs";

import type { VisionDetection, VisionMetrics } from "../lib/types";
import { createYoloDetector, type YoloDetector } from "../lib/yolo";

type VisionStatus = "idle" | "loading" | "ready" | "detecting" | "error";

const DEFAULT_METRICS: VisionMetrics = {
  detector: "YOLO11n ONNX",
  summary: "Camera idle.",
  lighting: "unknown",
  motion: "unknown",
  brightness: 0,
  motionLevel: 0,
  frameSize: "0x0"
};

export function useCameraVision() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previousFrameRef = useRef<Uint8Array | null>(null);
  const yoloModelRef = useRef<YoloDetector | null>(null);
  const cocoModelRef = useRef<cocoSsd.ObjectDetection | null>(null);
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
  return `Detected ${labels.join(", ")} with ${lighting} lighting and ${motion} motion.${nearText}`;
}

function zoneForBox([left, top, width, height]: [number, number, number, number], videoWidth: number, videoHeight: number) {
  const centerX = (left + width * 0.5) / videoWidth;
  const centerY = (top + height * 0.5) / videoHeight;
  const horizontal = centerX < 0.38 ? "left" : centerX > 0.62 ? "right" : "center";
  const vertical = centerY < 0.36 ? "upper" : centerY > 0.66 ? "lower" : "middle";
  return vertical === "middle" ? horizontal : `${vertical} ${horizontal}`;
}