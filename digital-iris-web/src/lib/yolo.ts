import * as ort from "onnxruntime-web";

import type { VisionDetection } from "./types";

const YOLO_MODEL_URLS = ["/models/vision/yolo26l.onnx", "/models/vision/yolo26s.onnx", "/models/vision/yolo26n.onnx", "/models/vision/yolo11n.onnx"];
const INPUT_SIZE = 640;
const SCORE_THRESHOLD = 0.35;
const NMS_THRESHOLD = 0.45;
const MAX_DETECTIONS = 12;
const SUPPRESSED_LABELS = new Set(["bicycle"]);
const STRICT_LABEL_RULES = new Map<string, { minScore: number; minArea: number }>([["bicycle", { minScore: 0.82, minArea: 0.018 }]]);

const COCO_CLASSES = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "airplane",
  "bus",
  "train",
  "truck",
  "boat",
  "traffic light",
  "fire hydrant",
  "stop sign",
  "parking meter",
  "bench",
  "bird",
  "cat",
  "dog",
  "horse",
  "sheep",
  "cow",
  "elephant",
  "bear",
  "zebra",
  "giraffe",
  "backpack",
  "umbrella",
  "handbag",
  "tie",
  "suitcase",
  "frisbee",
  "skis",
  "snowboard",
  "sports ball",
  "kite",
  "baseball bat",
  "baseball glove",
  "skateboard",
  "surfboard",
  "tennis racket",
  "bottle",
  "wine glass",
  "cup",
  "fork",
  "knife",
  "spoon",
  "bowl",
  "banana",
  "apple",
  "sandwich",
  "orange",
  "broccoli",
  "carrot",
  "hot dog",
  "pizza",
  "donut",
  "cake",
  "chair",
  "couch",
  "potted plant",
  "bed",
  "dining table",
  "toilet",
  "tv",
  "laptop",
  "mouse",
  "remote",
  "keyboard",
  "cell phone",
  "microwave",
  "oven",
  "toaster",
  "sink",
  "refrigerator",
  "book",
  "clock",
  "vase",
  "scissors",
  "teddy bear",
  "hair drier",
  "toothbrush"
];

export type YoloDetector = {
  detector: string;
  detect: (video: HTMLVideoElement) => Promise<VisionDetection[]>;
};

export async function createYoloDetector(modelUrls: string | string[] = YOLO_MODEL_URLS): Promise<YoloDetector> {
  ort.env.wasm.numThreads = 1;
  const urls = Array.isArray(modelUrls) ? modelUrls : [modelUrls];
  let lastError: unknown;
  let activeModelUrl = urls[0] ?? "";
  let session: ort.InferenceSession | null = null;
  for (const modelUrl of urls) {
    try {
      session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });
      activeModelUrl = modelUrl;
      break;
    } catch (error) {
      lastError = error;
    }
  }
  if (!session) {
    throw lastError instanceof Error ? lastError : new Error("No YOLO ONNX model could be loaded.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    throw new Error("YOLO canvas context unavailable.");
  }

  return {
    detector: detectorName(activeModelUrl),
    detect: async (video: HTMLVideoElement) => {
      const frame = preprocessFrame(video, context);
      const inputName = session.inputNames[0];
      const feeds: Record<string, ort.Tensor> = {
        [inputName]: new ort.Tensor("float32", frame.tensor, [1, 3, INPUT_SIZE, INPUT_SIZE])
      };
      const outputMap = await session.run(feeds);
      const output = outputMap[session.outputNames[0]];
      return parseYoloOutput(output, frame, video.videoWidth || 1, video.videoHeight || 1);
    }
  };
}

type FrameTransform = {
  tensor: Float32Array;
  scale: number;
  padX: number;
  padY: number;
};

function preprocessFrame(video: HTMLVideoElement, context: CanvasRenderingContext2D): FrameTransform {
  const videoWidth = video.videoWidth || INPUT_SIZE;
  const videoHeight = video.videoHeight || INPUT_SIZE;
  const scale = Math.min(INPUT_SIZE / videoWidth, INPUT_SIZE / videoHeight);
  const scaledWidth = Math.round(videoWidth * scale);
  const scaledHeight = Math.round(videoHeight * scale);
  const padX = Math.floor((INPUT_SIZE - scaledWidth) / 2);
  const padY = Math.floor((INPUT_SIZE - scaledHeight) / 2);

  context.fillStyle = "rgb(114, 114, 114)";
  context.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  context.drawImage(video, 0, 0, videoWidth, videoHeight, padX, padY, scaledWidth, scaledHeight);
  const pixels = context.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const tensor = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;

  for (let index = 0; index < planeSize; index += 1) {
    const pixelIndex = index * 4;
    tensor[index] = pixels[pixelIndex] / 255;
    tensor[index + planeSize] = pixels[pixelIndex + 1] / 255;
    tensor[index + planeSize * 2] = pixels[pixelIndex + 2] / 255;
  }

  return { tensor, scale, padX, padY };
}

function parseYoloOutput(output: ort.Tensor, frame: FrameTransform, videoWidth: number, videoHeight: number): VisionDetection[] {
  const data = output.data as Float32Array;
  const dims = output.dims;
  if (dims.length < 3) {
    return [];
  }

  const first = Number(dims[1]);
  const second = Number(dims[2]);
  const transposed = first <= 128;
  const featureCount = transposed ? first : second;
  const candidateCount = transposed ? second : first;
  const hasObjectness = featureCount > COCO_CLASSES.length + 4;
  const classOffset = hasObjectness ? 5 : 4;
  const classCount = Math.min(COCO_CLASSES.length, featureCount - classOffset);

  const read = transposed
    ? (featureIndex: number, candidateIndex: number) => data[featureIndex * candidateCount + candidateIndex]
    : (featureIndex: number, candidateIndex: number) => data[candidateIndex * featureCount + featureIndex];

  const candidates: VisionDetection[] = [];
  for (let candidateIndex = 0; candidateIndex < candidateCount; candidateIndex += 1) {
    let bestClass = 0;
    let bestClassScore = 0;
    for (let classIndex = 0; classIndex < classCount; classIndex += 1) {
      const score = read(classOffset + classIndex, candidateIndex);
      if (score > bestClassScore) {
        bestClassScore = score;
        bestClass = classIndex;
      }
    }
    const objectness = hasObjectness ? read(4, candidateIndex) : 1;
    const score = objectness * bestClassScore;
    const label = COCO_CLASSES[bestClass] || `object ${bestClass}`;
    if (score < SCORE_THRESHOLD || SUPPRESSED_LABELS.has(label)) {
      continue;
    }

    const centerX = read(0, candidateIndex);
    const centerY = read(1, candidateIndex);
    const width = read(2, candidateIndex);
    const height = read(3, candidateIndex);
    const left = clamp((centerX - width / 2 - frame.padX) / frame.scale, 0, videoWidth);
    const top = clamp((centerY - height / 2 - frame.padY) / frame.scale, 0, videoHeight);
    const right = clamp((centerX + width / 2 - frame.padX) / frame.scale, 0, videoWidth);
    const bottom = clamp((centerY + height / 2 - frame.padY) / frame.scale, 0, videoHeight);
    const boxWidth = Math.max(0, right - left);
    const boxHeight = Math.max(0, bottom - top);
    if (boxWidth < 2 || boxHeight < 2) {
      continue;
    }
    const area = Math.min(1, Math.max(0, (boxWidth * boxHeight) / (videoWidth * videoHeight)));
    const strictRule = STRICT_LABEL_RULES.get(label);
    if (strictRule && (score < strictRule.minScore || area < strictRule.minArea)) {
      continue;
    }
    candidates.push({
      id: `yolo-${bestClass}-${candidateIndex}-${Math.round(score * 1000)}`,
      label,
      score,
      bbox: [left, top, boxWidth, boxHeight],
      zone: zoneForBox([left, top, boxWidth, boxHeight], videoWidth, videoHeight),
      area,
      near: area > 0.18
    });
  }

  return nonMaxSuppression(candidates.sort((left, right) => right.score - left.score)).slice(0, MAX_DETECTIONS);
}

function nonMaxSuppression(candidates: VisionDetection[]): VisionDetection[] {
  const selected: VisionDetection[] = [];
  for (const candidate of candidates) {
    if (selected.every((item) => intersectionOverUnion(item.bbox, candidate.bbox) < NMS_THRESHOLD)) {
      selected.push(candidate);
    }
    if (selected.length >= MAX_DETECTIONS) {
      break;
    }
  }
  return selected;
}

function intersectionOverUnion(left: [number, number, number, number], right: [number, number, number, number]): number {
  const leftX2 = left[0] + left[2];
  const leftY2 = left[1] + left[3];
  const rightX2 = right[0] + right[2];
  const rightY2 = right[1] + right[3];
  const intersectionWidth = Math.max(0, Math.min(leftX2, rightX2) - Math.max(left[0], right[0]));
  const intersectionHeight = Math.max(0, Math.min(leftY2, rightY2) - Math.max(left[1], right[1]));
  const intersection = intersectionWidth * intersectionHeight;
  const union = left[2] * left[3] + right[2] * right[3] - intersection;
  return union <= 0 ? 0 : intersection / union;
}

function zoneForBox([left, top, width, height]: [number, number, number, number], videoWidth: number, videoHeight: number) {
  const centerX = (left + width * 0.5) / videoWidth;
  const centerY = (top + height * 0.5) / videoHeight;
  const horizontal = centerX < 0.38 ? "left" : centerX > 0.62 ? "right" : "center";
  const vertical = centerY < 0.36 ? "upper" : centerY > 0.66 ? "lower" : "middle";
  return vertical === "middle" ? horizontal : `${vertical} ${horizontal}`;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function detectorName(modelUrl: string): string {
  const fileName = modelUrl.split("/").pop() || modelUrl;
  if (fileName.toLowerCase().startsWith("yolo26")) {
    return `YOLOv26 ONNX (${fileName})`;
  }
  if (fileName.toLowerCase().startsWith("yolo11")) {
    return `YOLO11 ONNX (${fileName})`;
  }
  return `YOLO ONNX (${fileName})`;
}