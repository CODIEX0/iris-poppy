import type { BrainHealth, BrainReply, ChatMessage, ProviderSettings, VisionDetection, VisionMetrics } from "./types";
import { PROVIDER_PRESETS } from "./types";

type AskIrisInput = {
  message: string;
  history: ChatMessage[];
  cameraEnabled: boolean;
  detections: VisionDetection[];
  metrics: VisionMetrics;
  providerSettings: ProviderSettings;
};

export type RoboflowVisionFrame = {
  image: string;
  imageWidth: number;
  imageHeight: number;
  videoWidth: number;
  videoHeight: number;
};

export type RoboflowVisionStatus = {
  configured: boolean;
  provider: "roboflow";
  modelId: string;
  detail: string;
};

export async function fetchHealth(): Promise<BrainHealth> {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error(`Health check failed: ${response.status}`);
  }
  return response.json() as Promise<BrainHealth>;
}

export async function fetchRoboflowVisionStatus(): Promise<RoboflowVisionStatus> {
  const response = await fetch("/api/vision/roboflow/status");
  if (!response.ok) {
    throw new Error(`Roboflow vision status failed: ${response.status}`);
  }
  return response.json() as Promise<RoboflowVisionStatus>;
}

export async function detectRoboflowVision(frame: RoboflowVisionFrame): Promise<VisionDetection[]> {
  const response = await fetch("/api/vision/roboflow", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(frame)
  });
  if (response.status === 503) {
    return [];
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.text === "string" ? data.text : `Roboflow vision returned HTTP ${response.status}`);
  }
  return Array.isArray(data.detections) ? (data.detections as VisionDetection[]) : [];
}

export async function askIris(input: AskIrisInput): Promise<BrainReply> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message: input.message,
      history: input.history.slice(-10).map((item) => ({
        role: item.role === "iris" ? "assistant" : "user",
        content: item.text
      })),
      visualContext: {
        enabled: input.cameraEnabled,
        detections: input.detections.map((item) => ({
          label: item.label,
          score: item.score,
          zone: item.zone,
          area: item.area,
          near: item.near
        })),
        metrics: input.metrics
      },
      providerSettings: sanitizeProviderSettings(input.providerSettings)
    })
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.text === "string" ? data.text : `Iris brain returned HTTP ${response.status}`);
  }
  return data as BrainReply;
}

export function newMessage(role: ChatMessage["role"], text: string, emotion?: ChatMessage["emotion"]): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    text,
    emotion,
    at: Date.now()
  };
}

function sanitizeProviderSettings(settings: ProviderSettings) {
  const preset = PROVIDER_PRESETS.find((item) => item.provider === settings.provider);
  const apiKey = settings.apiKey.trim();
  const model = settings.model.trim();
  const baseUrl = settings.baseUrl.trim();
  return {
    provider: settings.provider,
    ...(apiKey ? { apiKey } : {}),
    ...(model && model !== preset?.defaultModel ? { model } : {}),
    ...(baseUrl && baseUrl !== preset?.baseUrl ? { baseUrl } : {})
  };
}