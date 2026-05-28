import cors from "cors";
import dotenv from "dotenv";
import express, { type NextFunction, type Request, type Response } from "express";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { askBrain, brainStatus, checkBrainStatus, BrainUnavailableError, type ChatRequest } from "./brain";
import { synthesizeSpeech, transcribeSpeech, voiceStatus, VoiceUnavailableError } from "./voice";

dotenv.config({ path: path.resolve(process.cwd(), "..", ".env.local"), override: false });
dotenv.config({ path: path.resolve(process.cwd(), ".env"), override: false });
dotenv.config({ path: path.resolve(process.cwd(), ".env.local"), override: true });

const app = express();
const port = Number(process.env.PORT || process.env.DIGITAL_IRIS_API_PORT || 8787);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const distPath = path.resolve(__dirname, "..", "dist");
const modelsPath = path.resolve(__dirname, "..", "models");

app.use(cors({ origin: process.env.CORS_ORIGIN ? process.env.CORS_ORIGIN.split(",") : true }));
app.use(express.json({ limit: "4mb" }));

app.use((error: unknown, _request: Request, response: Response, next: NextFunction) => {
  if (error instanceof SyntaxError) {
    response.status(400).json({ text: "Request body must be valid JSON.", emotion: "thinking" });
    return;
  }
  next(error);
});

app.get("/api/health", async (_request, response) => {
  response.json({ ok: true, ...(await checkBrainStatus()), voice: voiceStatus() });
});

app.get("/api/voice/status", (_request, response) => {
  response.json({ ok: true, ...voiceStatus() });
});

app.get("/api/vision/roboflow/status", (_request, response) => {
  response.json(roboflowStatus());
});

app.post("/api/vision/roboflow", async (request, response) => {
  const status = roboflowStatus();
  if (!status.configured) {
    response.status(503).json({ text: "Roboflow Universe vision is not configured.", ...status });
    return;
  }
  const image = typeof request.body?.image === "string" ? request.body.image : "";
  if (!image) {
    response.status(400).json({ text: "Send a base64 JPEG image for Roboflow vision." });
    return;
  }
  try {
    const raw = await runRoboflowInference(image);
    const videoWidth = numberOr(request.body?.videoWidth, numberOr(request.body?.imageWidth, 1));
    const videoHeight = numberOr(request.body?.videoHeight, numberOr(request.body?.imageHeight, 1));
    response.json({ ok: true, model: status.modelId, detections: formatRoboflowDetections(raw, videoWidth, videoHeight, request.body?.imageWidth, request.body?.imageHeight) });
  } catch (error) {
    response.status(502).json({ text: error instanceof Error ? error.message : "Roboflow Universe vision failed.", ...status });
  }
});

app.post("/api/voice/speak", async (request, response) => {
  const text = typeof request.body?.text === "string" ? request.body.text : "";
  try {
    const speech = await synthesizeSpeech(text);
    response.setHeader("Content-Type", speech.contentType);
    response.setHeader("Cache-Control", "no-store");
    response.setHeader("X-Digital-Iris-Voice-Model", speech.model);
    response.send(speech.audio);
  } catch (error) {
    const status = error instanceof VoiceUnavailableError ? 503 : 500;
    response.status(status).json({ text: error instanceof Error ? error.message : "Digital Iris could not speak right now.", voice: voiceStatus() });
  }
});

app.post("/api/voice/transcribe", express.raw({ type: ["audio/*", "video/webm", "application/octet-stream"], limit: "12mb" }), async (request, response) => {
  const audio = Buffer.isBuffer(request.body) ? request.body : Buffer.from(request.body || []);
  const contentType = request.headers["content-type"] || "application/octet-stream";
  try {
    const transcript = await transcribeSpeech(audio, Array.isArray(contentType) ? contentType[0] : contentType);
    response.json({ ok: true, provider: "deepgram", ...transcript });
  } catch (error) {
    const status = error instanceof VoiceUnavailableError ? 503 : 500;
    response.status(status).json({ text: error instanceof Error ? error.message : "Digital Iris could not hear that right now.", voice: voiceStatus() });
  }
});

app.post("/api/chat", async (request, response) => {
  const body = request.body as ChatRequest;
  if (!body?.message?.trim()) {
    response.status(400).json({ text: "Please send a message for Iris to think about.", emotion: "thinking" });
    return;
  }

  try {
    response.json(await askBrain({ ...body, message: body.message.trim() }));
  } catch (error) {
    const status = error instanceof BrainUnavailableError ? 503 : 500;
    const currentStatus = brainStatus(body.providerSettings);
    response.status(status).json({
      text: error instanceof Error ? error.message : "Digital Iris could not reach her thinking backend.",
      emotion: "thinking",
      ...currentStatus,
      reachable: status === 503 ? false : currentStatus.reachable,
      detail: error instanceof Error ? error.message : currentStatus.detail
    });
  }
});

if (existsSync(distPath)) {
  if (existsSync(modelsPath)) {
    app.use("/models", express.static(modelsPath));
  }
  app.use(express.static(distPath));
  app.get("*", (_request, response) => {
    response.sendFile(path.join(distPath, "index.html"));
  });
}

app.listen(port, "0.0.0.0", () => {
  console.log(`Digital Iris web listening on http://0.0.0.0:${port}`);
});

function roboflowStatus() {
  const modelId = String(process.env.IRIS_ROBOFLOW_MODEL_ID || "").trim().replace(/^\/+|\/+$/g, "");
  const apiKey = String(process.env.IRIS_ROBOFLOW_API_KEY || process.env.ROBOFLOW_API_KEY || "").trim();
  const apiUrl = String(process.env.IRIS_ROBOFLOW_API_URL || "https://serverless.roboflow.com").trim().replace(/\/+$/, "");
  return {
    configured: Boolean(modelId && apiKey),
    provider: "roboflow",
    modelId,
    apiUrl: maskSecret(apiUrl),
    detail: modelId && apiKey ? "Roboflow Universe vision is configured." : "Set IRIS_ROBOFLOW_MODEL_ID and IRIS_ROBOFLOW_API_KEY to enable Roboflow Universe vision."
  };
}

async function runRoboflowInference(image: string) {
  const modelId = String(process.env.IRIS_ROBOFLOW_MODEL_ID || "").trim().replace(/^\/+|\/+$/g, "");
  const apiKey = String(process.env.IRIS_ROBOFLOW_API_KEY || process.env.ROBOFLOW_API_KEY || "").trim();
  const apiUrl = String(process.env.IRIS_ROBOFLOW_API_URL || "https://serverless.roboflow.com").trim().replace(/\/+$/, "");
  const confidence = Math.round(numberOr(process.env.IRIS_ROBOFLOW_CONFIDENCE, 35));
  const endpoint = `${apiUrl}/${modelId}?${new URLSearchParams({ api_key: apiKey, confidence: String(Math.max(1, Math.min(99, confidence))) })}`;
  const body = image.includes(",") ? image.split(",", 2)[1] : image;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), numberOr(process.env.IRIS_ROBOFLOW_TIMEOUT_MS, 9000));
  try {
    const result = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
      signal: controller.signal
    });
    if (!result.ok) {
      throw new Error(`Roboflow returned HTTP ${result.status}: ${await safeText(result)}`);
    }
    return (await result.json()) as Record<string, unknown>;
  } finally {
    clearTimeout(timeout);
  }
}

function formatRoboflowDetections(raw: Record<string, unknown>, videoWidth: number, videoHeight: number, requestImageWidth?: unknown, requestImageHeight?: unknown) {
  const predictions = Array.isArray(raw.predictions) ? raw.predictions : [];
  const image = isRecord(raw.image) ? raw.image : {};
  const imageWidth = numberOr(image.width, numberOr(requestImageWidth, videoWidth));
  const imageHeight = numberOr(image.height, numberOr(requestImageHeight, videoHeight));
  const scaleX = videoWidth / Math.max(1, imageWidth);
  const scaleY = videoHeight / Math.max(1, imageHeight);
  return predictions.slice(0, 20).flatMap((prediction, index) => {
    if (!isRecord(prediction)) {
      return [];
    }
    const label = normalizeLabel(String(prediction.class || prediction.class_name || prediction.label || ""));
    const score = numberOr(prediction.confidence, numberOr(prediction.score, 0));
    const boxWidth = numberOr(prediction.width, 0) * scaleX;
    const boxHeight = numberOr(prediction.height, 0) * scaleY;
    if (!label || score <= 0 || boxWidth < 2 || boxHeight < 2) {
      return [];
    }
    const left = clamp(numberOr(prediction.x, 0) * scaleX - boxWidth / 2, 0, videoWidth);
    const top = clamp(numberOr(prediction.y, 0) * scaleY - boxHeight / 2, 0, videoHeight);
    const width = Math.max(1, Math.min(videoWidth - left, boxWidth));
    const height = Math.max(1, Math.min(videoHeight - top, boxHeight));
    const area = Math.min(1, Math.max(0, (width * height) / Math.max(1, videoWidth * videoHeight)));
    return [{
      id: `roboflow-${label}-${index}-${Math.round(score * 1000)}`,
      label,
      score,
      bbox: [left, top, width, height],
      zone: zoneForBox(left, top, width, height, videoWidth, videoHeight),
      area,
      near: area > 0.18
    }];
  });
}

function numberOr(value: unknown, fallback: number) {
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function zoneForBox(left: number, top: number, width: number, height: number, videoWidth: number, videoHeight: number) {
  const centerX = (left + width * 0.5) / Math.max(1, videoWidth);
  const centerY = (top + height * 0.5) / Math.max(1, videoHeight);
  const horizontal = centerX < 0.38 ? "left" : centerX > 0.62 ? "right" : "center";
  const vertical = centerY < 0.36 ? "upper" : centerY > 0.66 ? "lower" : "middle";
  return vertical === "middle" ? horizontal : `${vertical} ${horizontal}`;
}

function normalizeLabel(value: string) {
  return value.trim().toLowerCase().replace(/[-_]+/g, " ").replace(/\s+/g, " ").slice(0, 64);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

async function safeText(response: globalThis.Response) {
  return (await response.text()).replace(/\s+/g, " ").trim().slice(0, 240) || response.statusText;
}

function maskSecret(value: string) {
  return value.replace(/([?&]api_key=)[^&]+/i, "$1redacted");
}