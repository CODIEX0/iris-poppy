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
app.use(express.json({ limit: "1mb" }));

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