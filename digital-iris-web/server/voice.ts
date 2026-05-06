export type VoiceStatus = {
  configured: boolean;
  provider: "deepgram" | "browser";
  model: string;
  inputProvider: "deepgram" | "browser";
  outputProvider: "deepgram" | "browser";
  listenModel: string;
  speakModel: string;
};

const DEFAULT_DEEPGRAM_TTS_MODEL = "aura-2-thalia-en";
const DEFAULT_DEEPGRAM_STT_MODEL = "nova-3";
const MAX_SPEECH_TEXT_LENGTH = 1200;

export class VoiceUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "VoiceUnavailableError";
  }
}

export function voiceStatus(): VoiceStatus {
  const configured = Boolean(process.env.DEEPGRAM_API_KEY);
  const speakModel = process.env.DEEPGRAM_TTS_MODEL || process.env.DEEPGRAM_VOICE_MODEL || DEFAULT_DEEPGRAM_TTS_MODEL;
  const listenModel = process.env.DEEPGRAM_STT_MODEL || process.env.DEEPGRAM_LISTEN_MODEL || DEFAULT_DEEPGRAM_STT_MODEL;
  return {
    configured,
    provider: configured ? "deepgram" : "browser",
    model: speakModel,
    inputProvider: configured ? "deepgram" : "browser",
    outputProvider: configured ? "deepgram" : "browser",
    listenModel,
    speakModel
  };
}

export async function synthesizeSpeech(text: string): Promise<{ audio: Buffer; contentType: string; model: string }> {
  const apiKey = process.env.DEEPGRAM_API_KEY || "";
  if (!apiKey) {
    throw new VoiceUnavailableError("Deepgram voice is not configured. Add DEEPGRAM_API_KEY to .env.local.");
  }

  const cleanText = text.replace(/\s+/g, " ").trim().slice(0, MAX_SPEECH_TEXT_LENGTH);
  if (!cleanText) {
    throw new VoiceUnavailableError("Please provide text for Iris to speak.");
  }

  const model = process.env.DEEPGRAM_TTS_MODEL || process.env.DEEPGRAM_VOICE_MODEL || DEFAULT_DEEPGRAM_TTS_MODEL;
  const response = await fetch(`https://api.deepgram.com/v1/speak?model=${encodeURIComponent(model)}`, {
    method: "POST",
    headers: {
      Authorization: `Token ${apiKey}`,
      "Content-Type": "application/json",
      Accept: "audio/mpeg"
    },
    body: JSON.stringify({ text: cleanText })
  });

  if (!response.ok) {
    throw new VoiceUnavailableError(`Deepgram voice returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }

  const audio = Buffer.from(await response.arrayBuffer());
  return {
    audio,
    contentType: response.headers.get("content-type") || "audio/mpeg",
    model
  };
}

export async function transcribeSpeech(audio: Buffer, contentType: string): Promise<{ text: string; model: string }> {
  const apiKey = process.env.DEEPGRAM_API_KEY || "";
  if (!apiKey) {
    throw new VoiceUnavailableError("Deepgram listening is not configured. Add DEEPGRAM_API_KEY to .env.local.");
  }
  if (!audio.length) {
    throw new VoiceUnavailableError("Please provide audio for Iris to hear.");
  }

  const model = process.env.DEEPGRAM_STT_MODEL || process.env.DEEPGRAM_LISTEN_MODEL || DEFAULT_DEEPGRAM_STT_MODEL;
  const params = new URLSearchParams({
    model,
    punctuate: "true",
    smart_format: "true"
  });
  const response = await fetch(`https://api.deepgram.com/v1/listen?${params.toString()}`, {
    method: "POST",
    headers: {
      Authorization: `Token ${apiKey}`,
      "Content-Type": contentType || "application/octet-stream"
    },
    body: new Uint8Array(audio)
  });

  if (!response.ok) {
    throw new VoiceUnavailableError(`Deepgram listening returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }

  const data = await response.json();
  const transcript = String(data?.results?.channels?.[0]?.alternatives?.[0]?.transcript || "").trim();
  return { text: transcript, model };
}

async function safeResponseText(response: Response): Promise<string> {
  const text = (await response.text()).replace(/\s+/g, " ").trim();
  return text.slice(0, 240) || response.statusText;
}