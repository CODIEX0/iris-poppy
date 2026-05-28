export type Emotion = "happy" | "sad" | "curious" | "thinking" | "excited" | "neutral";
export type AiProvider = "ollama" | "openai" | "anthropic" | "gemini" | "groq" | "deepseek" | "moonshot" | "zhipu" | "mistral";

export type BrowserVisionDetection = {
  label: string;
  score: number;
  zone: string;
  area?: number;
  near?: boolean;
};

export type BrowserVisionMetrics = {
  detector: string;
  summary: string;
  lighting: string;
  motion: string;
  brightness: number;
  motionLevel: number;
  frameSize: string;
};

export type BrowserVisionContext = {
  enabled: boolean;
  detections: BrowserVisionDetection[];
  metrics?: BrowserVisionMetrics;
};

export type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

export type ChatRequest = {
  message: string;
  history?: ChatMessage[];
  visualContext?: BrowserVisionContext;
  providerSettings?: ProviderSettings;
};

export type ProviderSettings = {
  provider: AiProvider;
  apiKey?: string;
  model?: string;
  baseUrl?: string;
};

export type BrainReply = {
  text: string;
  emotion: Emotion;
  provider: string;
  model: string;
};

type BrainConfig = {
  provider: AiProvider;
  model: string;
  configured: boolean;
  baseUrl: string;
  apiKey?: string;
};

export type BrainStatus = {
  configured: boolean;
  reachable: boolean | null;
  provider: AiProvider;
  model: string;
  baseUrl: string;
  detail: string;
  providers: typeof PROVIDER_PRESETS;
};

export const PROVIDER_PRESETS: Array<{ provider: AiProvider; label: string; defaultModel: string; needsApiKey: boolean }> = [
  { provider: "ollama", label: "Ollama", defaultModel: "qwen2.5:7b", needsApiKey: false },
  { provider: "openai", label: "OpenAI", defaultModel: "gpt-4o-mini", needsApiKey: true },
  { provider: "anthropic", label: "Anthropic", defaultModel: "claude-3-5-sonnet-latest", needsApiKey: true },
  { provider: "gemini", label: "Google Gemini", defaultModel: "gemini-2.0-flash", needsApiKey: true },
  { provider: "groq", label: "Groq", defaultModel: "llama-3.1-8b-instant", needsApiKey: true },
  { provider: "deepseek", label: "DeepSeek", defaultModel: "deepseek-v4", needsApiKey: true },
  { provider: "moonshot", label: "Kimi / Moonshot", defaultModel: "kimi-2.6", needsApiKey: true },
  { provider: "zhipu", label: "GLM / Zhipu", defaultModel: "glm-4.7", needsApiKey: true },
  { provider: "mistral", label: "Mistral", defaultModel: "mistral-large-latest", needsApiKey: true }
];

const EMOTIONS: Emotion[] = ["happy", "sad", "curious", "thinking", "excited", "neutral"];

const SYSTEM_PROMPT = [
  "You are Digital Iris, a standalone web companion inspired by Iris but separate from the physical robot.",
  "Speak in one or two short, natural sentences unless the user asks for steps.",
  "Use browser vision context as sensor evidence when it is provided.",
  "Do not invent visible objects that are not in the vision context, and say when the camera evidence is uncertain.",
  "You can give practical advice about objects, safety, learning, and planning based on what the browser sees.",
  "When vision context includes a safety cue, explain the practical action briefly, such as stepping back from an approaching vehicle.",
  "Never claim to identify who a person is.",
  "Return strict JSON only: {\"text\": string, \"emotion\": \"happy\" | \"sad\" | \"curious\" | \"thinking\" | \"excited\" | \"neutral\"}."
].join(" ");

export function brainStatus(settings?: ProviderSettings): BrainStatus {
  const config = readConfig(settings);
  return {
    configured: config.configured,
    reachable: null,
    provider: config.provider,
    model: config.model,
    baseUrl: maskBaseUrl(config.baseUrl),
    detail: config.configured ? `${providerLabel(config.provider)} is configured.` : missingProviderMessage(config),
    providers: PROVIDER_PRESETS
  };
}

export async function checkBrainStatus(settings?: ProviderSettings): Promise<BrainStatus> {
  const config = readConfig(settings);
  const status = brainStatus(settings);
  if (!config.configured) {
    return { ...status, reachable: false, detail: missingProviderMessage(config) };
  }
  if (config.provider !== "ollama") {
    return { ...status, detail: `${providerLabel(config.provider)} is configured. Send a message to verify the API key.` };
  }

  try {
    const response = await fetchWithProviderError(config, `${config.baseUrl}/api/tags`, { method: "GET" }, 3500);
    return {
      ...status,
      reachable: response.ok,
      detail: response.ok ? "Ollama is reachable." : `Ollama returned HTTP ${response.status}.`
    };
  } catch (error) {
    return {
      ...status,
      reachable: false,
      detail: error instanceof Error ? error.message : providerConnectionMessage(config)
    };
  }
}

export async function askBrain(input: ChatRequest): Promise<BrainReply> {
  const config = readConfig(input.providerSettings);
  if (!config.configured) {
    throw new BrainUnavailableError(missingProviderMessage(config));
  }

  const messages = buildMessages(input);
  let raw = "";
  let usedConfig = config;
  try {
    raw = await chatProvider(config, messages);
  } catch (error) {
    if (config.provider !== "ollama" && process.env.IRIS_DISABLE_OLLAMA_FALLBACK !== "1") {
      const fallbackConfig = readOllamaConfig();
      try {
        raw = await chatOllama(fallbackConfig, messages);
        usedConfig = fallbackConfig;
      } catch {
        if (error instanceof BrainUnavailableError) {
          throw error;
        }
        throw new BrainUnavailableError(providerConnectionMessage(config, error));
      }
    } else if (error instanceof BrainUnavailableError) {
      throw error;
    } else {
      throw new BrainUnavailableError(providerConnectionMessage(config, error));
    }
  }
  const parsed = parseModelReply(raw);
  return {
    ...parsed,
    provider: usedConfig.provider,
    model: usedConfig.model
  };
}

export class BrainUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BrainUnavailableError";
  }
}

function readConfig(settings?: ProviderSettings): BrainConfig {
  const requestedProvider = normalizeProvider(settings?.provider || defaultProvider());
  if (requestedProvider === "openai") {
    const apiKey = settings?.apiKey || process.env.OPENAI_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.OPENAI_BASE_URL || "https://api.openai.com/v1"),
      model: settings?.model || process.env.OPENAI_MODEL || "gpt-4o-mini"
    };
  }

  if (requestedProvider === "anthropic") {
    const apiKey = settings?.apiKey || process.env.ANTHROPIC_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.ANTHROPIC_BASE_URL || "https://api.anthropic.com/v1"),
      model: settings?.model || process.env.ANTHROPIC_MODEL || "claude-3-5-sonnet-latest"
    };
  }

  if (requestedProvider === "gemini") {
    const apiKey = settings?.apiKey || process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.GEMINI_BASE_URL || "https://generativelanguage.googleapis.com/v1beta"),
      model: settings?.model || process.env.GEMINI_MODEL || "gemini-2.0-flash"
    };
  }

  if (requestedProvider === "groq") {
    const apiKey = settings?.apiKey || process.env.GROQ_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.GROQ_BASE_URL || "https://api.groq.com/openai/v1"),
      model: settings?.model || process.env.GROQ_MODEL || "llama-3.1-8b-instant"
    };
  }

  if (requestedProvider === "deepseek") {
    const apiKey = settings?.apiKey || process.env.DEEPSEEK_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.DEEPSEEK_BASE_URL || "https://api.deepseek.com/v1"),
      model: settings?.model || process.env.DEEPSEEK_MODEL || "deepseek-v4"
    };
  }

  if (requestedProvider === "moonshot") {
    const apiKey = settings?.apiKey || process.env.MOONSHOT_API_KEY || process.env.KIMI_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.MOONSHOT_BASE_URL || "https://api.moonshot.ai/v1"),
      model: settings?.model || process.env.MOONSHOT_MODEL || process.env.KIMI_MODEL || "kimi-2.6"
    };
  }

  if (requestedProvider === "zhipu") {
    const apiKey = settings?.apiKey || process.env.ZHIPU_API_KEY || process.env.GLM_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.ZHIPU_BASE_URL || "https://open.bigmodel.cn/api/paas/v4"),
      model: settings?.model || process.env.ZHIPU_MODEL || process.env.GLM_MODEL || "glm-4.7"
    };
  }

  if (requestedProvider === "mistral") {
    const apiKey = settings?.apiKey || process.env.MISTRAL_API_KEY || "";
    return {
      provider: requestedProvider,
      apiKey,
      configured: Boolean(apiKey),
      baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.MISTRAL_BASE_URL || "https://api.mistral.ai/v1"),
      model: settings?.model || process.env.MISTRAL_MODEL || "mistral-large-latest"
    };
  }

  return {
    provider: "ollama",
    configured: true,
    baseUrl: normalizeBaseUrl(settings?.baseUrl || process.env.IRIS_OLLAMA_URL || "http://localhost:11434"),
    model: settings?.model || process.env.IRIS_OLLAMA_MODEL || "qwen2.5:7b"
  };
}

function readOllamaConfig(): BrainConfig {
  return {
    provider: "ollama",
    configured: true,
    baseUrl: normalizeBaseUrl(process.env.IRIS_OLLAMA_URL || "http://localhost:11434"),
    model: process.env.IRIS_OLLAMA_MODEL || "qwen2.5:7b"
  };
}

function normalizeProvider(value: string): AiProvider {
  return PROVIDER_PRESETS.some((item) => item.provider === value) ? (value as AiProvider) : "ollama";
}

function defaultProvider(): AiProvider {
  if (process.env.IRIS_AI_PROVIDER) {
    return normalizeProvider(process.env.IRIS_AI_PROVIDER);
  }
  if (process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY) {
    return "gemini";
  }
  if (process.env.OPENAI_API_KEY) {
    return "openai";
  }
  if (process.env.ANTHROPIC_API_KEY) {
    return "anthropic";
  }
  if (process.env.GROQ_API_KEY) {
    return "groq";
  }
  if (process.env.DEEPSEEK_API_KEY) {
    return "deepseek";
  }
  if (process.env.MOONSHOT_API_KEY || process.env.KIMI_API_KEY) {
    return "moonshot";
  }
  if (process.env.ZHIPU_API_KEY || process.env.GLM_API_KEY) {
    return "zhipu";
  }
  if (process.env.MISTRAL_API_KEY) {
    return "mistral";
  }
  return "ollama";
}

function normalizeBaseUrl(value: string): string {
  return value.replace(/\/$/, "");
}

function buildMessages(input: ChatRequest): ChatMessage[] {
  const history = (input.history || []).slice(-10).filter((item) => item.content.trim());
  const visualContext = formatVisualContext(input.visualContext);
  const userContent = visualContext ? `${input.message}\n\n${visualContext}` : input.message;
  return [{ role: "assistant", content: SYSTEM_PROMPT }, ...history, { role: "user", content: userContent }];
}

function formatVisualContext(context?: BrowserVisionContext): string {
  if (!context?.enabled) {
    return "";
  }
  const metrics = context.metrics;
  if (!context.detections.length) {
    const scene = metrics ? ` Lighting is ${metrics.lighting}, motion is ${metrics.motion}, detector=${metrics.detector}.` : "";
    return `Browser vision context: camera is active, but no named objects are currently detected.${scene}`;
  }
  const detections = context.detections
    .slice(0, 12)
    .map((item) => `${item.near ? "near " : ""}${item.label} at ${item.zone}, confidence ${item.score.toFixed(2)}${typeof item.area === "number" ? `, area ${item.area.toFixed(2)}` : ""}`)
    .join("; ");
  const scene = metrics
    ? ` Scene summary: ${metrics.summary}. Lighting=${metrics.lighting} (${metrics.brightness.toFixed(2)}), motion=${metrics.motion} (${metrics.motionLevel.toFixed(3)}), frame=${metrics.frameSize}, detector=${metrics.detector}.`
    : "";
  const safety = safetyCues(context.detections, metrics?.motionLevel || 0);
  const safetyText = safety ? ` Safety cues: ${safety}.` : "";
  return `Browser vision context: ${detections}.${scene}${safetyText} Use only these visible detections and local scene metrics as evidence.`;
}

const TRAFFIC_SAFETY_LABELS = new Set(["bicycle", "bus", "car", "forklift", "motorbike", "motorcycle", "scooter", "train", "truck", "van", "vehicle"]);
const DANGER_SAFETY_LABELS = new Set(["fire", "flame", "smoke", "knife", "scissors", "weapon"]);

function safetyCues(detections: BrowserVisionDetection[], motionLevel: number): string {
  const cues = detections.flatMap((item) => {
    const label = item.label.toLowerCase().replace(/[_-]+/g, " ");
    const tokens = new Set(label.split(/\s+/));
    const traffic = [...tokens].some((token) => TRAFFIC_SAFETY_LABELS.has(token)) || TRAFFIC_SAFETY_LABELS.has(label);
    const danger = [...tokens].some((token) => DANGER_SAFETY_LABELS.has(token)) || DANGER_SAFETY_LABELS.has(label);
    if (traffic && (item.near || (item.area || 0) >= 0.1 || item.zone.includes("center"))) {
      return [`${label} is prominent at ${item.zone}${motionLevel > 0.12 ? " with high scene motion" : ""}; advise moving aside or stepping back if it is approaching`];
    }
    if (danger && (item.near || (item.area || 0) >= 0.04)) {
      return [`${label} is visible at ${item.zone}; advise keeping distance`];
    }
    return [];
  });
  return cues.slice(0, 3).join("; ");
}

async function chatProvider(config: BrainConfig, messages: ChatMessage[]): Promise<string> {
  if (["openai", "groq", "deepseek", "moonshot", "zhipu", "mistral"].includes(config.provider)) {
    return chatOpenAICompatible(config, messages);
  }
  if (config.provider === "anthropic") {
    return chatAnthropic(config, messages);
  }
  if (config.provider === "gemini") {
    return chatGemini(config, messages);
  }
  return chatOllama(config, messages);
}

async function chatOllama(config: BrainConfig, messages: ChatMessage[]): Promise<string> {
  const response = await fetchWithProviderError(config, `${config.baseUrl}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: config.model,
      messages: messages.map((message, index) => ({
        role: index === 0 ? "system" : message.role,
        content: message.content
      })),
      stream: false,
      options: {
        temperature: 0.65,
        num_predict: 220
      }
    })
  }, 180000);
  if (!response.ok) {
    throw new BrainUnavailableError(`Ollama returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }
  const data = await response.json();
  return String(data.message?.content || "").trim();
}

async function chatOpenAICompatible(config: BrainConfig, messages: ChatMessage[]): Promise<string> {
  const response = await fetchWithProviderError(config, `${config.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${config.apiKey}`
    },
    body: JSON.stringify({
      model: config.model,
      messages: messages.map((message, index) => ({
        role: index === 0 ? "system" : message.role,
        content: message.content
      })),
      temperature: 0.65,
      max_tokens: 220
    })
  });
  if (!response.ok) {
    throw new BrainUnavailableError(`OpenAI-compatible backend returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }
  const data = await response.json();
  return String(data.choices?.[0]?.message?.content || "").trim();
}

async function chatAnthropic(config: BrainConfig, messages: ChatMessage[]): Promise<string> {
  const [systemMessage, ...conversation] = messages;
  const response = await fetchWithProviderError(config, `${config.baseUrl}/messages`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-api-key": String(config.apiKey || ""),
      "anthropic-version": "2023-06-01"
    },
    body: JSON.stringify({
      model: config.model,
      system: systemMessage.content,
      messages: conversation.map((message) => ({ role: message.role, content: message.content })),
      max_tokens: 220,
      temperature: 0.65
    })
  });
  if (!response.ok) {
    throw new BrainUnavailableError(`Anthropic returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }
  const data = await response.json();
  return String(data.content?.map((item: { text?: string }) => item.text || "").join("") || "").trim();
}

async function chatGemini(config: BrainConfig, messages: ChatMessage[]): Promise<string> {
  const response = await fetchWithProviderError(config, `${config.baseUrl}/models/${encodeURIComponent(config.model)}:generateContent`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": String(config.apiKey || "") },
    body: JSON.stringify({
      contents: messages.map((message, index) => ({
        role: index === 0 || message.role === "user" ? "user" : "model",
        parts: [{ text: message.content }]
      })),
      generationConfig: {
        temperature: 0.65,
        maxOutputTokens: 220
      }
    })
  });
  if (!response.ok) {
    throw new BrainUnavailableError(`Gemini returned HTTP ${response.status}: ${await safeResponseText(response)}`);
  }
  const data = await response.json();
  return String(data.candidates?.[0]?.content?.parts?.map((part: { text?: string }) => part.text || "").join("") || "").trim();
}

function parseModelReply(raw: string): { text: string; emotion: Emotion } {
  const cleaned = raw.replace(/^```json/i, "").replace(/^```/, "").replace(/```$/, "").trim();
  const parsed = tryParseJson(cleaned) || tryParseJson(extractJsonObject(cleaned));
  if (parsed && typeof parsed.text === "string") {
    return {
      text: stripEmotionTag(parsed.text),
      emotion: normalizeEmotion(parsed.emotion)
    };
  }
  return {
    text: stripEmotionTag(cleaned || "I am thinking, but I could not form a clear reply."),
    emotion: inferEmotion(cleaned)
  };
}

function tryParseJson(value: string): Record<string, unknown> | null {
  if (!value) {
    return null;
  }
  try {
    const parsed = JSON.parse(value);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function extractJsonObject(value: string): string {
  const start = value.indexOf("{");
  const end = value.lastIndexOf("}");
  return start >= 0 && end > start ? value.slice(start, end + 1) : "";
}

function normalizeEmotion(value: unknown): Emotion {
  return EMOTIONS.includes(value as Emotion) ? (value as Emotion) : "neutral";
}

function inferEmotion(text: string): Emotion {
  const lowered = text.toLowerCase();
  if (lowered.includes("?") || lowered.includes("wonder")) {
    return "curious";
  }
  if (lowered.includes("great") || lowered.includes("nice")) {
    return "happy";
  }
  if (lowered.includes("careful") || lowered.includes("check")) {
    return "thinking";
  }
  return "neutral";
}

function stripEmotionTag(text: string): string {
  return text.replace(/\[EMOTION:\s*(happy|sad|curious|thinking|excited|neutral)\s*\]/gi, "").trim();
}

async function fetchWithProviderError(config: BrainConfig, url: string, init: RequestInit, timeoutMs = 30000): Promise<Response> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (error) {
    throw new BrainUnavailableError(providerConnectionMessage(config, error));
  } finally {
    clearTimeout(timeout);
  }
}

function providerConnectionMessage(config: BrainConfig, error?: unknown): string {
  const label = providerLabel(config.provider);
  if (error instanceof Error && error.name === "AbortError") {
    return `${label} did not respond before the request timed out.`;
  }
  if (config.provider === "ollama") {
    return `I cannot reach Ollama at ${maskBaseUrl(config.baseUrl)}. Start Ollama, pull ${config.model}, or choose another provider with an API key.`;
  }
  return `I could not reach ${label} at ${maskBaseUrl(config.baseUrl)}. Check the API key, base URL, and network connection.`;
}

function missingProviderMessage(config: BrainConfig): string {
  if (config.provider === "ollama") {
    return "Ollama does not need an API key, but it must be running before Iris can think locally.";
  }
  return `${providerLabel(config.provider)} needs an API key before Iris can use it.`;
}

function providerLabel(provider: AiProvider): string {
  return PROVIDER_PRESETS.find((item) => item.provider === provider)?.label || provider;
}

async function safeResponseText(response: Response): Promise<string> {
  const text = (await response.text()).replace(/\s+/g, " ").trim();
  return text.slice(0, 240) || response.statusText;
}

function maskBaseUrl(value: string): string {
  return value.replace(/([?&]key=)[^&]+/i, "$1redacted");
}