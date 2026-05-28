export type Emotion = "happy" | "sad" | "curious" | "thinking" | "excited" | "neutral";
export type AiProvider = "ollama" | "openai" | "anthropic" | "gemini" | "groq" | "deepseek" | "moonshot" | "zhipu" | "mistral";

export type ProviderSettings = {
  provider: AiProvider;
  apiKey: string;
  model: string;
  baseUrl: string;
  remember: boolean;
};

export type ProviderPreset = {
  provider: AiProvider;
  label: string;
  defaultModel: string;
  needsApiKey: boolean;
  baseUrl: string;
  models: ModelOption[];
};

export type ModelOption = {
  value: string;
  label: string;
  note: string;
  vendor?: string;
  openWeights?: boolean;
};

export type VisionDetection = {
  id: string;
  label: string;
  score: number;
  zone: string;
  bbox: [number, number, number, number];
  area: number;
  near: boolean;
};

export type VisionMetrics = {
  detector: string;
  summary: string;
  lighting: string;
  motion: string;
  brightness: number;
  motionLevel: number;
  frameSize: string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "iris";
  text: string;
  emotion?: Emotion;
  at: number;
};

export type BrainHealth = {
  ok: boolean;
  configured: boolean;
  reachable: boolean | null;
  provider: string;
  model: string;
  baseUrl: string;
  detail?: string;
  voice?: VoiceHealth;
  providers?: Array<Pick<ProviderPreset, "provider" | "label" | "defaultModel" | "needsApiKey">>;
};

export type VoiceHealth = {
  configured: boolean;
  provider: "deepgram" | "browser";
  model: string;
  inputProvider?: "deepgram" | "browser";
  outputProvider?: "deepgram" | "browser";
  listenModel?: string;
  speakModel?: string;
};

export type BrainReply = {
  text: string;
  emotion: Emotion;
  provider: string;
  model: string;
};

export const PROVIDER_PRESETS: ProviderPreset[] = [
  {
    provider: "ollama",
    label: "Ollama",
    defaultModel: "qwen2.5:7b",
    needsApiKey: false,
    baseUrl: "http://localhost:11434",
    models: [
      { value: "qwen2.5:7b", label: "Qwen 2.5 7B", note: "stronger installed local default", vendor: "Alibaba", openWeights: true },
      { value: "qwen2.5:3b", label: "Qwen 2.5 3B", note: "faster local fallback", vendor: "Alibaba", openWeights: true },
      { value: "llama3.1:8b", label: "Llama 3.1 8B", note: "strong balanced local reasoning", vendor: "Meta", openWeights: true },
      { value: "llama3.2:3b", label: "Llama 3.2 3B", note: "fast general chat", vendor: "Meta", openWeights: true },
      { value: "llama3.2:1b", label: "Llama 3.2 1B", note: "quickest local fallback", vendor: "Meta", openWeights: true },
      { value: "qwen2.5-coder:3b", label: "Qwen Coder 3B", note: "coding-focused local model", vendor: "Alibaba", openWeights: true },
      { value: "phi3:mini", label: "Phi-3 Mini", note: "small CPU-friendly model", vendor: "Microsoft", openWeights: true },
      { value: "moondream:latest", label: "Moondream", note: "local vision-language model", openWeights: true }
    ]
  },
  {
    provider: "openai",
    label: "OpenAI",
    defaultModel: "gpt-4o-mini",
    needsApiKey: true,
    baseUrl: "https://api.openai.com/v1",
    models: [
      { value: "gpt-4o-mini", label: "GPT-4o mini", note: "fast low-cost default" },
      { value: "gpt-4o", label: "GPT-4o", note: "higher capability" }
    ]
  },
  {
    provider: "anthropic",
    label: "Anthropic",
    defaultModel: "claude-3-5-sonnet-latest",
    needsApiKey: true,
    baseUrl: "https://api.anthropic.com/v1",
    models: [
      { value: "claude-3-5-sonnet-latest", label: "Claude 3.5 Sonnet", note: "strong reasoning and writing" },
      { value: "claude-3-5-haiku-latest", label: "Claude 3.5 Haiku", note: "fast replies" }
    ]
  },
  {
    provider: "gemini",
    label: "Google Gemini",
    defaultModel: "gemini-2.0-flash",
    needsApiKey: true,
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
    models: [
      { value: "gemini-2.0-flash", label: "Gemini 2.0 Flash", note: "fast multimodal family" },
      { value: "gemini-1.5-pro", label: "Gemini 1.5 Pro", note: "larger context" }
    ]
  },
  {
    provider: "groq",
    label: "Groq",
    defaultModel: "llama-3.1-8b-instant",
    needsApiKey: true,
    baseUrl: "https://api.groq.com/openai/v1",
    models: [
      { value: "llama-3.1-8b-instant", label: "Llama 3.1 8B Instant", note: "very fast open-weight serving", vendor: "Meta", openWeights: true },
      { value: "llama-3.3-70b-versatile", label: "Llama 3.3 70B Versatile", note: "larger open-weight model", vendor: "Meta", openWeights: true },
      { value: "mixtral-8x7b-32768", label: "Mixtral 8x7B", note: "open-weight mixture model", vendor: "Mistral", openWeights: true }
    ]
  },
  {
    provider: "deepseek",
    label: "DeepSeek",
    defaultModel: "deepseek-v4",
    needsApiKey: true,
    baseUrl: "https://api.deepseek.com/v1",
    models: [
      { value: "deepseek-v4", label: "DeepSeek V4", note: "requested flagship model" },
      { value: "deepseek-chat", label: "DeepSeek Chat", note: "general assistant alias" },
      { value: "deepseek-reasoner", label: "DeepSeek Reasoner", note: "reasoning-focused alias" }
    ]
  },
  {
    provider: "moonshot",
    label: "Kimi / Moonshot",
    defaultModel: "kimi-2.6",
    needsApiKey: true,
    baseUrl: "https://api.moonshot.ai/v1",
    models: [
      { value: "kimi-2.6", label: "Kimi 2.6", note: "requested Kimi model" },
      { value: "kimi-latest", label: "Kimi Latest", note: "provider latest alias" },
      { value: "moonshot-v1-128k", label: "Moonshot 128K", note: "long-context fallback" }
    ]
  },
  {
    provider: "zhipu",
    label: "GLM / Zhipu",
    defaultModel: "glm-4.7",
    needsApiKey: true,
    baseUrl: "https://open.bigmodel.cn/api/paas/v4",
    models: [
      { value: "glm-4.7", label: "GLM 4.7", note: "requested GLM model" },
      { value: "glm-4-plus", label: "GLM 4 Plus", note: "strong GLM fallback" },
      { value: "glm-4-air", label: "GLM 4 Air", note: "faster GLM fallback" }
    ]
  },
  {
    provider: "mistral",
    label: "Mistral",
    defaultModel: "mistral-large-latest",
    needsApiKey: true,
    baseUrl: "https://api.mistral.ai/v1",
    models: [
      { value: "mistral-large-latest", label: "Mistral Large Latest", note: "latest flagship alias" },
      { value: "mistral-medium-latest", label: "Mistral Medium Latest", note: "balanced latest alias" },
      { value: "mistral-small-latest", label: "Mistral Small Latest", note: "fast latest alias" },
      { value: "codestral-latest", label: "Codestral Latest", note: "coding-focused alias" }
    ]
  }
];