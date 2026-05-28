import { Camera, CameraOff, Loader2, Mic, MicOff, RotateCcw, Send, Volume2, VolumeX } from "lucide-react";
import { motion } from "framer-motion";
import type { FormEvent, RefObject } from "react";

import type { BrainHealth, ChatMessage, Emotion, ProviderSettings, VisionDetection, VisionMetrics } from "../lib/types";
import { PROVIDER_PRESETS } from "../lib/types";

type ConversationPanelProps = {
  messages: ChatMessage[];
  draft: string;
  pending: boolean;
  onDraftChange: (value: string) => void;
  onSubmit: () => void;
};

export function ConversationPanel({ messages, draft, pending, onDraftChange, onSubmit }: ConversationPanelProps) {
  const submit = (event: FormEvent) => {
    event.preventDefault();
    onSubmit();
  };

  return (
    <section className="panel conversation-panel" aria-label="Conversation">
      <div className="panel-heading">
        <span>Conversation</span>
        {pending && <Loader2 className="spin" size={18} aria-hidden="true" />}
      </div>
      <div className="messages" aria-live="polite">
        {messages.length === 0 ? <p className="empty-state">Ready.</p> : null}
        {messages.map((message) => (
          <motion.div
            className={`message ${message.role}`}
            key={message.id}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
          >
            <span>{message.text}</span>
          </motion.div>
        ))}
      </div>
      <form className="composer" onSubmit={submit}>
        <input
          aria-label="Message Iris"
          value={draft}
          onChange={(event) => onDraftChange(event.target.value)}
          placeholder="Message Iris"
          disabled={pending}
        />
        <button className="icon-button primary" type="submit" disabled={pending || !draft.trim()} title="Send">
          <Send size={18} aria-hidden="true" />
        </button>
      </form>
    </section>
  );
}

type VisionPanelProps = {
  videoRef: RefObject<HTMLVideoElement>;
  enabled: boolean;
  status: string;
  error: string;
  detections: VisionDetection[];
  metrics: VisionMetrics;
  onStart: () => void;
  onStop: () => void;
};

export function VisionPanel({ videoRef, enabled, status, error, detections, metrics, onStart, onStop }: VisionPanelProps) {
  return (
    <section className="panel vision-panel" aria-label="Vision">
      <div className="panel-heading">
        <span>Vision</span>
        <button className="icon-button" type="button" onClick={enabled ? onStop : onStart} title={enabled ? "Stop camera" : "Start camera"}>
          {enabled ? <CameraOff size={18} aria-hidden="true" /> : <Camera size={18} aria-hidden="true" />}
        </button>
      </div>
      <div className="video-frame">
        <video ref={videoRef} muted playsInline />
        <div className="vision-overlay" aria-hidden="true">
          {detections.slice(0, 10).map((item) => (
            <div className={`vision-box ${item.near ? "near" : ""}`} style={overlayBoxStyle(item, metrics.frameSize)} key={`box-${item.id}`}>
              <span>{item.near ? "near " : ""}{item.label} {Math.round(item.score * 100)}%</span>
            </div>
          ))}
          <div className="vision-hud">
            <strong>{metrics.detector}</strong>
            <span>{status} | {detections.length} objects | {metrics.lighting} light | {metrics.motion} motion</span>
          </div>
        </div>
        <span className={`status-dot ${enabled ? "on" : ""}`} />
      </div>
      <div className="vision-meta">
        <span>{status}</span>
        <span>{detections.length} objects</span>
      </div>
      <div className="vision-meta">
        <span>{metrics.lighting} light</span>
        <span>{metrics.motion} motion</span>
      </div>
      <p className="vision-summary">{metrics.summary}</p>
      {error ? <p className="error-text">{error}</p> : null}
      <div className="detections">
        {detections.length === 0 ? <p className="empty-state">No objects locked.</p> : null}
        {detections.slice(0, 8).map((item) => (
          <div className="detection" key={item.id}>
            <span>{item.label}</span>
            <small>{item.zone}</small>
            <strong>{Math.round(item.score * 100)}%</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

function overlayBoxStyle(item: VisionDetection, frameSize: string) {
  const [frameWidth, frameHeight] = frameSize.split("x").map((value) => Number(value));
  const width = Number.isFinite(frameWidth) && frameWidth > 0 ? frameWidth : 1;
  const height = Number.isFinite(frameHeight) && frameHeight > 0 ? frameHeight : 1;
  const left = 100 - ((item.bbox[0] + item.bbox[2]) / width) * 100;
  const top = (item.bbox[1] / height) * 100;
  const boxWidth = (item.bbox[2] / width) * 100;
  const boxHeight = (item.bbox[3] / height) * 100;
  return {
    left: `${Math.max(0, Math.min(100, left))}%`,
    top: `${Math.max(0, Math.min(100, top))}%`,
    width: `${Math.max(1, Math.min(100, boxWidth))}%`,
    height: `${Math.max(1, Math.min(100, boxHeight))}%`
  };
}

type ControlDockProps = {
  listening: boolean;
  speechSupported: boolean;
  voiceEnabled: boolean;
  onMic: () => void;
  onVoiceToggle: () => void;
  onReset: () => void;
};

export function ControlDock({ listening, speechSupported, voiceEnabled, onMic, onVoiceToggle, onReset }: ControlDockProps) {
  return (
    <nav className="control-dock" aria-label="Controls">
      <button className={`icon-button ${listening ? "active" : ""}`} type="button" onClick={onMic} disabled={!speechSupported} title="Microphone">
        {listening ? <MicOff size={20} aria-hidden="true" /> : <Mic size={20} aria-hidden="true" />}
      </button>
      <button className={`icon-button ${voiceEnabled ? "active" : ""}`} type="button" onClick={onVoiceToggle} title="Voice output">
        {voiceEnabled ? <Volume2 size={20} aria-hidden="true" /> : <VolumeX size={20} aria-hidden="true" />}
      </button>
      <button className="icon-button" type="button" onClick={onReset} title="Reset conversation">
        <RotateCcw size={20} aria-hidden="true" />
      </button>
    </nav>
  );
}

type StatusRibbonProps = {
  health: BrainHealth | null;
  settings: ProviderSettings;
  emotion: Emotion;
  detections: number;
};

export function StatusRibbon({ health, settings, emotion, detections }: StatusRibbonProps) {
  const selected = PROVIDER_PRESETS.find((item) => item.provider === settings.provider);
  const brainState = health?.configured === false ? "setup" : health?.reachable === false ? "offline" : health?.reachable === true ? "ready" : "configured";

  return (
    <header className="status-ribbon">
      <div>
        <strong>Digital Iris</strong>
        <span>{emotion}</span>
      </div>
      <div>
        <span>{selected?.label || health?.provider || "brain"}</span>
        <span>{settings.model || health?.model || "pending"}</span>
        <span>{health?.voice?.provider || "voice"}</span>
        <span>{brainState}</span>
        <span>{detections} seen</span>
      </div>
    </header>
  );
}

type ProviderPanelProps = {
  settings: ProviderSettings;
  onChange: (settings: ProviderSettings) => void;
};

export function ProviderPanel({ settings, onChange }: ProviderPanelProps) {
  const selected = PROVIDER_PRESETS.find((item) => item.provider === settings.provider) || PROVIDER_PRESETS[0];

  function patch(next: Partial<ProviderSettings>) {
    onChange({ ...settings, ...next });
  }

  function changeProvider(provider: ProviderSettings["provider"]) {
    const preset = PROVIDER_PRESETS.find((item) => item.provider === provider) || PROVIDER_PRESETS[0];
    onChange({
      ...settings,
      provider,
      model: preset.defaultModel,
      baseUrl: preset.baseUrl,
      apiKey: provider === "ollama" ? "" : settings.apiKey
    });
  }

  return (
    <section className="panel provider-panel" aria-label="Model provider">
      <div className="panel-heading">
        <span>Brain</span>
        <strong>{selected.label}</strong>
      </div>
      <label className="field">
        <span>Provider</span>
        <select value={settings.provider} onChange={(event) => changeProvider(event.target.value as ProviderSettings["provider"])}>
          {PROVIDER_PRESETS.map((preset) => (
            <option value={preset.provider} key={preset.provider}>
              {preset.label}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Model</span>
        <input value={settings.model} onChange={(event) => patch({ model: event.target.value })} list="digital-iris-models" />
      </label>
      <datalist id="digital-iris-models">
        {selected.models.map((model) => (
          <option value={model.value} key={model.value} />
        ))}
      </datalist>
      <div className="model-pills" aria-label="Recommended models">
        {selected.models.slice(0, 5).map((model) => (
          <button className={settings.model === model.value ? "selected" : ""} type="button" key={model.value} onClick={() => patch({ model: model.value })}>
            <span>{model.label}</span>
            <small>{model.note}</small>
          </button>
        ))}
      </div>
      <label className="field">
        <span>Base URL</span>
        <input value={settings.baseUrl} onChange={(event) => patch({ baseUrl: event.target.value })} />
      </label>
      {selected.needsApiKey ? (
        <label className="field">
          <span>API key</span>
          <input type="password" value={settings.apiKey} onChange={(event) => patch({ apiKey: event.target.value })} autoComplete="off" />
        </label>
      ) : null}
      <label className="check-field">
        <input type="checkbox" checked={settings.remember} onChange={(event) => patch({ remember: event.target.checked })} />
        <span>Remember provider</span>
      </label>
    </section>
  );
}