import { useCallback, useEffect, useRef, useState } from "react";

import { ControlDock, ConversationPanel, ProviderPanel, StatusRibbon, VisionPanel } from "./components/Panels";
import { IrisScene } from "./components/IrisScene";
import { useCameraVision } from "./hooks/useCameraVision";
import { useSpeech } from "./hooks/useSpeech";
import { askIris, fetchHealth, newMessage } from "./lib/api";
import type { BrainHealth, ChatMessage, Emotion, ProviderSettings } from "./lib/types";
import { PROVIDER_PRESETS } from "./lib/types";

const STORAGE_KEY = "digital-iris.provider-settings";

export default function App() {
  const vision = useCameraVision();
  const messagesRef = useRef<ChatMessage[]>([]);
  const submitRef = useRef<(text: string) => void>(() => undefined);
  const speakingTimeoutRef = useRef<number | null>(null);
  const [health, setHealth] = useState<BrainHealth | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [emotion, setEmotion] = useState<Emotion>("curious");
  const [providerSettings, setProviderSettings] = useState<ProviderSettings>(() => loadProviderSettings());

  const speech = useSpeech((text) => submitRef.current(text), Boolean(health?.voice?.configured));

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    void fetchHealth()
      .then((nextHealth) => {
        setHealth(nextHealth);
        if (localStorage.getItem(STORAGE_KEY)) {
          return;
        }
        const preset = PROVIDER_PRESETS.find((item) => item.provider === nextHealth.provider);
        if (!preset) {
          return;
        }
        setProviderSettings({
          provider: preset.provider,
          apiKey: "",
          model: nextHealth.model || preset.defaultModel,
          baseUrl: nextHealth.baseUrl || preset.baseUrl,
          remember: false
        });
      })
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    if (providerSettings.remember) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(providerSettingsForStorage(providerSettings)));
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  }, [providerSettings]);

  const submitText = useCallback(
    async (rawText: string) => {
      const text = rawText.trim();
      if (!text || pending) {
        return;
      }

      const userMessage = newMessage("user", text);
      const history = messagesRef.current;
      setMessages([...history, userMessage]);
      setDraft("");
      setPending(true);
      setEmotion("thinking");

      try {
        const reply = await askIris({
          message: text,
          history,
          cameraEnabled: vision.enabled,
          detections: vision.detections,
          metrics: vision.metrics,
          providerSettings
        });
        const irisMessage = newMessage("iris", reply.text, reply.emotion);
        setMessages((current) => [...current, irisMessage]);
        setEmotion(reply.emotion);
        setHealth((current) => (current ? { ...current, provider: reply.provider, model: reply.model } : current));
        setSpeaking(true);
          void speech.speak(reply.text);
        if (speakingTimeoutRef.current !== null) {
          window.clearTimeout(speakingTimeoutRef.current);
        }
        speakingTimeoutRef.current = window.setTimeout(() => setSpeaking(false), Math.min(7200, Math.max(1600, reply.text.length * 72)));
      } catch (error) {
        const text = error instanceof Error ? error.message : "Digital Iris could not answer right now.";
        setMessages((current) => [...current, newMessage("iris", text, "thinking")]);
        setEmotion("thinking");
      } finally {
        setPending(false);
      }
    },
    [pending, providerSettings, speech, vision.detections, vision.enabled]
  );

  useEffect(() => {
    submitRef.current = (text: string) => {
      void submitText(text);
    };
  }, [submitText]);

  const reset = useCallback(() => {
    setMessages([]);
    messagesRef.current = [];
    setEmotion("curious");
    window.speechSynthesis?.cancel();
    if (speakingTimeoutRef.current !== null) {
      window.clearTimeout(speakingTimeoutRef.current);
      speakingTimeoutRef.current = null;
    }
    setSpeaking(false);
  }, []);

  useEffect(
    () => () => {
      if (speakingTimeoutRef.current !== null) {
        window.clearTimeout(speakingTimeoutRef.current);
      }
    },
    []
  );

  return (
    <main className="app-shell">
      <StatusRibbon health={health} settings={providerSettings} emotion={emotion} detections={vision.detections.length} />

      <section className="stage" aria-label="Digital Iris face">
        <IrisScene emotion={emotion} speaking={speaking || pending} listening={speech.listening} />
      </section>

      <aside className="left-rail">
        <ConversationPanel messages={messages} draft={draft} pending={pending} onDraftChange={setDraft} onSubmit={() => void submitText(draft)} />
      </aside>

      <aside className="right-rail">
        <ProviderPanel settings={providerSettings} onChange={setProviderSettings} />
        <VisionPanel
          videoRef={vision.videoRef}
          enabled={vision.enabled}
          status={vision.status}
          error={vision.error}
          detections={vision.detections}
          metrics={vision.metrics}
          onStart={() => void vision.start()}
          onStop={vision.stop}
        />
      </aside>

      <ControlDock
        listening={speech.listening}
        speechSupported={speech.speechSupported}
        voiceEnabled={speech.voiceEnabled}
        onMic={speech.listening ? speech.stopListening : speech.startListening}
        onVoiceToggle={() => speech.setVoiceEnabled(!speech.voiceEnabled)}
        onReset={reset}
      />
    </main>
  );
}

function loadProviderSettings(): ProviderSettings {
  const preset = PROVIDER_PRESETS[0];
  const fallback: ProviderSettings = {
    provider: preset.provider,
    apiKey: "",
    model: preset.defaultModel,
    baseUrl: preset.baseUrl,
    remember: false
  };

  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (!saved) {
      return fallback;
    }
    const parsed = JSON.parse(saved) as Partial<ProviderSettings>;
    const match = PROVIDER_PRESETS.find((item) => item.provider === parsed.provider) || preset;
    return {
      provider: match.provider,
      apiKey: "",
      model: parsed.model || match.defaultModel,
      baseUrl: parsed.baseUrl || match.baseUrl,
      remember: Boolean(parsed.remember)
    };
  } catch {
    return fallback;
  }
}

function providerSettingsForStorage(settings: ProviderSettings): Omit<ProviderSettings, "apiKey"> {
  return {
    provider: settings.provider,
    model: settings.model,
    baseUrl: settings.baseUrl,
    remember: settings.remember
  };
}