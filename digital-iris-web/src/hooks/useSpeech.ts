import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";

const MAX_DEEPGRAM_RECORDING_MS = 12000;

type SpeechRecognitionLike = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: { results: ArrayLike<{ 0: { transcript: string } }> }) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
};

type SpeechWindow = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

export function useSpeech(onTranscript: (text: string) => void, deepgramEnabled = false) {
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const microphoneStreamRef = useRef<MediaStream | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const recordingTimeoutRef = useRef<number | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const [listening, setListening] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const SpeechRecognition = useMemo(() => {
    const speechWindow = window as SpeechWindow;
    return speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition;
  }, []);

  const mediaRecorderSupported = useMemo(() => typeof MediaRecorder !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia), []);

  const stopListening = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
      return;
    }
    recognitionRef.current?.stop();
    cleanupMicrophone(microphoneStreamRef, recordingTimeoutRef);
    setListening(false);
  }, []);

  const startBrowserListening = useCallback(() => {
    if (!SpeechRecognition) {
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = "en-US";
    recognition.onresult = (event) => {
      const lastResult = event.results[event.results.length - 1];
      const transcript = lastResult?.[0]?.transcript?.trim();
      if (transcript) {
        onTranscript(transcript);
      }
    };
    recognition.onend = () => setListening(false);
    recognition.onerror = () => setListening(false);
    recognitionRef.current = recognition;
    setListening(true);
    recognition.start();
  }, [SpeechRecognition, listening, onTranscript]);

  const startDeepgramListening = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false
      });
      microphoneStreamRef.current = stream;
      recordingChunksRef.current = [];
      const mimeType = preferredAudioMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordingChunksRef.current.push(event.data);
        }
      };
      recorder.onerror = () => {
        cleanupMicrophone(microphoneStreamRef, recordingTimeoutRef);
        setListening(false);
      };
      recorder.onstop = () => {
        const chunks = recordingChunksRef.current;
        recordingChunksRef.current = [];
        const type = recorder.mimeType || mimeType || chunks[0]?.type || "audio/webm";
        cleanupMicrophone(microphoneStreamRef, recordingTimeoutRef);
        setListening(false);
        if (chunks.length) {
          void transcribeWithDeepgram(new Blob(chunks, { type })).then((text) => {
            if (text) {
              onTranscript(text);
            }
          });
        }
      };
      setListening(true);
      recorder.start(250);
      recordingTimeoutRef.current = window.setTimeout(() => stopListening(), MAX_DEEPGRAM_RECORDING_MS);
    } catch {
      cleanupMicrophone(microphoneStreamRef, recordingTimeoutRef);
      if (SpeechRecognition) {
        startBrowserListening();
      } else {
        setListening(false);
      }
    }
  }, [SpeechRecognition, onTranscript, startBrowserListening, stopListening]);

  const startListening = useCallback(() => {
    if (listening) {
      return;
    }
    if (deepgramEnabled && mediaRecorderSupported) {
      void startDeepgramListening();
      return;
    }
    startBrowserListening();
  }, [deepgramEnabled, listening, mediaRecorderSupported, startBrowserListening, startDeepgramListening]);

  useEffect(
    () => () => {
      stopListening();
      cleanupAudio(audioRef, audioUrlRef);
      window.speechSynthesis?.cancel();
    },
    [stopListening]
  );

  const speak = useCallback(
    async (text: string) => {
      if (!voiceEnabled) {
        return;
      }
      const spoken = await speakWithDeepgram(text, audioRef, audioUrlRef);
      if (spoken || !("speechSynthesis" in window)) {
        return;
      }
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 0.96;
      utterance.pitch = 1.08;
      window.speechSynthesis.speak(utterance);
    },
    [voiceEnabled]
  );

  return {
    speechSupported: mediaRecorderSupported || Boolean(SpeechRecognition),
    listening,
    voiceEnabled,
    setVoiceEnabled,
    startListening,
    stopListening,
    speak
  };
}

async function speakWithDeepgram(
  text: string,
  audioRef: MutableRefObject<HTMLAudioElement | null>,
  audioUrlRef: MutableRefObject<string | null>
): Promise<boolean> {
  try {
    const response = await fetch("/api/voice/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    if (!response.ok) {
      return false;
    }
    const audioBlob = await response.blob();
    cleanupAudio(audioRef, audioUrlRef);
    const audioUrl = URL.createObjectURL(audioBlob);
    const audio = new Audio(audioUrl);
    audioRef.current = audio;
    audioUrlRef.current = audioUrl;
    audio.onended = () => cleanupAudio(audioRef, audioUrlRef);
    await audio.play();
    return true;
  } catch {
    return false;
  }
}

function cleanupAudio(audioRef: MutableRefObject<HTMLAudioElement | null>, audioUrlRef: MutableRefObject<string | null>) {
  audioRef.current?.pause();
  audioRef.current = null;
  if (audioUrlRef.current) {
    URL.revokeObjectURL(audioUrlRef.current);
    audioUrlRef.current = null;
  }
}

async function transcribeWithDeepgram(audio: Blob): Promise<string> {
  try {
    const response = await fetch("/api/voice/transcribe", {
      method: "POST",
      headers: { "Content-Type": audio.type || "application/octet-stream" },
      body: audio
    });
    if (!response.ok) {
      return "";
    }
    const data = (await response.json()) as { text?: string };
    return String(data.text || "").trim();
  } catch {
    return "";
  }
}

function preferredAudioMimeType() {
  const options = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  return options.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function cleanupMicrophone(streamRef: MutableRefObject<MediaStream | null>, timeoutRef: MutableRefObject<number | null>) {
  if (timeoutRef.current !== null) {
    window.clearTimeout(timeoutRef.current);
    timeoutRef.current = null;
  }
  streamRef.current?.getTracks().forEach((track) => track.stop());
  streamRef.current = null;
}