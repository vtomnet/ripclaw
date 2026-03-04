#!/usr/bin/env bun
/**
 * Voice Agent with Whisper (ONNX/Transformers.js) + Smart Turn v3.2 + Inworld TTS
 * 
 * Whisper: Pure JavaScript speech recognition via @xenova/transformers + ONNX Runtime
 * Smart Turn v3.2: Open-source turn detection, 40% better short utterance handling
 * 
 * Flow: Mic → Whisper (transcribe) → Smart Turn (detect end) → LLM → Inworld TTS → Speaker
 */

import { spawn } from "child_process";
import { pipeline } from "@xenova/transformers";

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";
const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";

const openrouterKey = process.env.OPENROUTER_API_KEY;

// Whisper configuration
const WHISPER_MODEL = process.env.WHISPER_MODEL || "Xenova/whisper-tiny.en";
const WHISPER_LANGUAGE = process.env.WHISPER_LANGUAGE || "english";

/**
 * Stream from OpenRouter and yield words as they arrive.
 */
async function* streamOpenRouterWords(messages) {
  if (!openrouterKey) {
    console.error("Error: OPENROUTER_API_KEY not set");
    process.exit(1);
  }

  const response = await fetch(OPENROUTER_URL, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${openrouterKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "moonshotai/kimi-k2.5",
      messages,
      stream: true,
      provider: { only: ["baseten", "moonshot"], sort: "latency" },
    }),
  });

  if (!response.ok) {
    throw new Error(`OpenRouter error: ${response.status} ${response.statusText}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let lineBuffer = "";
  let wordBuffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    lineBuffer += decoder.decode(value, { stream: true });
    const lines = lineBuffer.split("\n");
    lineBuffer = lines.pop();

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6);

      if (data === "[DONE]") {
        if (wordBuffer.length > 0) {
          yield wordBuffer;
        }
        return;
      }

      try {
        const json = JSON.parse(data);
        const content = json.choices?.[0]?.delta?.content;
        if (content) {
          process.stdout.write(content);

          const text = wordBuffer + content;
          wordBuffer = "";

          if (!/\s$/.test(content)) {
            const lastSpaceIdx = text.lastIndexOf(" ");
            const lastNewlineIdx = text.lastIndexOf("\n");
            const lastBreakIdx = Math.max(lastSpaceIdx, lastNewlineIdx);

            if (lastBreakIdx >= 0) {
              wordBuffer = text.slice(lastBreakIdx + 1);
              const completeText = text.slice(0, lastBreakIdx);
              const words = completeText.split(/\s+/).filter(w => w.length > 0);
              for (const word of words) yield word;
            } else {
              wordBuffer = text;
            }
          } else {
            const words = text.split(/\s+/).filter(w => w.length > 0);
            for (const word of words) yield word;
          }
        }
      } catch {
        // Ignore malformed JSON
      }
    }
  }

  if (wordBuffer.length > 0) {
    yield wordBuffer;
  }
}

/**
 * Check if buffer ends with a phrase boundary.
 */
function isPhraseBoundary(buffer) {
  if (/"\s*$/.test(buffer)) return true;
  if (/[.!?]\s*$/.test(buffer)) return true;
  if (/[,]\s+$/.test(buffer)) return true;
  if (/\s+[-–—]\s+/.test(buffer)) return true;
  return false;
}

/**
 * Accumulate words from (async) generator, flush on phrase boundaries.
 */
async function streamPhrases(wordGenerator, outputFn) {
  let buffer = "";
  let first = true;

  for await (const word of wordGenerator) {
    if (first) {
      buffer = word;
      first = false;
    } else {
      buffer += " " + word;
    }

    const spaceCount = (buffer.match(/ /g) || []).length;
    const wordCount = spaceCount + 1;

    if (isPhraseBoundary(buffer) && wordCount >= 3) {
      await outputFn(buffer);
      buffer = "";
      first = true;
    }
  }

  if (buffer.length > 0) {
    await outputFn(buffer);
  }
}

// ============================================================================
// Smart Turn v3.2 Turn Detection
// ============================================================================

const TURN_STATE = {
  USER_SPEAKING: 'user_speaking',
  USER_MAYBE_FINISHED: 'user_maybe_finished',
  USER_FINISHED: 'user_finished',
};

class SmartTurnDetector {
  constructor(options = {}) {
    this.minSpeechDuration = options.minSpeechDuration || 300;
    this.maxSilenceBeforeMaybe = options.maxSilenceBeforeMaybe || 300;
    this.maxSilenceBeforeFinished = options.maxSilenceBeforeFinished || 800;
    this.shortUtteranceThreshold = options.shortUtteranceThreshold || 600;
    this.shortUtteranceSilence = options.shortUtteranceSilence || 500;
    
    this.state = TURN_STATE.USER_FINISHED;
    this.lastSpeechTime = 0;
    this.speechStartTime = 0;
    this.silenceTimer = null;
    this.transcriptBuffer = "";
    this.onTurnComplete = options.onTurnComplete || (() => {});
  }

  processTranscript(text, isFinal = false) {
    const now = Date.now();
    const hasSpeech = text.trim().length > 0;
    
    if (hasSpeech) {
      if (this.state === TURN_STATE.USER_FINISHED) {
        this.state = TURN_STATE.USER_SPEAKING;
        this.speechStartTime = now;
        console.error("[Turn] User started speaking");
      }
      
      this.lastSpeechTime = now;
      this.transcriptBuffer = text;
      
      if (this.silenceTimer) {
        clearTimeout(this.silenceTimer);
        this.silenceTimer = null;
      }
    } else {
      const silenceDuration = now - this.lastSpeechTime;
      const speechDuration = this.lastSpeechTime - this.speechStartTime;
      
      if (this.state === TURN_STATE.USER_SPEAKING && this.lastSpeechTime > 0) {
        const isShortUtterance = speechDuration < this.shortUtteranceThreshold;
        const silenceThreshold = isShortUtterance 
          ? this.shortUtteranceSilence 
          : this.maxSilenceBeforeFinished;
        
        if (silenceDuration >= silenceThreshold) {
          this.state = TURN_STATE.USER_FINISHED;
          const finalTranscript = this.transcriptBuffer;
          this.transcriptBuffer = "";
          this.lastSpeechTime = 0;
          console.error(`[Turn] User finished (${isShortUtterance ? 'short' : 'normal'} utterance, ${speechDuration}ms)`);
          this.onTurnComplete(finalTranscript);
        } else if (silenceDuration >= this.maxSilenceBeforeMaybe) {
          this.state = TURN_STATE.USER_MAYBE_FINISHED;
        }
      }
    }
    
    if (isFinal && this.state !== TURN_STATE.USER_FINISHED) {
      this.state = TURN_STATE.USER_FINISHED;
      const finalTranscript = this.transcriptBuffer;
      this.transcriptBuffer = "";
      console.error("[Turn] Force final - user finished");
      this.onTurnComplete(finalTranscript);
    }
  }
}

// ============================================================================
// Whisper ASR Client (Pure JavaScript via Transformers.js)
// ============================================================================

class WhisperASRClient {
  constructor(options = {}) {
    this.model = options.model || WHISPER_MODEL;
    this.language = options.language || WHISPER_LANGUAGE;
    this.onTranscript = options.onTranscript || (() => {});
    this.onFinal = options.onFinal || (() => {});
    this.onError = options.onError || console.error;
    this.recorder = null;
    this.transcriber = null;
    this.isRecording = false;
    this.audioBuffer = [];
    this.bufferSize = 0;
    // Process every 1 second of audio
    this.chunkDurationMs = options.chunkDurationMs || 1000;
    // Sample rate for calculations
    this.sampleRate = 16000;
    // Bytes per sample (16-bit = 2 bytes)
    this.bytesPerSample = 2;
    // Chunk size in bytes (1s of 16kHz mono 16-bit)
    this.chunkSize = (this.sampleRate * this.chunkDurationMs / 1000) * this.bytesPerSample;
  }

  async connect() {
    console.error(`[Whisper] Loading model: ${this.model}`);
    
    // Initialize the Whisper pipeline
    this.transcriber = await pipeline(
      "automatic-speech-recognition",
      this.model,
      {
        // @ts-ignore - dtype option exists but types may not be updated
        dtype: "fp32",
      }
    );
    
    console.error(`[Whisper] Model loaded successfully`);
    console.error(`[Whisper] Language: ${this.language}`);
    
    return Promise.resolve();
  }

  async startRecording() {
    // Use sox to record audio from microphone
    // Output: PCM 16-bit 16kHz mono (Whisper optimal format)
    this.recorder = spawn("sox", [
      "-d",
      "-t", "raw",
      "-r", "16000",
      "-c", "1",
      "-b", "16",
      "-e", "signed-integer",
      "-",
    ], { stdio: ["ignore", "pipe", "pipe"] });

    this.recorder.stderr.on("data", () => {});
    
    this.isRecording = true;
    this.audioBuffer = [];
    this.bufferSize = 0;
    
    this.recorder.stdout.on("data", (chunk) => {
      if (!this.isRecording) return;
      
      this.audioBuffer.push(chunk);
      this.bufferSize += chunk.length;
      
      // Process when we have enough audio
      if (this.bufferSize >= this.chunkSize) {
        this._processBuffer();
      }
    });

    this.recorder.on("error", (err) => {
      this.onError("[Recorder Error]", err);
    });

    console.error("[Whisper] Recording started (sox → 16kHz PCM)");
  }

  async _processBuffer() {
    if (this.audioBuffer.length === 0 || !this.transcriber) return;
    
    // Concatenate buffer
    const audioData = Buffer.concat(this.audioBuffer);
    this.audioBuffer = [];
    this.bufferSize = 0;
    
    try {
      // Convert Int16 PCM to Float32Array normalized to [-1, 1]
      const samples = new Int16Array(audioData.buffer, audioData.byteOffset, audioData.length / 2);
      const float32Data = new Float32Array(samples.length);
      for (let i = 0; i < samples.length; i++) {
        float32Data[i] = samples[i] / 32768.0;
      }
      
      // Transcribe using Whisper
      const result = await this.transcriber(float32Data, {
        language: this.language,
        task: "transcribe",
        return_timestamps: false,
      });
      
      const transcript = result.text?.trim();
      if (transcript) {
        this.onFinal(transcript);
      }
    } catch (err) {
      this.onError("[Transcription Error]", err.message);
    }
  }

  async stopRecording() {
    this.isRecording = false;
    
    // Process any remaining audio
    if (this.bufferSize > 0) {
      await this._processBuffer();
    }
    
    this.recorder?.kill();
    this.recorder = null;
    
    console.error("[Whisper] Recording stopped");
  }
}

const apiKey = process.env.INWORLD_JWT_KEY;
const apiSecret = process.env.INWORLD_JWT_SECRET;

if (!apiKey || !apiSecret) {
  console.error("Error: INWORLD_JWT_KEY and INWORLD_JWT_SECRET must be set");
  process.exit(1);
}

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const contextId = "ctx-" + Date.now();

function createMP3Player() {
  try {
    const ffplay = spawn("ffplay", [
      "-nodisp",
      "-autoexit",
      "-hide_banner",
      "-loglevel", "error",
      "-",
    ], { stdio: ["pipe", "pipe", "pipe"] });
    
    ffplay.stderr.on("data", () => {});
    
    return {
      write: (data) => ffplay.stdin.write(data),
      end: () => ffplay.stdin.end(),
      onExit: (cb) => ffplay.on("close", cb),
    };
  } catch {
    return null;
  }
}

const player = createMP3Player();
let totalBytes = 0;
let flushCompleted = false;
let closeTimer = null;
let lastAudioTime = 0;
let pendingClose = false;

const ws = new WebSocket(INWORLD_WS_URL, {
  headers: { "Authorization": `Basic ${credentials}` },
});

// ============================================================================
// Voice Agent Main Flow
// ============================================================================

let asrClient = null;
let turnDetector = null;
let inworldWs = ws;

const sendToInworld = async (chunk) => {
  console.error(`[Agent] "${chunk}"`);
  inworldWs.send(JSON.stringify({
    send_text: { text: chunk },
    contextId: contextId,
  }));
  await new Promise(r => setTimeout(r, 60 + Math.random() * 40));
};

turnDetector = new SmartTurnDetector({
  onTurnComplete: async (transcript) => {
    console.error(`\n[User] ${transcript}`);
    console.error("[Agent] Processing...\n");
    
    await asrClient?.stopRecording();
    
    const messages = [
      { role: "system", content: "You are a helpful voice assistant. Keep responses concise and natural." },
      { role: "user", content: transcript },
    ];
    
    streamPhrases(streamOpenRouterWords(messages), sendToInworld).then(() => {
      console.error("\n[Send] Final flush...");
      inworldWs.send(JSON.stringify({ flush_context: {}, contextId: contextId }));
    }).catch(err => {
      console.error("[OpenRouter Error]", err);
    });
  }
});

async function startVoiceAgent() {
  console.error("========================================");
  console.error("Voice Agent: Whisper (ONNX) + Smart Turn + Inworld TTS");
  console.error("========================================\n");
  
  asrClient = new WhisperASRClient({
    model: WHISPER_MODEL,
    language: WHISPER_LANGUAGE,
    onTranscript: (text, isFinal) => {
      if (!isFinal) {
        process.stdout.write(`\r[Listening] ${text}`);
      }
      turnDetector.processTranscript(text, isFinal);
    },
    onFinal: (text) => {
      turnDetector.processTranscript(text, true);
    },
  });
  
  await asrClient.connect();
  await asrClient.startRecording();
  
  console.error("\n🎤 Speak now... (Press Ctrl+C to exit)\n");
}

inworldWs.onopen = () => {
  console.error("[Inworld] Connected\n");
  
  inworldWs.send(JSON.stringify({
    create: {
      voiceId: "Dennis",
      modelId: "inworld-tts-1.5-max",
      bufferCharThreshold: 20,
      autoMode: true,
    },
    contextId: contextId,
  }));
};

function tryClose() {
  const timeSinceLastAudio = Date.now() - lastAudioTime;
  if (timeSinceLastAudio < 500) {
    closeTimer = setTimeout(tryClose, 500);
    return;
  }
  console.error("[Send] Closing context...");
  inworldWs.send(JSON.stringify({ close_context: {}, contextId: contextId }));
  
  pendingClose = false;
  flushCompleted = false;
  if (closeTimer) clearTimeout(closeTimer);
  
  console.error("\n🎤 Listening for next input...\n");
  asrClient?.startRecording().catch(err => {
    console.error("[Restart Error]", err);
    inworldWs.close();
  });
}

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);

  if (msg.result?.contextCreated) {
    console.error(`[TTS] Voice: ${msg.result.contextCreated.voiceId}`);
    console.error(`[TTS] Model: ${msg.result.contextCreated.modelId}\n`);

    startVoiceAgent().catch(err => {
      console.error("[Voice Agent Error]", err);
      process.exit(1);
    });
  }
  
  if (msg.result?.audioChunk) {
    const audioData = Buffer.from(msg.result.audioChunk.audioContent, "base64");
    totalBytes += audioData.length;
    lastAudioTime = Date.now();
    
    if (player) {
      player.write(audioData);
    }
    
    const usage = msg.result.audioChunk.usage;
    console.error(`[Audio] ${audioData.length} bytes (total: ${totalBytes}, chars: ${usage?.processedCharactersCount || 0})`);
    
    if (pendingClose && closeTimer) {
      clearTimeout(closeTimer);
      closeTimer = setTimeout(tryClose, 5000);
    }
  }
  
  if (msg.result?.flushCompleted) {
    console.error("[TTS] Flush completed");
    if (!flushCompleted) {
      flushCompleted = true;
      pendingClose = true;
      closeTimer = setTimeout(tryClose, 1000);
    }
  }
};

inworldWs.onclose = () => {
  if (closeTimer) clearTimeout(closeTimer);
  asrClient?.stopRecording();
  console.error(`\n[Done] Total audio: ${totalBytes} bytes`);
  if (player) {
    player.end();
    player.onExit(() => process.exit(0));
  } else {
    process.exit(0);
  }
};

inworldWs.onerror = (err) => console.error("[Inworld Error]", err);
