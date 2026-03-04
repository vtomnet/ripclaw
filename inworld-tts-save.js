#!/usr/bin/env bun
/**
 * Inworld AI TTS - Save to file and play
 */

import { spawn } from "child_process";
import { writeFileSync, appendFileSync, existsSync, unlinkSync } from "fs";

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";
const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

if (!apiKey || !apiSecret) {
  console.error("Error: INWORLD_API_KEY and INWORLD_API_SECRET must be set");
  process.exit(1);
}

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const contextId = "ctx-" + Date.now();
const outputFile = "/tmp/inworld-tts-output.raw";

// Clean up old file
if (existsSync(outputFile)) unlinkSync(outputFile);

console.log("Inworld AI TTS Streaming Test");
console.log("==============================");
console.log(`Text: "${FULL_TEXT}"\n`);

function extractPCM(base64Audio) {
  const buffer = Buffer.from(base64Audio, "base64");
  if (buffer.length > 44 && buffer.toString("ascii", 0, 4) === "RIFF") {
    return buffer.slice(44);
  }
  return buffer;
}

function playAudio(file) {
  console.log("\nPlaying audio...");
  const afplay = spawn("afplay", [file]);
  afplay.on("close", () => {
    console.log("Playback finished");
    process.exit(0);
  });
}

const ws = new WebSocket(INWORLD_WS_URL, {
  headers: { "Authorization": `Basic ${credentials}` },
});

let totalBytes = 0;
let audioChunks = 0;

ws.onopen = () => {
  console.log("[WS] Connected");
  
  ws.send(JSON.stringify({
    create: {
      voiceId: "Dennis",
      modelId: "inworld-tts-1.5-max",
      bufferCharThreshold: 30,
      autoMode: true,
    },
    contextId: contextId,
  }));
};

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  
  if (msg.result?.contextCreated) {
    console.log(`[TTS] Voice: ${msg.result.contextCreated.voiceId}`);
    const config = msg.result.contextCreated.audioConfig;
    if (config) {
      console.log(`[TTS] Format: ${config.audioEncoding} @ ${config.sampleRateHertz}Hz\n`);
    } else {
      console.log(`[TTS] Format: LINEAR16 @ 16000Hz (default)\n`);
    }
    
    // Start streaming text
    const words = FULL_TEXT.split(/(\s+)/).filter(w => w.length > 0);
    let i = 0;
    
    const sendNext = () => {
      if (i >= words.length) {
        console.log("[Send] Flushing...");
        ws.send(JSON.stringify({ flush_context: {}, contextId: contextId }));
        setTimeout(() => {
          ws.send(JSON.stringify({ close_context: {}, contextId: contextId }));
          ws.close();
        }, 1000);
        return;
      }
      
      const chunk = words.slice(i, i + 2).join("");
      i += 2;
      
      console.log(`[Send] "${chunk.trim()}"`);
      ws.send(JSON.stringify({
        send_text: { text: chunk },
        contextId: contextId,
      }));
      
      setTimeout(sendNext, 80);
    };
    
    console.log("[Stream] Starting...\n");
    sendNext();
  }
  
  if (msg.result?.audioChunk) {
    const pcm = extractPCM(msg.result.audioChunk.audioContent);
    totalBytes += pcm.length;
    audioChunks++;
    
    appendFileSync(outputFile, pcm);
    
    const alignment = msg.result.audioChunk.timestampInfo?.wordAlignment;
    const wordCount = alignment ? alignment.words.length : 0;
    console.log(`[Audio] Chunk ${audioChunks}: ${wordCount} words, ${pcm.length} bytes (total: ${totalBytes})`);
  }
  
  if (msg.result?.flushCompleted) {
    console.log("[TTS] Flush completed");
  }
};

ws.onclose = () => {
  console.log(`\n[WS] Closed`);
  console.log(`Saved ${totalBytes} bytes to ${outputFile}`);
  
  // Convert to WAV and play
  const wavFile = "/tmp/inworld-tts-output.wav";
  const ffmpeg = spawn("ffmpeg", [
    "-f", "s16le",
    "-ar", "16000",
    "-ac", "1",
    "-i", outputFile,
    "-y", wavFile
  ]);
  
  ffmpeg.on("close", () => {
    console.log(`Converted to ${wavFile}`);
    playAudio(wavFile);
  });
};

ws.onerror = (err) => console.error("[Error]", err);
