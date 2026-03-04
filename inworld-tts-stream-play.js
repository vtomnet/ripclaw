#!/usr/bin/env bun
/**
 * Inworld AI TTS WebSocket Streaming Test with Audio Playback
 * Incrementally pushes text and plays audio as it streams back
 * 
 * Requirements: ffmpeg must be installed
 * 
 * Usage:
 *   INWORLD_API_KEY=xxx INWORLD_API_SECRET=yyy bun inworld-tts-stream-play.js
 */

import { spawn } from "child_process";
import { Readable } from "stream";

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";

// The text to synthesize (pushed incrementally)
const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

// Configuration
const VOICE_ID = "Dennis";
const MODEL_ID = "inworld-tts-1.5-max";
const WORDS_PER_CHUNK = 3; // Words per chunk
const CHUNK_DELAY_MS = 100; // Delay between chunks

// Get API credentials
const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

if (!apiKey || !apiSecret) {
  console.error("Error: INWORLD_API_KEY and INWORLD_API_SECRET must be set");
  process.exit(1);
}

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const authHeader = `Basic ${credentials}`;

// Audio playback using ffmpeg -> afplay (macOS) or aplay (Linux)
function createAudioPlayer() {
  const isMac = process.platform === "darwin";
  
  if (isMac) {
    // macOS: ffmpeg converts to AU format for afplay
    const ffmpeg = spawn("ffmpeg", [
      "-f", "s16le",
      "-ar", "16000",
      "-ac", "1",
      "-i", "pipe:0",
      "-f", "au",
      "-",
    ], { stdio: ["pipe", "pipe", "pipe"] });
    
    const afplay = spawn("afplay", ["-"], { stdio: ["pipe", "pipe", "pipe"] });
    ffmpeg.stdout.pipe(afplay.stdin);
    
    ffmpeg.stderr.on("data", () => {}); // Ignore ffmpeg stderr
    afplay.stderr.on("data", () => {});
    
    return {
      write: (data) => ffmpeg.stdin.write(data),
      end: () => {
        ffmpeg.stdin.end();
        setTimeout(() => afplay.kill(), 1000);
      },
    };
  } else {
    // Linux: aplay directly
    const aplay = spawn("aplay", [
      "-f", "S16_LE",
      "-r", "16000",
      "-c", "1",
    ], { stdio: ["pipe", "pipe", "pipe"] });
    
    aplay.stderr.on("data", () => {});
    
    return {
      write: (data) => aplay.stdin.write(data),
      end: () => {
        aplay.stdin.end();
        setTimeout(() => aplay.kill(), 1000);
      },
    };
  }
}

// Skip WAV header if present
function extractPCM(base64Audio) {
  const buffer = Buffer.from(base64Audio, "base64");
  // Check for RIFF/WAV header
  if (buffer.length > 44 && buffer.toString("ascii", 0, 4) === "RIFF") {
    return buffer.slice(44);
  }
  return buffer;
}

function connectWebSocket() {
  return new Promise((resolve, reject) => {
    const contextId = "ctx-" + Date.now();
    let player = null;
    let contextCreated = false;
    let pendingAudio = [];
    
    const ws = new WebSocket(INWORLD_WS_URL, {
      headers: { "Authorization": authHeader },
    });

    ws.onopen = () => {
      console.log("[WS] Connected");
      
      ws.send(JSON.stringify({
        create: {
          voiceId: VOICE_ID,
          modelId: MODEL_ID,
          bufferCharThreshold: 30,
          autoMode: true,
          timestampType: "WORD",
        },
        contextId: contextId,
      }));
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      
      if (msg.result?.contextCreated) {
        console.log(`[TTS] Context ready: ${msg.result.contextCreated.voiceId}`);
        contextCreated = true;
        player = createAudioPlayer();
        
        // Play any pending audio
        for (const audio of pendingAudio) {
          player.write(extractPCM(audio));
        }
        pendingAudio = [];
        
        resolve({ ws, contextId });
      }
      
      if (msg.result?.audioChunk) {
        const audioContent = msg.result.audioChunk.audioContent;
        const pcm = extractPCM(audioContent);
        
        if (player) {
          player.write(pcm);
        } else {
          pendingAudio.push(audioContent);
        }
        
        // Show word alignment if available
        const alignment = msg.result.audioChunk.timestampInfo?.wordAlignment;
        if (alignment) {
          const words = alignment.words.slice(0, 3).join(" ") + (alignment.words.length > 3 ? "..." : "");
          console.log(`[Audio] ${alignment.words.length} words, ${pcm.length} bytes PCM`);
        } else {
          console.log(`[Audio] ${pcm.length} bytes PCM`);
        }
      }
      
      if (msg.result?.flushCompleted) {
        console.log("[TTS] Flush completed");
      }
      
      if (msg.result?.status?.code !== 0) {
        console.error("[Error]", msg.result?.status?.message);
      }
    };

    ws.onerror = (err) => reject(err);
    
    ws.onclose = () => {
      console.log("[WS] Closed");
      if (player) player.end();
    };
  });
}

async function streamText(ws, contextId) {
  const words = FULL_TEXT.split(/(\s+)/).filter(w => w.length > 0);
  
  console.log(`\n[Stream] Starting: ${FULL_TEXT.length} chars, ~${words.length} tokens\n`);
  
  let buffer = [];
  
  for (let i = 0; i < words.length; i++) {
    buffer.push(words[i]);
    
    if (buffer.length >= WORDS_PER_CHUNK || i === words.length - 1) {
      const textChunk = buffer.join("");
      buffer = [];
      
      console.log(`[Send] "${textChunk.trim()}"`);
      
      ws.send(JSON.stringify({
        send_text: { text: textChunk },
        contextId: contextId,
      }));
      
      await new Promise(r => setTimeout(r, CHUNK_DELAY_MS));
    }
  }
  
  // Flush to force synthesis of any buffered text
  console.log("\n[Stream] Flushing...");
  ws.send(JSON.stringify({ flush_context: {}, contextId: contextId }));
  
  // Wait for final audio
  await new Promise(r => setTimeout(r, 1500));
  
  // Close context
  console.log("[Stream] Closing context...");
  ws.send(JSON.stringify({ close_context: {}, contextId: contextId }));
  
  await new Promise(r => setTimeout(r, 500));
  ws.close();
}

async function main() {
  console.log("Inworld AI TTS WebSocket Streaming Test\n");
  console.log("=" .repeat(50));
  console.log(`Text: "${FULL_TEXT}"\n`);
  
  const { ws, contextId } = await connectWebSocket();
  await streamText(ws, contextId);
  
  console.log("\nDone!");
  process.exit(0);
}

main().catch(err => {
  console.error("Fatal error:", err);
  process.exit(1);
});
