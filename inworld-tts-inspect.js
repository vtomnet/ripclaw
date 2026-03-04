#!/usr/bin/env bun
/**
 * Inspect the actual audio format received from Inworld TTS
 */

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";
const FULL_TEXT = "Hello world test";

const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const contextId = "ctx-" + Date.now();

console.log("Inspecting audio format...\n");

const ws = new WebSocket(INWORLD_WS_URL, {
  headers: { "Authorization": `Basic ${credentials}` },
});

ws.onopen = () => {
  ws.send(JSON.stringify({
    create: {
      voiceId: "Dennis",
      modelId: "inworld-tts-1.5-max",
      bufferCharThreshold: 10,
      autoMode: true,
    },
    contextId: contextId,
  }));
};

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  
  if (msg.result?.contextCreated) {
    console.log("Context created");
    console.log("Full response:", JSON.stringify(msg.result.contextCreated, null, 2));
    
    ws.send(JSON.stringify({
      send_text: { text: FULL_TEXT, flush_context: {} },
      contextId: contextId,
    }));
  }
  
  if (msg.result?.audioChunk) {
    const audioContent = msg.result.audioChunk.audioContent;
    const buffer = Buffer.from(audioContent, "base64");
    
    console.log("\n=== Audio Chunk ===");
    console.log("Base64 length:", audioContent.length);
    console.log("Decoded bytes:", buffer.length);
    console.log("First 20 bytes (hex):", buffer.slice(0, 20).toString("hex"));
    console.log("First 20 bytes (ascii):", buffer.slice(0, 20).toString("ascii"));
    
    // Check for common headers
    const header = buffer.slice(0, 12).toString("ascii");
    if (header.startsWith("RIFF") && header.includes("WAVE")) {
      console.log("Format: WAV (RIFF/WAVE)");
    } else if (header.startsWith("OggS")) {
      console.log("Format: Ogg");
    } else if (header.startsWith("fLaC")) {
      console.log("Format: FLAC");
    } else if (buffer[0] === 0xff && (buffer[1] & 0xe0) === 0xe0) {
      console.log("Format: MP3 (possible)");
    } else {
      console.log("Format: Unknown/Raw");
    }
    
    // Save first chunk for inspection
    const fs = require("fs");
    fs.writeFileSync("/tmp/audio-chunk.bin", buffer);
    console.log("\nSaved to /tmp/audio-chunk.bin");
    
    setTimeout(() => {
      ws.send(JSON.stringify({ close_context: {}, contextId: contextId }));
      ws.close();
    }, 500);
  }
};

ws.onclose = () => {
  console.log("\nDone");
  process.exit(0);
};
