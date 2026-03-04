#!/usr/bin/env bun
/**
 * Inworld AI TTS - Save to MP3 file and play
 */

import { spawn } from "child_process";
import { writeFileSync, appendFileSync, existsSync, unlinkSync } from "fs";

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";
const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const contextId = "ctx-" + Date.now();
const outputFile = "/tmp/inworld-output.mp3";

if (existsSync(outputFile)) unlinkSync(outputFile);

console.log("Inworld AI TTS - Save and Play\n");
console.log(`Text: "${FULL_TEXT}"\n`);

const ws = new WebSocket(INWORLD_WS_URL, {
  headers: { "Authorization": `Basic ${credentials}` },
});

let totalBytes = 0;

ws.onopen = () => {
  console.log("[WS] Connected");
  
  ws.send(JSON.stringify({
    create: {
      voiceId: "Dennis",
      modelId: "inworld-tts-1.5-max",
      bufferCharThreshold: 20,
      autoMode: true,
    },
    contextId: contextId,
  }));
};

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  
  if (msg.result?.contextCreated) {
    console.log(`[TTS] Voice: ${msg.result.contextCreated.voiceId}\n`);
    
    // Stream text word by word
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
      
      process.stdout.write(`\r[Progress] ${i}/${words.length} words `);
      ws.send(JSON.stringify({
        send_text: { text: chunk },
        contextId: contextId,
      }));
      
      setTimeout(sendNext, 50);
    };
    
    console.log("[Stream] Pushing text incrementally...\n");
    sendNext();
  }
  
  if (msg.result?.audioChunk) {
    const audioData = Buffer.from(msg.result.audioChunk.audioContent, "base64");
    totalBytes += audioData.length;
    appendFileSync(outputFile, audioData);
  }
};

ws.onclose = () => {
  console.log(`\n\n[Done] Saved ${totalBytes} bytes to ${outputFile}`);
  
  console.log("[Play] Playing audio...");
  const afplay = spawn("afplay", [outputFile]);
  afplay.on("close", () => {
    console.log("[Play] Finished");
    process.exit(0);
  });
};

ws.onerror = (err) => console.error("[Error]", err);
