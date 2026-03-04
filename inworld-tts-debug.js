#!/usr/bin/env bun
/**
 * Debug version - logs all WebSocket messages
 */

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";

const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const authHeader = `Basic ${credentials}`;

const contextId = "ctx-" + Date.now();

console.log("Connecting to:", INWORLD_WS_URL);
console.log("Auth header:", authHeader.slice(0, 30) + "...");
console.log("Context ID:", contextId);

const ws = new WebSocket(INWORLD_WS_URL, {
  headers: { "Authorization": authHeader },
});

ws.onopen = () => {
  console.log("\n[WS] Connected");
  
  const createMsg = {
    create: {
      voiceId: "Dennis",
      modelId: "inworld-tts-1.5-max",
      bufferCharThreshold: 30,
      autoMode: true,
    },
    contextId: contextId,
  };
  
  console.log("\n[Send] Create context:", JSON.stringify(createMsg, null, 2));
  ws.send(JSON.stringify(createMsg));
};

ws.onmessage = (event) => {
  console.log("\n[Recv] Raw:", event.data);
  
  try {
    const msg = JSON.parse(event.data);
    console.log("[Recv] Parsed:", JSON.stringify(msg, null, 2));
    
    if (msg.result?.contextCreated) {
      console.log("\n[Send] Sending text chunk...");
      ws.send(JSON.stringify({
        send_text: { text: "Hello world" },
        contextId: contextId,
      }));
      
      setTimeout(() => {
        console.log("\n[Send] Flushing...");
        ws.send(JSON.stringify({ flush_context: {}, contextId: contextId }));
      }, 500);
      
      setTimeout(() => {
        console.log("\n[Send] Closing...");
        ws.send(JSON.stringify({ close_context: {}, contextId: contextId }));
        ws.close();
      }, 2000);
    }
  } catch (e) {
    console.error("[Error] Parse failed:", e);
  }
};

ws.onerror = (err) => {
  console.error("\n[WS Error]", err);
};

ws.onclose = (event) => {
  console.log("\n[WS] Closed", event.code, event.reason);
};
