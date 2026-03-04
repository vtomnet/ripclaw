#!/usr/bin/env bun
/**
 * Inworld AI TTS WebSocket Streaming Test
 * Incrementally pushes text and plays audio as it streams back
 */

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";

// The text to synthesize (will be pushed incrementally)
const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

// Configuration
const VOICE_ID = "Dennis";
const MODEL_ID = "inworld-tts-1.5-max";
const CHUNK_SIZE = 10; // Characters per chunk
const CHUNK_DELAY_MS = 50; // Delay between chunks

// Get API credentials from environment
const apiKey = process.env.INWORLD_API_KEY;
const apiSecret = process.env.INWORLD_API_SECRET;

if (!apiKey || !apiSecret) {
  console.error("Error: INWORLD_API_KEY and INWORLD_API_SECRET must be set");
  console.error("Usage: INWORLD_API_KEY=xxx INWORLD_API_SECRET=yyy bun inworld-tts-stream.js");
  process.exit(1);
}

// Create Basic auth header
const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const authHeader = `Basic ${credentials}`;

// Audio playback state
const audioBuffers = [];
let audioContext = null;
let nextPlayTime = 0;
let contextId = "ctx-" + Date.now();

async function playAudioChunk(base64Audio) {
  const pcmData = Buffer.from(base64Audio, "base64");
  
  // Skip WAV header if present (44 bytes for standard WAV)
  const audioData = pcmData.slice(pcmData.toString("ascii", 0, 4) === "RIFF" ? 44 : 0);
  
  // Write PCM data directly to stdout for ffmpeg/aplay playback
  // Using aplay on Linux: bun inworld-tts-stream.js | aplay -f S16_LE -r 16000 -c 1
  // Using ffmpeg on macOS: bun inworld-tts-stream.js | ffmpeg -f s16le -ar 16000 -ac 1 -i pipe:0 -f au - | afplay -
  process.stdout.write(audioData);
}

function connectWebSocket() {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(INWORLD_WS_URL, {
      headers: {
        "Authorization": authHeader,
      },
    });

    ws.onopen = () => {
      console.error("WebSocket connected");
      
      // Create context
      const createMsg = {
        create: {
          voiceId: VOICE_ID,
          modelId: MODEL_ID,
          bufferCharThreshold: 50,
          autoMode: true,
          timestampType: "WORD",
        },
        contextId: contextId,
      };
      
      ws.send(JSON.stringify(createMsg));
      resolve(ws);
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      
      if (msg.result?.contextCreated) {
        console.error(`Context created: ${msg.result.contextId}`);
        console.error(`  Voice: ${msg.result.contextCreated.voiceId}`);
        console.error(`  Model: ${msg.result.contextCreated.modelId}`);
        console.error(`  Audio: ${msg.result.contextCreated.audioConfig.audioEncoding} @ ${msg.result.contextCreated.audioConfig.sampleRateHertz}Hz`);
      }
      
      if (msg.result?.audioChunk) {
        const chunk = msg.result.audioChunk;
        console.error(`Received audio chunk: ${chunk.audioContent.length} chars, ${chunk.usage?.processedCharactersCount || 0} chars processed`);
        
        // Play audio immediately as it arrives
        playAudioChunk(chunk.audioContent);
      }
      
      if (msg.result?.flushCompleted) {
        console.error("Flush completed");
      }
      
      if (msg.result?.contextClosed) {
        console.error("Context closed");
      }
      
      if (msg.result?.status?.code !== 0) {
        console.error("Error:", msg.result?.status?.message || "Unknown error");
      }
    };

    ws.onerror = (error) => {
      console.error("WebSocket error:", error.message);
      reject(error);
    };

    ws.onclose = () => {
      console.error("WebSocket closed");
    };
  });
}

async function streamText(ws) {
  const words = FULL_TEXT.split(/(\s+)/); // Split keeping whitespace
  
  console.error(`\nStreaming text (${FULL_TEXT.length} chars, ${words.length} tokens)...\n`);
  
  let buffer = "";
  
  for (let i = 0; i < words.length; i++) {
    const word = words[i];
    buffer += word;
    
    // Send when buffer reaches threshold or at end
    if (buffer.length >= CHUNK_SIZE || i === words.length - 1) {
      const textToSend = buffer;
      buffer = "";
      
      const sendMsg = {
        send_text: {
          text: textToSend,
        },
        contextId: contextId,
      };
      
      console.error(`Sending: "${textToSend.replace(/\n/g, '\\n')}"`);
      ws.send(JSON.stringify(sendMsg));
      
      // Small delay between chunks
      await new Promise(r => setTimeout(r, CHUNK_DELAY_MS));
    }
  }
  
  // Flush remaining text
  console.error("\nFlushing context...");
  ws.send(JSON.stringify({
    flush_context: {},
    contextId: contextId,
  }));
  
  // Wait a bit for final audio, then close
  await new Promise(r => setTimeout(r, 2000));
  
  console.error("Closing context...");
  ws.send(JSON.stringify({
    close_context: {},
    contextId: contextId,
  }));
  
  await new Promise(r => setTimeout(r, 500));
  ws.close();
}

async function main() {
  console.error("Inworld AI TTS WebSocket Streaming Test\n");
  console.error("=" .repeat(50));
  
  // Output usage info for audio playback
  console.error("\nAudio output format: LINEAR16 PCM @ 16000Hz mono");
  console.error("Pipe this script to a player:");
  console.error("  Linux:  bun inworld-tts-stream.js | aplay -f S16_LE -r 16000 -c 1");
  console.error("  macOS:  bun inworld-tts-stream.js | ffmpeg -f s16le -ar 16000 -ac 1 -i pipe:0 -f au - | afplay -");
  console.error("\n");
  
  const ws = await connectWebSocket();
  await streamText(ws);
  
  console.error("\nDone!");
}

main().catch(console.error);
