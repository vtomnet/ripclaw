#!/usr/bin/env bun
/**
 * Inworld AI TTS WebSocket Streaming Test
 * Incrementally pushes text and plays MP3 audio as it streams back
 */

import { spawn } from "child_process";

const INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional";
const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";
const FULL_TEXT = `he mentioned this in a backend banter podcast interview where he said "I pronounce it ghosty... yeah, the TTY" - though he doesn't have strong preferences about how others say it`;

// const SPLIT_TEXT = [
//   `he mentioned this in a backend banter podcast interview where he said `,
//   `"I pronounce it ghosty... yeah, the TTY"`,
//   ` - though he doesn't have strong preferences about how others say it`,
// ];

const openrouterKey = process.env.OPENROUTER_API_KEY;

/**
 * Stream from OpenRouter and yield words as they arrive.
 * Handles mid-word splits across chunks by buffering incomplete words.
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
  let wordBuffer = ""; // Incomplete word from previous chunk

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    lineBuffer += decoder.decode(value, { stream: true });
    const lines = lineBuffer.split("\n");
    lineBuffer = lines.pop(); // Keep incomplete line in buffer

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const data = line.slice(6);

      if (data === "[DONE]") {
        // Flush buffered word before exiting
        if (wordBuffer.length > 0) {
          yield wordBuffer;
        }
        return;
      }

      try {
        const json = JSON.parse(data);
        const content = json.choices?.[0]?.delta?.content;
        if (content) {
          // Write raw text to stdout
          process.stdout.write(content);

          // Prepend any incomplete word from previous chunk
          const text = wordBuffer + content;
          wordBuffer = "";

          // Check if content ends mid-word (no trailing whitespace)
          if (!/\s$/.test(content)) {
            // Find last whitespace to determine complete vs incomplete
            const lastSpaceIdx = text.lastIndexOf(" ");
            const lastNewlineIdx = text.lastIndexOf("\n");
            const lastBreakIdx = Math.max(lastSpaceIdx, lastNewlineIdx);

            if (lastBreakIdx >= 0) {
              // Buffer the incomplete word for next chunk
              wordBuffer = text.slice(lastBreakIdx + 1);
              const completeText = text.slice(0, lastBreakIdx);
              const words = completeText.split(/\s+/).filter(w => w.length > 0);
              for (const word of words) yield word;
            } else {
              // Entire content is one incomplete word
              wordBuffer = text;
            }
          } else {
            // Content ends with whitespace, all words are complete
            const words = text.split(/\s+/).filter(w => w.length > 0);
            for (const word of words) yield word;
          }
        }
      } catch {
        // Ignore malformed JSON
      }
    }
  }

  // Flush any remaining buffered word (if stream ends without [DONE])
  if (wordBuffer.length > 0) {
    yield wordBuffer;
  }
}

/**
 * Generator that yields words from text.
 */
function* streamWords(text) {
  const words = text.split(/\s+/);
  for (const word of words) {
    if (word.length > 0) yield word;
  }
}

/**
 * Check if buffer ends with a phrase boundary.
 * Returns true for: ", ", ". ", "? ", "! ", ", " followed by non-boundary
 */
function isPhraseBoundary(buffer) {
  // Quote followed by space or end
  if (/"\s*$/.test(buffer)) return true;
  // Sentence-ending punctuation followed by space or end
  if (/[.!?]\s*$/.test(buffer)) return true;
  // Comma followed by space
  if (/[,]\s+$/.test(buffer)) return true;
  // Dash/em-dash at start of clause (spaced)
  if (/\s+[-–—]\s+/.test(buffer)) return true;
  return false;
}

/**
 * Accumulate words from (async) generator, flush on phrase boundaries.
 * Calls outputFn(chunk) when a boundary is hit and chunk has >=3 words.
 */
async function streamPhrases(wordGenerator, outputFn) {
  let buffer = "";
  let first = true;

  for await (const word of wordGenerator) {
    // Add space before word (except first)
    if (first) {
      buffer = word;
      first = false;
    } else {
      buffer += " " + word;
    }

    // Check if we hit a boundary and have >=3 words (space count + 1)
    const spaceCount = (buffer.match(/ /g) || []).length;
    const wordCount = spaceCount + 1;

    if (isPhraseBoundary(buffer) && wordCount >= 3) {
      await outputFn(buffer);
      buffer = "";
      first = true;
    }
  }

  // Flush any remaining text (even if <3 words)
  if (buffer.length > 0) {
    await outputFn(buffer);
  }
}

const apiKey = process.env.INWORLD_JWT_KEY;
const apiSecret = process.env.INWORLD_JWT_SECRET;

if (!apiKey || !apiSecret) {
  console.error("Error: INWORLD_API_KEY and INWORLD_API_SECRET must be set");
  process.exit(1);
}

const credentials = Buffer.from(`${apiKey}:${apiSecret}`).toString("base64");
const contextId = "ctx-" + Date.now();

console.error("Inworld AI TTS WebSocket Streaming Test");
console.error("========================================");
console.error(`Text: "${FULL_TEXT}"\n`);

// Create MP3 player process (ffplay or afplay with mp3 support)
function createMP3Player() {
  // Try ffplay first (handles streaming MP3 well)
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
    // Fallback: save to file and play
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

ws.onopen = () => {
  console.error("[WS] Connected\n");
  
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

function tryClose() {
  const timeSinceLastAudio = Date.now() - lastAudioTime;
  if (timeSinceLastAudio < 500) {
    // Audio arrived recently, wait more
    closeTimer = setTimeout(tryClose, 500);
    return;
  }
  console.error("[Send] Closing context...");
  ws.send(JSON.stringify({ close_context: {}, contextId: contextId }));
  ws.close();
}

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  
  if (msg.result?.contextCreated) {
    console.error(`[TTS] Voice: ${msg.result.contextCreated.voiceId}`);
    console.error(`[TTS] Model: ${msg.result.contextCreated.modelId}\n`);

    // Output function that sends to Inworld
    const sendToInworld = async (chunk) => {
      console.error(`[Send] "${chunk}"`);
      ws.send(JSON.stringify({
        send_text: { text: chunk },
        contextId: contextId,
      }));
      // Small delay to simulate natural streaming
      await new Promise(r => setTimeout(r, 60 + Math.random() * 40));
    };

    // Stream words from OpenRouter, accumulate into phrase chunks, send on boundaries
    console.error(`[Stream] Starting OpenRouter → Inworld TTS pipeline...\n`);
    
    const messages = [
      { role: "system", content: "You are a helpful assistant." },
      { role: "user", content: "Tell me a short story about a robot learning to speak." },
    ];
    
    streamPhrases(streamOpenRouterWords(messages), sendToInworld).then(() => {
      console.error("\n[Send] Final flush...");
      ws.send(JSON.stringify({ flush_context: {}, contextId: contextId }));
    }).catch(err => {
      console.error("[OpenRouter Error]", err);
      ws.close();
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
    
    // If we're pending close and got new audio, reschedule the close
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
      // Wait until no audio has arrived for 1 second, then close
      closeTimer = setTimeout(tryClose, 1000);
    }
  }
};

ws.onclose = () => {
  if (closeTimer) clearTimeout(closeTimer);
  console.error(`\n[Done] Total audio: ${totalBytes} bytes`);
  if (player) {
    player.end();
    player.onExit(() => process.exit(0));
  } else {
    process.exit(0);
  }
};

ws.onerror = (err) => console.error("[Error]", err);
