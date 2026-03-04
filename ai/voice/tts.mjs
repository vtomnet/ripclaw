#!/usr/bin/env node
/**
 * tts.mjs - Send text to pocket-tts HTTP API and save audio
 * Usage: node tts.mjs [options] <text>
 */

import { writeFileSync } from 'fs';
import { argv, env, exit, stderr, stdout } from 'process';

// Configuration
const HOST = env.TTS_HOST ?? 'localhost';
const PORT = env.TTS_PORT ?? '8000';
const DEFAULT_OUTPUT = env.TTS_OUTPUT ?? './output.wav';
const DEFAULT_VOICE = env.TTS_VOICE ?? '';

function usage() {
  stdout.write(`
Usage: node tts.mjs [OPTIONS] <text>

Send text to pocket-tts HTTP API and save the generated audio.

Environment variables:
  TTS_HOST     Server host (default: localhost)
  TTS_PORT     Server port (default: 8000)
  TTS_OUTPUT   Default output file (default: ./output.wav)
  TTS_VOICE    Default voice URL or predefined voice name

Options:
  -o, --output <file>    Output file (default: ./output.wav)
  -v, --voice <voice>    Voice URL or predefined voice name
  -h, --help             Show this help

Examples:
  node tts.mjs "Hello world"
  node tts.mjs -o hello.wav "Hello world"
  node tts.mjs -v alba "Hello from Alba"
  TTS_VOICE=leia TTS_PORT=8080 node tts.mjs "Custom voice"

Predefined voices: alba, marius, javert, jean, fantine, cosette, eponine, azelma
`);
  exit(0);
}

function error(msg) {
  stderr.write(`Error: ${msg}\n`);
  exit(1);
}

async function main() {
  const args = argv.slice(2);
  let outputFile = DEFAULT_OUTPUT;
  let voiceUrl = DEFAULT_VOICE;
  const textParts = [];

  // Parse arguments
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    
    if (arg === '-h' || arg === '--help') {
      usage();
    } else if (arg === '-o' || arg === '--output') {
      if (++i >= args.length) error('Missing value for --output');
      outputFile = args[i];
    } else if (arg === '-v' || arg === '--voice') {
      if (++i >= args.length) error('Missing value for --voice');
      voiceUrl = args[i];
    } else if (arg.startsWith('-')) {
      error(`Unknown option: ${arg}`);
    } else {
      textParts.push(arg);
    }
  }

  const text = textParts.join(' ');
  if (!text) {
    error('No text provided');
    usage();
  }

  const baseUrl = `http://${HOST}:${PORT}`;
  
  stdout.write(`Sending TTS request...\n`);
  stdout.write(`  Server:  ${baseUrl}\n`);
  stdout.write(`  Text:    ${text}\n`);
  stdout.write(`  Output:  ${outputFile}\n`);
  if (voiceUrl) stdout.write(`  Voice:   ${voiceUrl}\n`);

  // Build form data
  const formData = new FormData();
  formData.append('text', text);
  if (voiceUrl) formData.append('voice_url', voiceUrl);

  try {
    const response = await fetch(`${baseUrl}/tts`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errText = await response.text().catch(() => 'Unknown error');
      error(`HTTP ${response.status}: ${errText}`);
    }

    const buffer = Buffer.from(await response.arrayBuffer());
    writeFileSync(outputFile, buffer);
    
    stdout.write(`Success! Audio saved to: ${outputFile} (${buffer.length} bytes)\n`);
  } catch (err) {
    error(`Request failed: ${err.message}`);
  }
}

main();
