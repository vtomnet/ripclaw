#!/bin/bash
# Simple pocket-tts client - send text and get audio
# Usage: ./tts.sh "Your text here" [output.wav]

TEXT="${1:-Hello world}"
OUT="${2:-output.wav}"
HOST="${TTS_HOST:-localhost}"
PORT="${TTS_PORT:-8000}"

curl -s -X POST "http://${HOST}:${PORT}/tts" \
    -F "text=${TEXT}" \
    > "$OUT" && echo "Saved to $OUT" || echo "Failed"
