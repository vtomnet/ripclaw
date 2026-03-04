#!/bin/bash
# pocket-tts-client.sh - Send text to pocket-tts HTTP API and save audio

set -e

# Configuration
HOST="${POCKET_TTS_HOST:-localhost}"
PORT="${POCKET_TTS_PORT:-8000}"
BASE_URL="http://${HOST}:${PORT}"
OUTPUT_FILE="${POCKET_TTS_OUTPUT:-./output.wav}"

# Usage function
usage() {
    echo "Usage: $0 [OPTIONS] <text>"
    echo ""
    echo "Environment variables:"
    echo "  POCKET_TTS_HOST    - Server host (default: localhost)"
    echo "  POCKET_TTS_PORT    - Server port (default: 8000)"
    echo "  POCKET_TTS_OUTPUT  - Output file (default: ./output.wav)"
    echo "  POCKET_TTS_VOICE   - Voice URL or predefined voice"
    echo ""
    echo "Options:"
    echo "  -o <file>     Output file (overrides POCKET_TTS_OUTPUT)"
    echo "  -v <voice>    Voice URL or predefined voice (overrides POCKET_TTS_VOICE)"
    echo "  -h            Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 'Hello world'"
    echo "  $0 -o hello.wav 'Hello world'"
    echo "  POCKET_TTS_VOICE=leia $0 'May the force be with you'"
    exit 1
}

# Parse arguments
VOICE_URL="${POCKET_TTS_VOICE:-}"
while getopts "o:v:h" opt; do
    case $opt in
        o) OUTPUT_FILE="$OPTARG" ;;
        v) VOICE_URL="$OPTARG" ;;
        h) usage ;;
        *) usage ;;
    esac
done
shift $((OPTIND-1))

# Get text argument
TEXT="$*"
if [ -z "$TEXT" ]; then
    echo "Error: No text provided"
    usage
fi

echo "Sending TTS request..."
echo "  Server:  ${BASE_URL}"
echo "  Text:    ${TEXT}"
echo "  Output:  ${OUTPUT_FILE}"
[ -n "$VOICE_URL" ] && echo "  Voice:   ${VOICE_URL}"

# Build curl command
CURL_OPTS="-s -X POST"
CURL_OPTS="${CURL_OPTS} -F 'text=${TEXT}'"
[ -n "$VOICE_URL" ] && CURL_OPTS="${CURL_OPTS} -F 'voice_url=${VOICE_URL}'"

# Send request and save output
eval "curl ${CURL_OPTS} '${BASE_URL}/tts'" > "$OUTPUT_FILE"

if [ -s "$OUTPUT_FILE" ]; then
    echo "Success! Audio saved to: ${OUTPUT_FILE}"
    ls -lh "$OUTPUT_FILE"
else
    echo "Error: No audio received or empty response"
    rm -f "$OUTPUT_FILE"
    exit 1
fi
