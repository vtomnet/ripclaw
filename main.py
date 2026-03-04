#!/usr/bin/env python3
"""
Voice Agent with Qwen3-ASR (MLX) + Smart Turn v3.2 + Inworld TTS

Flow: Mic -> Qwen3-ASR (mlx-audio) -> Smart Turn -> OpenRouter -> Inworld TTS -> Speaker
"""

import asyncio
import base64
import json
import os
import random
import re
import signal
import tempfile
import time
import wave
from dataclasses import dataclass
from typing import AsyncGenerator, Callable

import aiohttp
from mlx_audio.stt import load as load_stt

INWORLD_WS_URL = "wss://api.inworld.ai/tts/v1/voice:streamBidirectional"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
INWORLD_JWT_KEY = os.environ.get("INWORLD_JWT_KEY")
INWORLD_JWT_SECRET = os.environ.get("INWORLD_JWT_SECRET")

QWEN3_ASR_MODEL = os.environ.get("QWEN3_ASR_MODEL", "mlx-community/Qwen3-ASR-0.6B-8bit")
QWEN3_ASR_LANGUAGE = os.environ.get("QWEN3_ASR_LANGUAGE", "English")


async def stream_openrouter_words(session: aiohttp.ClientSession, messages: list[dict]) -> AsyncGenerator[str, None]:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    payload = {
        "model": "moonshotai/kimi-k2.5",
        "messages": messages,
        "stream": True,
        "provider": {"only": ["baseten", "moonshot"], "sort": "latency"},
    }

    async with session.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"OpenRouter error {resp.status}: {body}")

        word_buffer = ""
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                if word_buffer:
                    yield word_buffer
                return

            try:
                item = json.loads(data)
                content = item.get("choices", [{}])[0].get("delta", {}).get("content")
            except Exception:
                content = None

            if not content:
                continue

            print(content, end="", flush=True)
            text = word_buffer + content
            word_buffer = ""

            if not re.search(r"\s$", content):
                last_space = text.rfind(" ")
                last_newline = text.rfind("\n")
                last_break = max(last_space, last_newline)
                if last_break >= 0:
                    word_buffer = text[last_break + 1 :]
                    done = text[:last_break]
                    for word in [w for w in re.split(r"\s+", done) if w]:
                        yield word
                else:
                    word_buffer = text
            else:
                for word in [w for w in re.split(r"\s+", text) if w]:
                    yield word


def is_phrase_boundary(buf: str) -> bool:
    return bool(
        re.search(r'"\s*$', buf)
        or re.search(r"[.!?]\s*$", buf)
        or re.search(r"[,]\s+$", buf)
        or re.search(r"\s+[-–—]\s+", buf)
    )


async def stream_phrases(words: AsyncGenerator[str, None], output_fn: Callable[[str], asyncio.Future]):
    buffer = ""
    first = True
    async for word in words:
        if first:
            buffer = word
            first = False
        else:
            buffer += " " + word

        word_count = buffer.count(" ") + 1
        if is_phrase_boundary(buffer) and word_count >= 3:
            await output_fn(buffer)
            buffer = ""
            first = True

    if buffer:
        await output_fn(buffer)


TURN_USER_SPEAKING = "user_speaking"
TURN_USER_MAYBE_FINISHED = "user_maybe_finished"
TURN_USER_FINISHED = "user_finished"


class SmartTurnDetector:
    def __init__(self, on_turn_complete: Callable[[str], None]):
        self.min_speech_duration = 300
        self.max_silence_before_maybe = 300
        self.max_silence_before_finished = 800
        self.short_utterance_threshold = 600
        self.short_utterance_silence = 500

        self.state = TURN_USER_FINISHED
        self.last_speech_time = 0
        self.speech_start_time = 0
        self.transcript_buffer = ""
        self.on_turn_complete = on_turn_complete

    def process_transcript(self, text: str, is_final: bool = False):
        now = int(time.time() * 1000)
        has_speech = bool(text.strip())

        if has_speech:
            if self.state == TURN_USER_FINISHED:
                self.state = TURN_USER_SPEAKING
                self.speech_start_time = now
                print("[Turn] User started speaking", flush=True)

            self.last_speech_time = now
            self.transcript_buffer = text
        else:
            silence_duration = now - self.last_speech_time
            speech_duration = self.last_speech_time - self.speech_start_time
            if self.state == TURN_USER_SPEAKING and self.last_speech_time > 0:
                short = speech_duration < self.short_utterance_threshold
                threshold = self.short_utterance_silence if short else self.max_silence_before_finished
                if silence_duration >= threshold:
                    self.state = TURN_USER_FINISHED
                    final = self.transcript_buffer
                    self.transcript_buffer = ""
                    self.last_speech_time = 0
                    print(f"[Turn] User finished ({'short' if short else 'normal'} utterance, {speech_duration}ms)")
                    self.on_turn_complete(final)
                elif silence_duration >= self.max_silence_before_maybe:
                    self.state = TURN_USER_MAYBE_FINISHED

        if is_final and self.state != TURN_USER_FINISHED:
            self.state = TURN_USER_FINISHED
            final = self.transcript_buffer
            self.transcript_buffer = ""
            print("[Turn] Force final - user finished")
            self.on_turn_complete(final)


class QwenASRClient:
    def __init__(self, model_name: str, language: str, on_final: Callable[[str], None]):
        self.model_name = model_name
        self.language = language
        self.on_final = on_final
        self.model = None
        self.recorder = None
        self.read_task = None
        self.process_task = None
        self.running = False
        self.buffer = bytearray()
        self.sample_rate = 16000
        self.bytes_per_sample = 2
        self.chunk_duration_ms = 1000
        self.chunk_size = int((self.sample_rate * self.chunk_duration_ms / 1000) * self.bytes_per_sample)
        self.audio_queue: asyncio.Queue[bytes] = asyncio.Queue()

    async def connect(self):
        print(f"[Qwen3-ASR] Loading model: {self.model_name}")
        self.model = await asyncio.to_thread(load_stt, self.model_name)
        print(f"[Qwen3-ASR] Model loaded. Language: {self.language}")

    async def start_recording(self):
        self.running = True
        self.buffer.clear()
        self.recorder = await asyncio.create_subprocess_exec(
            "sox",
            "-d",
            "-t",
            "raw",
            "-r",
            "16000",
            "-c",
            "1",
            "-b",
            "16",
            "-e",
            "signed-integer",
            "-",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.read_task = asyncio.create_task(self._read_loop())
        self.process_task = asyncio.create_task(self._process_loop())
        print("[Qwen3-ASR] Recording started (sox -> 16kHz PCM)")

    async def stop_recording(self):
        self.running = False
        if self.recorder and self.recorder.returncode is None:
            self.recorder.terminate()
            try:
                await asyncio.wait_for(self.recorder.wait(), timeout=2)
            except asyncio.TimeoutError:
                self.recorder.kill()
        self.recorder = None

        if self.buffer:
            await self.audio_queue.put(bytes(self.buffer))
            self.buffer.clear()

        if self.read_task:
            self.read_task.cancel()
        if self.process_task:
            await self.audio_queue.put(b"")
            await asyncio.gather(self.process_task, return_exceptions=True)
        print("[Qwen3-ASR] Recording stopped")

    async def _read_loop(self):
        assert self.recorder and self.recorder.stdout
        while self.running:
            chunk = await self.recorder.stdout.read(4096)
            if not chunk:
                break
            self.buffer.extend(chunk)
            if len(self.buffer) >= self.chunk_size:
                await self.audio_queue.put(bytes(self.buffer))
                self.buffer.clear()

    async def _process_loop(self):
        while True:
            data = await self.audio_queue.get()
            if data == b"":
                return
            text = await self._transcribe_chunk(data)
            if text:
                self.on_final(text)

    async def _transcribe_chunk(self, pcm: bytes) -> str:
        if not self.model or not pcm:
            return ""

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm)

            result = await asyncio.to_thread(self.model.generate, tmp.name, language=self.language)
            text = (getattr(result, "text", "") or "").strip()
            return text


@dataclass
class MP3Player:
    proc: asyncio.subprocess.Process

    def write(self, data: bytes):
        if self.proc.stdin:
            self.proc.stdin.write(data)

    async def end(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        await self.proc.wait()


async def create_mp3_player() -> MP3Player:
    proc = await asyncio.create_subprocess_exec(
        "ffplay",
        "-nodisp",
        "-autoexit",
        "-hide_banner",
        "-loglevel",
        "error",
        "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    return MP3Player(proc)


async def main():
    if not INWORLD_JWT_KEY or not INWORLD_JWT_SECRET:
        raise RuntimeError("INWORLD_JWT_KEY and INWORLD_JWT_SECRET must be set")

    context_id = f"ctx-{int(time.time() * 1000)}"
    credentials = base64.b64encode(f"{INWORLD_JWT_KEY}:{INWORLD_JWT_SECRET}".encode()).decode()

    print("========================================")
    print("Voice Agent: Qwen3-ASR (MLX) + Smart Turn + Inworld TTS")
    print("========================================\n")

    async with aiohttp.ClientSession() as session:
        player = await create_mp3_player()
        total_bytes = 0
        last_audio_time = 0.0
        close_task: asyncio.Task | None = None
        pending_close = False
        flush_completed = False

        asr_client: QwenASRClient | None = None

        async def send_to_inworld(ws: aiohttp.ClientWebSocketResponse, chunk: str):
            print(f"[Agent] \"{chunk}\"")
            await ws.send_json({"send_text": {"text": chunk}, "contextId": context_id})
            await asyncio.sleep(0.06 + random.random() * 0.04)

        async with session.ws_connect(
            INWORLD_WS_URL,
            headers={"Authorization": f"Basic {credentials}"},
            heartbeat=30,
        ) as ws:

            async def on_turn_complete(transcript: str):
                nonlocal asr_client
                if not transcript.strip():
                    return
                print(f"\n[User] {transcript}")
                print("[Agent] Processing...\n")
                if asr_client:
                    await asr_client.stop_recording()

                messages = [
                    {"role": "system", "content": "You are a helpful voice assistant. Keep responses concise and natural."},
                    {"role": "user", "content": transcript},
                ]

                try:
                    await stream_phrases(
                        stream_openrouter_words(session, messages),
                        lambda chunk: send_to_inworld(ws, chunk),
                    )
                    print("\n[Send] Final flush...")
                    await ws.send_json({"flush_context": {}, "contextId": context_id})
                except Exception as e:
                    print(f"[OpenRouter Error] {e}")

            turn_detector = SmartTurnDetector(
                on_turn_complete=lambda text: asyncio.create_task(on_turn_complete(text))
            )

            asr_client = QwenASRClient(
                model_name=QWEN3_ASR_MODEL,
                language=QWEN3_ASR_LANGUAGE,
                on_final=lambda text: turn_detector.process_transcript(text, True),
            )
            await asr_client.connect()

            await ws.send_json(
                {
                    "create": {
                        "voiceId": "Dennis",
                        "modelId": "inworld-tts-1.5-max",
                        "bufferCharThreshold": 20,
                        "autoMode": True,
                    },
                    "contextId": context_id,
                }
            )

            async def try_close():
                nonlocal pending_close, flush_completed, close_task
                while True:
                    if (time.time() * 1000) - last_audio_time < 500:
                        await asyncio.sleep(0.5)
                        continue
                    print("[Send] Closing context...")
                    await ws.send_json({"close_context": {}, "contextId": context_id})
                    pending_close = False
                    flush_completed = False
                    print("\n🎤 Listening for next input...\n")
                    await asr_client.start_recording()
                    close_task = None
                    return

            loop = asyncio.get_running_loop()
            stop_event = asyncio.Event()

            def _sigint(*_):
                stop_event.set()

            loop.add_signal_handler(signal.SIGINT, _sigint)

            while not stop_event.is_set():
                msg = await ws.receive()
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue

                data = json.loads(msg.data)

                context_created = data.get("result", {}).get("contextCreated")
                if context_created:
                    print(f"[TTS] Voice: {context_created.get('voiceId')}")
                    print(f"[TTS] Model: {context_created.get('modelId')}\n")
                    await asr_client.start_recording()
                    print("\n🎤 Speak now... (Press Ctrl+C to exit)\n")

                audio_chunk = data.get("result", {}).get("audioChunk")
                if audio_chunk:
                    blob = base64.b64decode(audio_chunk.get("audioContent", ""))
                    total_bytes += len(blob)
                    last_audio_time = time.time() * 1000
                    player.write(blob)
                    usage = audio_chunk.get("usage", {})
                    print(
                        f"[Audio] {len(blob)} bytes (total: {total_bytes}, chars: {usage.get('processedCharactersCount', 0)})"
                    )
                    if pending_close and close_task:
                        close_task.cancel()
                        close_task = asyncio.create_task(asyncio.sleep(5))
                        close_task.add_done_callback(lambda _: asyncio.create_task(try_close()))

                if data.get("result", {}).get("flushCompleted"):
                    print("[TTS] Flush completed")
                    if not flush_completed:
                        flush_completed = True
                        pending_close = True
                        if close_task:
                            close_task.cancel()
                        close_task = asyncio.create_task(asyncio.sleep(1))
                        close_task.add_done_callback(lambda _: asyncio.create_task(try_close()))

        if asr_client:
            await asr_client.stop_recording()
        print(f"\n[Done] Total audio: {total_bytes} bytes")
        await player.end()


if __name__ == "__main__":
    asyncio.run(main())
