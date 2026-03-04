#!/usr/bin/env python3
"""Streaming mic transcription with Silero VAD (v6+) + Qwen3-ASR (MLX)."""

import argparse
import os
import signal
import subprocess
import tempfile
import wave

import numpy as np
import torch
from mlx_audio.stt import load as load_stt
from silero_vad import VADIterator, load_silero_vad


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream mic -> Silero VAD -> Qwen3-ASR")
    p.add_argument("--model", default="mlx-community/Qwen3-ASR-0.6B-8bit")
    p.add_argument("--language", default="English")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--frame-ms", type=int, default=32, help="Silero VAD frame size (32ms @16k = 512 samples)")
    p.add_argument("--min-utterance-ms", type=int, default=300)
    p.add_argument("--max-utterance-s", type=float, default=20.0)
    p.add_argument("--min-chars", type=int, default=2)
    return p.parse_args()


def pcm_to_wav_path(pcm: bytes, sample_rate: int) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return tmp.name


def transcribe_utterance(stt_model, pcm: bytes, sample_rate: int, language: str) -> str:
    wav_path = pcm_to_wav_path(pcm, sample_rate)
    try:
        result = stt_model.generate(wav_path, language=language)
        return (getattr(result, "text", "") or "").strip()
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def main() -> None:
    args = parse_args()
    if args.sample_rate not in (8000, 16000):
        raise ValueError("Silero VAD supports 8000 or 16000 sample rate")

    stt_model = load_stt(args.model)
    vad_model = load_silero_vad()
    vad = VADIterator(vad_model, sampling_rate=args.sample_rate)

    frame_samples = int(args.sample_rate * args.frame_ms / 1000)
    frame_bytes = frame_samples * 2
    min_utt_bytes = int(args.sample_rate * (args.min_utterance_ms / 1000.0) * 2)
    max_utt_bytes = int(args.sample_rate * args.max_utterance_s * 2)

    print(f"[ASR] {args.model}")
    print("[VAD] silero-vad (v6+ API via pip package)")
    print(f"[Mic] {args.sample_rate}Hz mono 16-bit, frame={args.frame_ms}ms")
    print("🎤 Speak now... (Ctrl+C to stop)\n")

    proc = subprocess.Popen(
        [
            "sox",
            "-d",
            "-t",
            "raw",
            "-r",
            str(args.sample_rate),
            "-c",
            "1",
            "-b",
            "16",
            "-e",
            "signed-integer",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    running = True
    speech_active = False
    utterance = bytearray()

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)

    def finalize_utterance(reason: str):
        nonlocal utterance, speech_active
        if len(utterance) < min_utt_bytes:
            utterance.clear()
            speech_active = False
            return
        text = transcribe_utterance(stt_model, bytes(utterance), args.sample_rate, args.language)
        if len(text) >= args.min_chars:
            print(f"[{reason}] {text}", flush=True)
        utterance.clear()
        speech_active = False

    try:
        while running and proc.stdout:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break

            pcm_i16 = np.frombuffer(chunk, dtype=np.int16)
            pcm_f32 = (pcm_i16.astype(np.float32) / 32768.0).copy()
            event = vad(torch.from_numpy(pcm_f32), return_seconds=False)

            if event and "start" in event:
                speech_active = True
                utterance.extend(chunk)
                continue

            if speech_active:
                utterance.extend(chunk)

            if event and "end" in event and speech_active:
                finalize_utterance("speech_end")
                continue

            if speech_active and len(utterance) >= max_utt_bytes:
                finalize_utterance("max_len")

        if speech_active and utterance:
            finalize_utterance("flush")
    finally:
        vad.reset_states()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
