# ripclaw

The AI that does things, fast.

features:
- soul.md
- hooks/heartbeat/cron
- realtime tts/stt
- built in skills
  - web (browser automation, etc)
  - ...
- nodes a la openclaw, e.g. control laptop or phone, or plug a usb stick into a monitor for canvas
- etc

the guiding principles of ripclaw are (in no order):
- reduce the E2E time from start of thought formulation in user's mind, to task completion, as much as possible (don't be slow)
- don't be annoying
- don't be insecure
- don't be expensive

## DON'T BE SLOW

Reduce the E2E time from start of thought formulation in user's mind, to task completion, as much as possible. This includes, but is not limited to, using fast models.

## DON'T BE ANNOYING

Complexity is annoying. Bad code is annoying. State is annoying. Latency/slowness is annoying. Dumb responses are annoying.

## DON'T BE INSECURE

"Insecure" is inherent and relative in the realm of agents. But, some ideas:
- make it easy to sandbox / sandboxed by default (what can we do beyond filesystem sandbox? lethal trifecta, etc)
- good, simple code reduces risk of CVEs

## DON'T BE EXPENSIVE

"Intelligence too cheap to meter"
This includes being fast and not annoying on a VPS or rpi.
Relatedly, no gpt-5.3-codex-spark yet.

---

Rough architecture:
- qwen3-asr or voxtral
- cerebras/gpt-oss or arbitrary llm with low ttft
- any tts model or specifically streaming tts model
- any smart llm for agent
