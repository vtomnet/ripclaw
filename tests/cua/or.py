import base64
import json
import os
import sys
import requests

base_url = "https://openrouter.ai/api/v1"
headers = {
    "Authorization": f"Bearer {os.getenv("OPENROUTER_API_KEY")}",
    "Content-Type": "application/json",
}

WIDTH, HEIGHT = 1024, 768
with open("dot.png", 'rb') as f:
    b64_img = base64.b64encode(f.read()).decode()

def run(model, reasoning=False, norm=None):
    response = requests.post(f"{base_url}/chat/completions", headers=headers, json={
        "model": model,
        "reasoning": {
            "enabled": reasoning,
        },
        "provider": {
            "only": ["moonshotai", "openai", "anthropic", "alibaba", "google-ai-studio", "z-ai", "xai"],
        },
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "return the x,y coordinates pinpointing the center of the red dot using the return_coords tool.",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64_img}"
                    }
                }
            ]
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "return_coords",
                "description": "Call this tool to return the coordinates",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                    },
                    "required": ["x", "y"],
                    "additionalProperties": False,
                },
            },
        }],
    }).json()

    try:
        print(f"{model}: {response['choices'][0]['message']['content']}")
        tool_call = response['choices'][0]['message']['tool_calls'][0]
        args = json.loads(tool_call['function']['arguments'])
        x = round(args['x'] * WIDTH / norm[0] if norm else args['x'])
        y = round(args['y'] * HEIGHT / norm[0] if norm else args['y'])
        return x, y
    except KeyError:
        print('Error:', json.dumps(response, indent=2), file=sys.stderr)
        raise

def dist(a, b):
    (x1, y1), (x2, y2) = a, b
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

REAL = (751, 275)

models = {
    # does not support image grounding
    # "x-ai/grok-4.1-fast": {},
    # "openai/gpt-5.2": {},

    # bad at image grounding
    # "z-ai/glm-4.6v": { 'norm': (1, 1) },

    # supports image grounding
    # "anthropic/claude-opus-4-6": {},
    # "anthropic/claude-sonnet-4-5": {},
    # "google/gemini-3.1-pro-preview": { 'reasoning': True, 'norm': (1000, 1000) },
    # "google/gemini-3-flash-preview": { 'norm': (1000, 1000) },
    # "moonshotai/kimi-k2.5": { 'norm': (1, 1) },
    # "qwen/qwen3.5-397b-a17b": { 'norm': (1000, 1000) },
    # "qwen/qwen3.5-35b-a3b": { 'norm': (1000, 1000) },

    # TODO test qwen3.5-9b, qwen3.5-4b, qwen3.5-2b, qwen3.5-0.8b
}

results = [{ 'model': model, 'c': run(model, **params) } for model, params in models.items()]

results.sort(key=lambda r: dist(r['c'], REAL))

print("\nReal:", REAL)
for result in results:
    print(result['model'], result['c'], dist(result['c'], REAL))
