import base64
from anthropic import Anthropic

with open("dot.png", 'rb') as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

client = Anthropic()
message = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": [
            { "type": "text", "text": "return the x,y coordinates of the red dot" },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64_img
                }
            }
        ]
    }]
)

print(message.content[0].text)
