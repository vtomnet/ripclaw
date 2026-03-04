import base64
from openai import OpenAI

client = OpenAI()

with open("dot.png", 'rb') as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

response = client.responses.create(
    model="gpt-5.2",
    input=[{
        "role": "user",
        "content": [
            { "type": "input_text", "text": "return the x,y coordinates of the red dot" },
            { "type": "input_image", "image_url": f"data:image/png;base64,{b64_img}" }
        ]
    }]
)

print(response.output_text)
