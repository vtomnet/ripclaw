import fs from 'node:fs';

import { generateText, jsonSchema, tool } from 'ai';
import { openai } from '@ai-sdk/openai';
import { google } from '@ai-sdk/google';w
import { xai } from '@ai-sdk/xai';
import { anthropic } from '@ai-sdk/anthropic';
import { openrouter } from '@ai-sdk/openrouter';

const image = fs.readFileSync('dot.png');
const WIDTH = 1024, HEIGHT = 768;
const REAL_X = 751, REAL_Y = 725;

const TOOLS = {
  return_coords: tool({
    description: 'Call this tool to return the coordinates',
    inputSchema: jsonSchema({
      type: 'object',
      properties: {
        x: { type: 'number' },
        y: { type: 'number' },
      },
      required: ['x', 'y'],
      additionalProperties: false,
    }),
  }),
};

async function run(model, { reasoning = false, norm = null } = {}) {
  const result = await generateText({
    model,
    messages: [
      {
        role: 'user',
        content: [
          {
            type: 'text',
            text: 'return the x,y coordinates pinpointing the center of the red dot using the return_coords tool.',
          },
          {
            type: 'image',
            image,
          },
        ],
      },
    ],
    tools: TOOLS,
    providerOptions: {
      openrouter: {
        // reasoning: { enabled: reasoning },
        provider: { only: ['alibaba', 'z-ai'] },
      },
    },
  });

  console.log(`${modelId}: ${result.text}`);

  const toolCall = result.toolCalls?.find(call => call.toolName === 'return_coords');
  if (!toolCall) {
    throw new Error(`No return_coords tool call for ${modelId}`);
  }

  const { x, y } = toolCall.input;
  const normValue = norm ? norm[0] : null;
  const scaledX = Math.round(normValue ? (x * WIDTH) / normValue : x);
  const scaledY = Math.round(normValue ? (y * HEIGHT) / normValue : y);
  return [scaledX, scaledY];
}

const results = [
  // does not support image grounding
  // { 'grok-4.1-fast': await run(xai('grok-4.1-fast')) },
  // { 'gpt-5.2': await run(openai('gpt-5.2') },

  // supports image grounding
  // { 'claude-opus-4-6': await run(anthropic('claude-opus-4-6')) },
  { 'claude-sonnet-4-5': await run(anthropic('claude-sonnet-4-5')) },
  // { 'gemini-3-pro': await run(google('gemini-3-pro-preview'), { reasoning: true }) },
  { 'gemini-3-flash': await run(google('gemini-3-flash-preview'), { norm: [1000, 1000] }) },
  { 'kimi-k2.5': await run(moonshotai('kimi-k2.5'), { norm: [1, 1] }) },
  { 'glm-4.6v': await run(openrouter('z-ai/glm-4.6v'), { norm: [1, 1] }) },
  { 'qwen3.5-397b-a17b': await run(openrouter('qwen/qwen3.5-397b-a17b'), { norm: [1000, 1000] }) },
];

function distanceToReal(result) {
  const [x, y] = Object.values(result)[0];
  return ((x - REAL_X) ** 2 + (y - REAL_Y) ** 2) ** 0.5;
}

results.sort((a, b) => distanceToReal(a) - distanceToReal(b));

console.log(`\nReal: ${REAL_X} ${REAL_Y}`);
for (const result of results) {
  console.log(result);
}
