import dotenv from 'dotenv';
import { generateText, stepCountIs } from 'ai';
import { anthropic } from '@ai-sdk/anthropic';

dotenv.config({ path: '../../.env', quiet: true });

export async function run(prompt: string, width: number, height: number, handlers: Record<string, any>) {
  const computerTool = anthropic.tools.computer_20250124({
    displayWidthPx: width,
    displayHeightPx: height,

    execute: async ({ action, coordinate, text }) => {
      if (action in handlers) {
        return handlers[action]({ coordinate, text });
      } else {
        const msg = `Unhandled computer tool call: ${action}`;
        console.warn(msg);
        return msg;
      }
    },

    toModelOutput(result) {
      return typeof result === 'string'
        ? [{ type: 'text', text: result }]
        : [{ type: 'image', data: result.data, mediaType: 'image/png' }];
    },
  });

  const result = await generateText({
    model: anthropic('claude-sonnet-4-5'),
    prompt,
    headers: {
      'anthropic-beta': 'computer-use-2025-01-24',
    },
    tools: {
      computer: computerTool,
    },
    stopWhen: stepCountIs(10),
  });

  return result;
}

// await run('File taxes', 1920, 1080, {
//   'screenshot': () => { console.log('screenshot...'); return "" },
// });
