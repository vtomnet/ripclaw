import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import Mustache from 'mustache';

async function readFileIfExists(filePath: string, options: any): Promise<string | null> {
  try {
    const data = await readFile(filePath, options);
    return data;
  } catch (err) {
    if (err.code !== 'ENOENT') {
      throw err;
    }
  }
  return null;
}

// type Message = string | string[]; TODO
type Message = { role: string; content: string };

interface Tool {
  schema: any;
  fn: Function;
}

const tools: Record<string, Tool> = {
  bash: {
    schema: {
      type: 'function',
      name: 'bash',
      description: 'Run bash code',
      parameters: {
        type: 'object',
        properties: {
          code: { type: 'string' },
        },
        required: ['code'],
      },
    },
    fn: (p: { code: string }): Promise<string> => {
      // console.log(`BASH: ${p.code}`);
      return new Promise((resolve, reject) => {
        const proc = spawn('bash', ['-c', p.code], {
          stdio: ['ignore', 'pipe', 'pipe'],
        });

        let stdout = '', stderr = '';
        proc.stdout.on('data', (data) => { stdout += data.toString(); });
        proc.stderr.on('data', (data) => { stderr += data.toString(); });

        proc.on('close', () => {
          const output = stdout + (stderr ? '\n' + stderr : '');
          // console.log(`TOOL OUTPUT: ${output}`);
          resolve(output);
        });
        proc.on('error', (err) => {
          reject(err);
        });
      });
    },
  },
};

interface Provider {
  baseURL: string;
  apiKeyName: string;
  rewrite?: Function;
}

const providers: Record<string, Provider> = {
  openai: {
    baseURL: 'https://api.openai.com/v1',
    apiKeyName: 'OPENAI_API_KEY',
  },
  openrouter: {
    baseURL: 'https://openrouter.ai/api/v1',
    apiKeyName: 'OPENROUTER_API_KEY',
  },
};

class Agent {
  provider: Provider;
  apiKey: string;
  model: string;
  instructionsTmpl: string;
  instructionsVars: Record<string, any> | undefined;
  tools: Record<string, Tool>;
  messages: Message[];

  static DEFAULT_TOOLS: Record<string, Tool> = {
    bash: tools.bash,
  };

  constructor(p: {
    provider: Provider;
    apiKey?: string;
    model: string;
    instructionsTmpl: string;
    instructionsVars?: Record<string, any>;
    tools: Record<string, Tool>;
  }) {
    this.provider = p.provider;
    this.apiKey = p.apiKey ?? process.env[p.provider.apiKeyName] ?? "",
    this.model = p.model;
    this.messages = [];
    this.instructionsTmpl = p.instructionsTmpl;
    this.instructionsVars = p.instructionsVars;
    this.tools = p.tools ?? Agent.DEFAULT_TOOLS;
  }

  async* stream(prompt?: string, until?: (messages: Message[]) => boolean): AsyncGenerator<any> {
    if (prompt !== undefined) {
      this.messages.push({ role: 'user', content: prompt });
    }

    const renderedInstructions = Mustache.render(this.instructionsTmpl, {
      ...this.instructionsVars,
      model: this.model,
    });

    while (true) {
      const request = {
        model: this.model,
        input: this.messages,
        instructions: renderedInstructions,
        tools: Object.values(this.tools).map(tool => tool.schema),
        stream: true,
      };

      const response = await fetch(this.provider.baseURL + '/responses', {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${this.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(request),
      });

      const toolOutputs: Record<any, any> = {};

      const reader = response.body?.getReader();
      if (!reader) {
        throw Error(`${response.status} ${response.statusText}: ${JSON.stringify(response.json())}`);
      }
      const decoder = new TextDecoder();
      let buffer = '';

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });

          while (true) {
            const lineEnd = buffer.indexOf('\n');
            if (lineEnd === -1) break;

            const line = buffer.slice(0, lineEnd).trim();
            buffer = buffer.slice(lineEnd + 1);

            if (line.startsWith('data: ')) {
              const data = line.slice(6);
              if (data === '[DONE]') break;

              try {
                const parsed = JSON.parse(data);
                yield parsed;

                if (parsed.type === 'response.output_item.done' && parsed.item.type === 'function_call') {
                  const tool = this.tools[parsed.item.name];
                  const args = JSON.parse(parsed.item.arguments);
                  if (tool) {
                    // TODO parallel calls if parallel_tool_calls
                    toolOutputs[parsed.item.call_id] = await tool.fn(args);
                  }
                } else if (parsed.type === 'response.completed') {
                  for (const part of parsed.response.output) {
                    this.messages.push(part);
                  }
                }
              } catch (e) {
                console.warn(e);
              }
            }
          }
        }
      } finally {
        reader.cancel();
      }

      for (const callId in toolOutputs) {
        this.messages.push({
          type: 'function_call_output',
          call_id: callId,
          output: toolOutputs[callId],
        });
      }

      if (Object.keys(toolOutputs).length === 0 || until && until(this.messages)) {
        break;
      }
    }
  }

  // async generate(prompt?: string, until?: (messages: Message[]) => boolean): Promise<any> {
  // }
}

const configDir = `${process.env.HOME}/.claw`;
const agentsMD = await readFileIfExists(`${configDir}/AGENTS.md`, { encoding: 'utf8' });

const systemPrompt = `
You are a helpful assistant. You have access to a bash tool that you can use to interact with your environment and obtain knowledge. Note: the bash env has network access.

You are an LLM, specifically {{model}}.

CWD: {{cwd}}

{{#agentsMD}}
Below are custom user-written instructions from the file \`{{configDir}}/AGENTS.md\`:
<USER_INSTRUCTIONS>
{{agentsMD}}
</USER_INSTRUCTIONS>
{{/agentsMD}}
`;

// const agent = new Agent({
//   provider: providers.openai,
//   model: 'gpt-5.2',
//   instructions: systemPrompt,
// });

const agent = new Agent({
  provider: providers.openrouter,
  model: 'moonshotai/kimi-k2.5',
  instructionsTmpl: systemPrompt,
  instructionsVars: { agentsMD, configDir },
});

const stream = agent.stream('what is the weather in sf?');
for await (const ev of stream) {
  // render(ev);
  // console.log(JSON.stringify(ev, null, 2));
}
