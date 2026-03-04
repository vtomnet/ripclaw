import { spawn } from 'child_process';

const tools = {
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
    fn: (p) => {
      return new Promise((resolve, reject) => {
        const proc = spawn('bash', ['-c', p.code], {
          stdio: ['ignore', 'pipe', 'pipe'],
        });

        let stdout = '', stderr = '';
        proc.stdout.on('data', (data) => { stdout += data.toString(); });
        proc.stderr.on('data', (data) => { stderr += data.toString(); });

        proc.on('close', () => {
          const output = stdout + (stderr ? '\n' + stderr : '');
          resolve(output);
        });
        proc.on('error', (err) => {
          reject(err);
        });
      });
    },
  },
};

const providers = {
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
  static DEFAULT_TOOLS = {
    bash: tools.bash,
  };

  constructor(p) {
    this.provider = p.provider;
    this.apiKey = p.apiKey ?? process.env[p.provider.apiKeyName] ?? "",
    this.model = p.model;
    this.instructions = p.instructions;
    this.messages = p.messages ?? [];
    this.tools = p.tools ?? Agent.DEFAULT_TOOLS;
  }

  async stream(prompt, until) {
    if (prompt !== undefined) {
      this.messages.push({ role: 'user', content: prompt });
    }

    console.log(JSON.stringify(this.messages));

    // TODO replace with sdk generated from openresponses openapi spec
    const rawResponse = await fetch(this.provider.baseURL + '/responses', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${this.apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: this.model,
        input: this.messages,
        tools: Object.values(this.tools).map(tool => tool.schema),
        stream: true,
      }),
    });

    if (!rawResponse.ok) {
      throw Error(`Error ${rawResponse.status} ${rawResponse.statusText}; ${JSON.stringify(rawResponse.json())}`);
    }
    const response: any = await rawResponse.json();
    console.log(JSON.stringify(response));

    for (const msg of response.output) {
      this.messages.push(msg);
    }

    const toolCalls = response.output.filter((it: any) => {
      return it.type === 'function_call';
    });

    // TODO execute tool calls in parallel if possible (if parallel_tool_calls)
    for (const toolCall of toolCalls) {
      const tool = this.tools[toolCall.name];
      const args = JSON.parse(toolCall.arguments);
      if (tool) {
        this.messages.push({
          type: 'function_call_output',
          call_id: toolCall.call_id,
          output: await tool.fn(args),
        });
      } else {
        throw Error(`Unknown tool: ${toolCall.name}`);
      }
    }

    if (toolCalls.length || until && until(this.messages)) {
      return await this.stream();
    }
    return response;
  }
}

const agent = new Agent({
  provider: providers.openrouter,
  model: 'moonshotai/kimi-k2.5',
});

agent.stream('what is the weather in sf? use the terminal');
