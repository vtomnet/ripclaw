import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { z } from 'zod';

const server = new McpServer({
  name: 'cuamcp',
  version: '1.0.0',
});

server.registerTool(
  'get_windows',
  {
    description: 'List open windows on the computer',
    inputSchema: {},
  },
  async () => {
    return {
      content: [
        {
          type: 'text',
          text: 'No open windows'
        }
      ]
    };
  },
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error('MCP server running on stdio');
}

main().catch((error) => {
  console.error('Fatal error in main():', error);
  process.exit(1);
});
