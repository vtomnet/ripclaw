import { Client, GatewayIntentBits, Partials, ChannelType, Events, SlashCommandBuilder, REST, Routes } from 'discord.js';
import { getModel } from '@mariozechner/pi-ai';
import { createAgentSession, AuthStorage, ModelRegistry, SessionManager, DefaultResourceLoader } from '@mariozechner/pi-coding-agent';
// import { mkdir } from 'fs/promises';
import { homedir } from 'os';
import { join } from 'path';

const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.DirectMessages,
    GatewayIntentBits.MessageContent,
  ],
  partials: [Partials.Channel, Partials.Message, Partials.User],
});

// Whitelisted Discord user IDs (only these users can interact with the bot)
const WHITELISTED_USER_IDS = ['1109324012217184366'];

function isWhitelisted(userId) {
  return WHITELISTED_USER_IDS.includes(userId);
}

// Store sessions per user ID
const userSessions = new Map();

const model = getModel("openai", "gpt-5.2");
if (!model) throw new Error("Model not found");

async function createNewSession(userId) {
  const authStorage = new AuthStorage();
  const modelRegistry = new ModelRegistry(authStorage);

  // Load resources with appended system prompt
  const loader = new DefaultResourceLoader({
    appendSystemPrompt: () => [
      `you are discord bot. be concise; you MUST keep responses under 2000 chars or they will be cut off. usually you should respond in maximum 2-3 sentences. NO TABLES!! they don't render well.`,
    ],
  });
  await loader.reload();

  // Create a workspace directory for this user's sessions
  // const workspaceDir = join(homedir(), '.pi', 'discord-bot', userId);
  // console.log(`[debug] workspaceDir: ${workspaceDir}`);

  const sessionManager = SessionManager.create(process.cwd());
  console.log(`[debug] sessionManager created`);

  const { session } = await createAgentSession({
    sessionManager,
    authStorage,
    modelRegistry,
    model,
    resourceLoader: loader,
  });

  console.log(`[session] created for user ${userId}: ${session.sessionFile}`);
  console.log(`[debug] session.sessionFile: ${session.sessionFile}`);

  // Dispose old session if exists
  const oldSession = userSessions.get(userId);
  if (oldSession) {
    oldSession.dispose();
  }

  userSessions.set(userId, session);
  return session;
}

async function getOrCreateSession(userId) {
  if (userSessions.has(userId)) {
    return userSessions.get(userId);
  }
  return createNewSession(userId);
}

// Discord has 2000 char limit for messages
function splitMessage(text, maxLength = 2000) {
  const chunks = [];
  while (text.length > maxLength) {
    let chunk = text.slice(0, maxLength);
    const lastNewline = chunk.lastIndexOf('\n');
    if (lastNewline > maxLength * 0.8) {
      chunk = chunk.slice(0, lastNewline);
    }
    chunks.push(chunk);
    text = text.slice(chunk.length);
  }
  chunks.push(text);
  return chunks;
}

// Define slash commands
const commands = [
  new SlashCommandBuilder()
    .setName('new')
    .setDescription('Start a new conversation'),
];

client.on(Events.ClientReady, async () => {
  console.log(`logged in as ${client.user.tag}`);
  console.log('try to DM me now. note: you must share a server with this bot to DM it!');

  // Pre-create base workspace directory
  const baseDir = join(homedir(), '.pi', 'discord-bot');
  // await mkdir(baseDir, { recursive: true });
  console.log(`workspace: ${baseDir}`);

  // Register slash commands
  const rest = new REST({ version: '10' }).setToken(process.env.DISCORD_TOKEN);
  try {
    console.log('registering slash commands...');
    await rest.put(
      Routes.applicationCommands(client.user.id),
      { body: commands.map(c => c.toJSON()) }
    );
    console.log('slash commands registered');
  } catch (err) {
    console.error('failed to register slash commands:', err.message);
  }
});

client.on(Events.InteractionCreate, async (interaction) => {
  if (!interaction.isChatInputCommand()) return;

  if (!isWhitelisted(interaction.user.id)) {
    console.log(`[slash] rejected: user ${interaction.user.tag} (${interaction.user.id}) not whitelisted`);
    await interaction.reply({ content: '⛔ Access denied', ephemeral: true });
    return;
  }

  if (interaction.commandName === 'new') {
    const userId = interaction.user.id;
    await createNewSession(userId);
    await interaction.reply({ content: '✨ Started a new conversation', ephemeral: true });
    console.log(`[slash] /new for user ${interaction.user.tag}`);
  }
});

client.on(Events.MessageCreate, async (message) => {
  console.log(`[messageCreate] from: ${message.author?.tag}, channel: ${message.channel?.type}, content: "${message.content}"`);

  if (message.author?.bot) return;
  if (message.channel?.type !== ChannelType.DM) return;
  if (!isWhitelisted(message.author.id)) {
    console.log(`[messageCreate] rejected: user ${message.author.tag} (${message.author.id}) not whitelisted`);
    return;
  }

  const session = await getOrCreateSession(message.author.id);
  const responseChunks = [];

  // Subscribe to events to capture the response
  const unsubscribe = session.subscribe((event) => {
    if (event.type === 'message_update' && event.assistantMessageEvent?.type === 'text_delta') {
      responseChunks.push(event.assistantMessageEvent.delta);
    }
  });

  // Start typing indicator
  message.channel.sendTyping();
  const typingInterval = setInterval(() => {
    message.channel.sendTyping();
  }, 8000); // Discord typing lasts ~10 seconds, refresh every 8

  try {
    // Send the prompt to pi
    await session.prompt(message.content);

    // Combine response and send to Discord
    const fullResponse = responseChunks.join('') || '...';
    const chunks = splitMessage(fullResponse);

    for (const chunk of chunks) {
      await message.channel.send(chunk);
    }

    console.log(`  -> sent ${chunks.length} message(s), ${fullResponse.length} chars`);
  } catch (err) {
    console.error('  -> pi error:', err.message);
    await message.channel.send(`Error: ${err.message}`);
  } finally {
    clearInterval(typingInterval);
    unsubscribe();
  }
});

client.on(Events.Error, (err) => {
  console.error('[error]', err);
});

client.on(Events.Warn, (info) => {
  console.warn('[warn]', info);
});

console.log('starting bot...');
client.login(process.env.DISCORD_TOKEN);
