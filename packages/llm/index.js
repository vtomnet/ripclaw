class Client {
  constructor(baseURL, apiKey, apiType = 'responses') {
    this.baseURL = baseURL;
    this.apiKey = apiKey;
    this.apiType = apiType;
  }
}

class OpenAIClient extends Client {
  constructor(apiKey) {
    super('https://api.openai.com/v1', apiKey);
  }
}

class OpenRouterClient extends Client {
  constructor(apiKey) {
    super('https://openrouter.ai/api/v1', apiKey, 'chat-completions');
  }
}

const PROVIDERS = {
  openai: {},
  google: {},
  openrouter: {},
  anthropic: {},
};
