import { Client } from 'llm';

class Agent {
  constructor(provider, model) {
    this.client = new Client(provider);
    this.model = model;
  }
}
