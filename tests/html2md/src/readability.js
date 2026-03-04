import { JSDOM } from 'jsdom';
import { Readability } from '@mozilla/readability';

let html = '';
for await (const chunk of process.stdin) html += chunk;

const doc = new JSDOM(html);
const result = new Readability(doc.window.document).parse();
console.log(result.content);
