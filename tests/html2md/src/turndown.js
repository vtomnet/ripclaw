import TurndownService from 'turndown';
import fs from 'fs';

const html = fs.readFileSync(0, 'utf-8');
const turndown = new TurndownService();
const md = turndown.turndown(html);
console.log(md);
