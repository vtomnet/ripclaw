import { Defuddle } from 'defuddle/node';
import fs from 'node:fs/promises';

const html = await fs.readFile(process.stdin, 'utf-8');
const result = await Defuddle(html);
console.log(result.content);
