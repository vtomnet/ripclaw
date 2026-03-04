import puppeteer from 'puppeteer';

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

const browser = await puppeteer.launch();
const page = await browser.newPage();
const url = process.argv[2];
await page.goto(url, {
  waitUntil: 'networkidle2',
});

// await sleep(2000);

const content = await page.content();
console.log(content);

await browser.close();
