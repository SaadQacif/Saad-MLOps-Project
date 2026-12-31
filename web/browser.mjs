// Opens the page in a real Chrome, tries every example and checks the answers, the monitor and the limits.
// tests/check_page.py starts it with the answers that the Python service gives for the same files.
//   node web/browser.mjs <site> <expected.json> <picture.png>

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import puppeteer from "puppeteer-core";

const [site, expected, picture] = process.argv.slice(2);
const PREFIX = "/Saad-MLOps-Project/"; // GitHub serves the page below this path
const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".jpg": "image/jpeg" };
const server = createServer(async (request, response) => {
  const path = normalize(new URL(request.url, "http://here").pathname);
  try {
    assert(path.startsWith(PREFIX));
    const name = path.slice(PREFIX.length) || "index.html", content = await readFile(join(site, name));
    response.writeHead(200, { "Content-Type": TYPES[extname(name)] ?? "application/octet-stream" }).end(content);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome" });
try {
  const page = await browser.newPage(), problems = [];
  await page.setViewport({ width: 1100, height: 1000 });
  page.on("pageerror", (error) => problems.push(`error: ${error.message}`));
  page.on("console", (message) => message.type() === "error" && problems.push(`console: ${message.text()}`));
  page.on("request", (request) => {
    const url = request.url();
    if (!url.startsWith(origin) && !/^(blob|data):/.test(url)) problems.push(`request to ${url}`);
  });
  await page.goto(origin + PREFIX);
  await page.waitForSelector("body[data-ready=yes]", { timeout: 60_000 });

  const settled = () => page.waitForFunction(() => !document.querySelector("#file").disabled, { timeout: 60_000 });
  const text = (id) => page.$eval(`#${id}`, (node) => node.textContent);
  const answers = JSON.parse(await readFile(expected, "utf-8"));
  let largest = 0;
  for (const [file, theirs] of Object.entries(answers)) {
    await page.click(`button:has(img[src="${file}"])`);
    await settled();
    const ours = JSON.parse(await page.$eval("#answer", (node) => node.dataset.answer));
    assert.deepEqual([ours.label, ours.familiar, ours.model], [theirs.label, theirs.familiar, theirs.model], file);
    for (const [name, p] of Object.entries(theirs.probabilities)) largest = Math.max(largest, Math.abs(p - ours.probabilities[name]));
  }
  assert(largest < 0.02, `The probabilities differ by up to ${largest}.`);

  await page.click("#reset");
  await page.click("#send-laboratory");
  await settled();
  assert.match(await text("alarm"), /^No change found after 12/);
  await page.click("#send-background");
  await settled();
  assert.match(await text("alarm"), /^Alarm: the photographs have changed/);

  const upload = await page.$("#file");
  await upload.uploadFile(join(site, "model.json"));
  await settled();
  assert.equal(await text("label"), "No answer");
  await upload.uploadFile(join(site, Object.keys(answers)[0]));
  await settled();
  assert.notEqual(await text("label"), "No answer");

  for (const width of [390, 1100]) {
    await page.setViewport({ width, height: 1000 });
    const inner = await page.evaluate(() => document.documentElement.scrollWidth);
    assert(inner <= width, `The page is ${inner} pixels wide in a window of ${width}.`);
  }
  await page.screenshot({ path: picture, fullPage: true });
  assert.deepEqual(problems, []);
  console.log(`${Object.keys(answers).length} answers in Chrome agree with the service (largest difference ${largest.toExponential(1)})`);
} finally {
  await browser.close();
  server.close();
}
