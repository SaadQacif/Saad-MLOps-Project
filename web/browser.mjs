// Opens the page in a real Chrome, tries every example and checks the answers, the monitor, the limits and every view.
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

const executablePath = process.env.CHROME ?? "/usr/bin/google-chrome";
const browser = await puppeteer.launch({ executablePath, timeout: 120_000 }); // the first start on a busy machine is slow
try {
  const page = await browser.newPage(), problems = [];
  await page.setViewport({ width: 1100, height: 1000 });
  await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
  page.on("pageerror", (error) => problems.push(`error: ${error.message}`));
  page.on("console", (message) => message.type() === "error" && problems.push(`console: ${message.text()}`));
  page.on("request", (request) => {
    const url = request.url();
    if (!url.startsWith(origin) && !/^(blob|data):/.test(url)) problems.push(`request to ${url}`);
  });
  await page.goto(origin + PREFIX);
  await page.waitForSelector("body[data-ready=yes]", { timeout: 60_000 });

  const settled = () => page.waitForFunction(() => !document.body.dataset.busy, { timeout: 60_000 });
  const view = (name) => page.click(`#tab-${name}`);
  const text = (id) => page.$eval(`#${id}`, (node) => node.textContent);
  const answers = JSON.parse(await readFile(expected, "utf-8"));
  let largest = 0;
  for (const [file, theirs] of Object.entries(answers)) {
    await page.click(`.leaf:has(img[src="${file}"])`);
    await settled();
    const ours = JSON.parse(await page.$eval("#answer", (node) => node.dataset.answer));
    assert.deepEqual([ours.label, ours.familiar, ours.model], [theirs.label, theirs.familiar, theirs.model], file);
    if (!theirs.answered) {
      assert.deepEqual([ours.probabilities, ours.others, await text("label")], [null, null, "No diagnosis"], file);
      assert.match(await text("bars"), /^(\D*withheld){3}$/);
      assert(await page.$eval("#explain", (button) => button.disabled));
      continue;
    }
    for (const [name, p] of Object.entries(theirs.probabilities)) largest = Math.max(largest, Math.abs(p - ours.probabilities[name]));
  }
  assert(largest < 0.02, `The probabilities differ by up to ${largest}.`);

  await page.click(`.leaf:has(img[src="${Object.keys(answers)[0]}"])`);
  await settled();
  await page.click("#explain");
  await settled();
  const light = await page.$eval("#heat", (canvas) => {
    const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    const alpha = Array.from(pixels.filter((_, i) => i % 4 === 3)).sort((a, b) => a - b);
    return [canvas.hidden, alpha[0], alpha.at(-1)];
  });
  assert(!light[0] && light[1] < 60 && light[2] > 120, `The parts that matter do not stand out: ${light}.`);

  await view("monitor");
  await page.click("#reset");
  await page.click("#send-laboratory");
  await settled();
  assert.deepEqual([await text("seen"), await text("alarm")], ["12", "No shift detected"]);
  await page.click("#send-background");
  await settled();
  assert.match(await text("alarm"), /^Alarm at image/);

  await view("diagnose");
  const upload = await page.$("#file");
  await upload.uploadFile(join(site, "model.json"));
  await settled();
  assert.equal(await text("label"), "No prediction");
  await upload.uploadFile(join(site, Object.keys(answers)[0]));
  await settled();
  assert.notEqual(await text("label"), "No prediction");

  // every view fits a phone and a large window, and on a phone the answer to an example is in view
  for (const [name, width, height, example] of [["phone", 360, 780, -1], ["dark", 1000, 860, 0], ["", 1280, 860, 4]]) {
    await page.setViewport({ width, height });
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: name === "dark" ? "dark" : "light" }, { name: "prefers-reduced-motion", value: "reduce" }]);
    await view("diagnose");
    await page.click(`.leaf:has(img[src="${Object.keys(answers).at(example)}"])`);
    await settled();
    assert.equal(await page.$eval("#ring", (ring) => ring.getBoundingClientRect().width > 0), name !== "phone"); // an unfamiliar leaf
    if (name === "dark") await page.click("#explain");
    await settled();
    const answer = await page.$eval("#answer", (node) => node.getBoundingClientRect().toJSON());
    assert(answer.top >= 0 && answer.top < 600, `The answer is ${answer.top} pixels below the top.`);
    for (const each of ["diagnose", "compare", "monitor", "about"]) {
      await view(each);
      if (each === "compare" && name === "phone") await page.click("[data-test=web]");
      const inner = await page.evaluate(() => document.documentElement.scrollWidth);
      const cut = await page.$$eval("button", (all) => all.filter((b) => b.scrollWidth > b.clientWidth + 1).map((b) => b.textContent));
      assert.deepEqual(cut, [], `text wider than its button in ${name}`);
      assert(inner <= width, `The view ${each} is ${inner} pixels wide in a window of ${width}.`);
      await page.screenshot({ path: picture.replace(".png", `-${each}${name && `-${name}`}.png`) });
    }
  }
  assert.deepEqual(problems, []);
  console.log(`${Object.keys(answers).length} answers in Chrome agree with the service (largest difference ${largest.toExponential(1)})`);
} finally {
  await browser.close();
  server.close();
}
