// Runs the page's model outside a browser. tests/test_page.py gives it a folder with raw images and
// compares the printed answers with those of the service.
//   node web/check.mjs <site> <images>

import { readFile } from "node:fs/promises";
import { join } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import { Predictor, Watch } from "./model.js";

const [site, images] = process.argv.slice(2);
const bytes = async (path) => {
  const file = await readFile(path);
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
};

ort.env.wasm.numThreads = 1;
const list = JSON.parse(await readFile(join(images, "list.json"), "utf-8"));
const predictor = await Predictor.load((name) => bytes(join(site, name)), ort);
const answers = [];
for (const { file, width, height } of list.images)
  answers.push(await predictor.predict({ width, height, data: new Uint8Array(await bytes(join(images, file))) }));
const [first] = list.images, photograph = { ...first, data: new Uint8Array(await bytes(join(images, first.file))) };
const parts = await predictor.explain(photograph, answers[0].label);
const watch = new Watch(predictor.info.mean_run);
console.log(JSON.stringify({ answers, falls: Array.from(parts.falls), watch: list.stream.map((p) => watch.add(p)) }));
