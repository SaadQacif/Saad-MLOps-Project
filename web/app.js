// The page around the model: photographs in, answers and the monitor's evidence out.

import * as ort from "./runtime/ort.wasm.min.mjs";
import { Predictor, Watch } from "./model.js";

const MAX_RATIO = 8; // the limits of the service
const MAX_PIXELS = { "image/jpeg": 50_000_000, "image/png": 16_000_000, "image/webp": 16_000_000 };
const NAMES = { early_blight: "Early blight", late_blight: "Late blight", healthy: "Healthy" };
const CLASSIFIERS = { linear: "Linear layer", svm: "SVM", mlp: "MLP", forest: "Random forest" };
const KINDS = ["laboratory", "background"];
const REPOSITORY = "https://github.com/SaadQacif/Saad-MLOps-Project";
const $ = (id) => document.getElementById(id);
const percent = (x, digits = 1) => `${(100 * x + 1e-9).toFixed(digits)}%`;

let predictor, watch, steps = [], shown;

function make(tag, attributes = {}, ...children) {
  const svg = ["line", "path", "circle", "text"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

// Loading ---------------------------------------------------------------------------------------

const received = {};
let size; // of all files of the model

/** Fetch one file of the page and show how much of the model has arrived. */
async function read(name) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`${name} could not be loaded (${response.status}).`);
  if (name === "model.json") {
    const content = await response.arrayBuffer();
    size = JSON.parse(new TextDecoder().decode(content)).size;
    return content;
  }
  const chunks = [], reader = response.body.getReader();
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    chunks.push(part.value);
    received[name] = (received[name] ?? 0) + part.value.length;
    $("progress").value = Object.values(received).reduce((a, b) => a + b) / size;
  }
  return new Blob(chunks).arrayBuffer();
}

async function start() {
  ort.env.wasm.wasmPaths = new URL("runtime/", document.baseURI).href;
  ort.env.wasm.numThreads = 1;
  predictor = await Predictor.load(read, ort);
  restart();
  showClassifiers();
  showExamples();
  showAbout();
  $("progress").hidden = true;
  $("status").textContent = `Model ${predictor.info.version} is ready. Its files match their checksums and it repeats the stored test answer.`;
  setBusy(false);
  document.body.dataset.ready = "yes";
}

// Photographs -----------------------------------------------------------------------------------

/** The pixels of a file as three bytes each, turned as the camera's rotation flag says. */
async function open(file) {
  let bitmap;
  try {
    if (!(file.type in MAX_PIXELS)) throw new TypeError(file.type);
    bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new Error("The file is not a readable JPEG, PNG or WebP photograph.");
  }
  const { width, height } = bitmap;
  const limit = MAX_PIXELS[file.type];
  if (width * height > limit) throw new Error(`A photograph in this format may have ${limit / 1e6} megapixels at most.`);
  if (Math.max(width, height) > MAX_RATIO * Math.min(width, height))
    throw new Error(`One side of the photograph is more than ${MAX_RATIO} times as long as the other.`);
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = context.getImageData(0, 0, width, height).data, data = new Uint8Array(3 * width * height);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    data[j++] = rgba[i];
    data[j++] = rgba[i + 1];
    data[j++] = rgba[i + 2];
  }
  return { width, height, data };
}

function setBusy(busy) {
  for (const node of document.querySelectorAll("button, #file")) node.disabled = busy;
}

/** Answer for one photograph and let the monitor see it. */
async function answer(file, caption) {
  const image = await open(file), begin = performance.now();
  const result = await predictor.predict(image);
  const milliseconds = performance.now() - begin;
  if (shown) URL.revokeObjectURL(shown);
  shown = URL.createObjectURL(file);
  $("photo").src = shown;
  $("photo").alt = "The chosen photograph";
  $("photo").hidden = false;
  $("invite").hidden = true;
  $("caption").textContent = caption;
  showAnswer(result, milliseconds);
  steps.push({ ...watch.add(result.familiarity_bound) });
  drawMonitor();
  return result;
}

async function handle(work) {
  setBusy(true);
  try {
    await work();
  } catch (error) {
    $("label").textContent = "No answer";
    $("advice").textContent = error.message;
    $("bars").replaceChildren();
    $("facts").textContent = "";
  }
  setBusy(false);
}

function bars(probabilities) {
  return predictor.classes.map((name) => {
    const fill = make("span", { class: "fill" });
    fill.style.width = percent(probabilities[name]);
    return make("div", { class: "bar" }, make("span", {}, NAMES[name]), make("span", { class: "track" }, fill), make("span", {}, percent(probabilities[name])));
  });
}

function showAnswer(result, milliseconds) {
  const { false_alarm, results, classifier } = predictor.info;
  $("answer").dataset.answer = JSON.stringify(result);
  if (result.familiar) {
    $("label").textContent = NAMES[result.label];
    $("advice").textContent = "This photograph looks like the ones that the model learned from.";
    $("bars").replaceChildren(...bars(result.probabilities));
  } else {
    $("label").textContent = "No reliable answer";
    $("advice").textContent = `This photograph does not look like the ones that the model learned from, which show one leaf on a plain sheet. On photographs from the web it is right for only ${percent(results.classifiers[classifier].web.value, 0)}.`;
    $("bars").replaceChildren(make("details", {}, make("summary", {}, "Show the model's guess anyway"), ...bars(result.probabilities)));
  }
  showClassifiers(result);
  $("facts").textContent = `Familiarity ${result.familiarity.toPrecision(2)}, and below ${false_alarm} the photograph counts as unfamiliar. Answered in ${Math.round(milliseconds)} ms on your device.`;
}

/** What each classifier says about the photograph, beside its measured quality. */
function showClassifiers(result) {
  const { classifier, others, results } = predictor.info;
  const rows = [classifier, ...others].map((kind) => {
    const p = result && (kind === classifier ? result.probabilities : result.others[kind]);
    const label = p && predictor.classes.reduce((a, b) => (p[b] > p[a] ? b : a));
    const { new_leaves, new_background, web } = results.classifiers[kind];
    const name = CLASSIFIERS[kind] + (kind === classifier ? " (served)" : "");
    const cells = [p ? `${NAMES[label]}, ${percent(p[label], 0)}` : "", ...[new_leaves, new_background, web].map((r) => percent(r.value))];
    const row = make("tr", {}, make("th", { scope: "row" }, name), ...cells.map((text) => make("td", {}, text)));
    if (p && label !== result.label) row.className = "differs";
    return row;
  });
  $("classifiers").tBodies[0].replaceChildren(...rows);
}

const blob = async (path) => (await fetch(path)).blob();

function showExamples() {
  for (const kind of KINDS)
    for (const example of predictor.info.examples.filter((e) => e.kind === kind)) {
      const label = NAMES[example.label].toLowerCase();
      const button = make("button", { type: "button", "aria-pressed": "false" }, make("img", { src: example.file, alt: `Example leaf, ${label}`, loading: "lazy" }));
      button.addEventListener("click", () => handle(() => tryExample(example, button)));
      $(kind).append(button);
    }
}

async function tryExample(example, button) {
  for (const other of document.querySelectorAll(".strip button")) other.setAttribute("aria-pressed", "false");
  button?.setAttribute("aria-pressed", "true");
  await answer(await blob(example.file), `Labelled in the data set as ${NAMES[example.label].toLowerCase()}.`);
}

// Monitor ---------------------------------------------------------------------------------------

function restart() {
  watch = new Watch(predictor.info.mean_run);
  steps = [];
  $("alarm").textContent = "No photograph yet.";
  $("alarm").className = "";
  drawMonitor();
}

function drawMonitor() {
  const width = 720, height = 240, left = 56, right = 12, top = 16, bottom = 34, decades = [-4, -3, -2, -1, 0];
  const count = Math.max(24, steps.length);
  const x = (i) => left + ((i + 0.5) / count) * (width - left - right);
  const y = (level) => top + ((0 - Math.max(-4.6, Math.min(0.3, Math.log10(level)))) / 4.9 + 0.3 / 4.9) * (height - top - bottom);
  const parts = decades.flatMap((d) => [
    make("line", { x1: left, x2: width - right, y1: y(10 ** d), y2: y(10 ** d), class: d ? "grid" : "limit" }),
    make("text", { x: left - 8, y: y(10 ** d) + 4, "text-anchor": "end" }, (10 ** (d + 4)).toLocaleString("en")),
  ]);
  parts.push(make("text", { x: width - right, y: y(1) - 5, "text-anchor": "end" }, "alarm"));
  parts.push(make("text", { x: (width + left) / 2, y: height - 6, "text-anchor": "middle" }, "Photographs, and the money after each of them"));
  parts.push(make("path", { class: "path", d: steps.map((s, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(s.level).toFixed(1)}`).join("") }));
  steps.forEach((s, i) => parts.push(make("circle", { cx: x(i), cy: y(s.level), r: s.alarm ? 6 : 3.5, class: s.alarm ? "alarm" : "" })));
  $("chart").replaceChildren(...parts);
  if (!steps.length) return;
  const alarms = steps.flatMap((s, i) => (s.alarm ? [i + 1] : []));
  $("alarm").className = alarms.length ? "raised" : "";
  $("alarm").textContent = alarms.length
    ? `Alarm: the photographs have changed. It was raised at photograph ${alarms.join(", ")} of ${steps.length}.`
    : `No change found after ${steps.length} ${steps.length === 1 ? "photograph" : "photographs"}.`;
}

async function sendAll(kind) {
  for (const example of predictor.info.examples.filter((e) => e.kind === kind)) await tryExample(example);
}

// About -----------------------------------------------------------------------------------------

function showAbout() {
  const { version, released, built, commit, run, results, classifier } = predictor.info;
  const { new_leaves, web } = results.classifiers[classifier];
  const day = (time) => new Date(time).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const range = (r) => `right for ${percent(r.value)} (95% interval ${percent(r.low)} to ${percent(r.high)})`;
  const facts = {
    Model: `${version}, released on ${day(released)}`,
    "New leaves on a plain sheet": range(new_leaves),
    "222 photographs from the web": `${range(web)}, and ${percent(results.flagged_web)} of them are marked as unfamiliar`,
    Page: commit ? `built on ${day(built)} from commit ${commit.slice(0, 7)}` : `built on ${day(built)}`,
  };
  $("about").replaceChildren(...Object.entries(facts).flatMap(([k, v]) => [make("dt", {}, k), make("dd", {}, v)]));
  if (run) {
    $("run").href = `${REPOSITORY}/actions/runs/${run}`;
    $("run").hidden = false;
  }
}

// Events ----------------------------------------------------------------------------------------

const own = (file) => handle(() => answer(file, file.name));
$("file").addEventListener("change", (event) => event.target.files[0] && own(event.target.files[0]));
for (const name of ["dragover", "dragleave", "drop"])
  $("drop").addEventListener(name, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", name === "dragover");
    if (name === "drop" && predictor && event.dataTransfer.files[0]) own(event.dataTransfer.files[0]);
  });
$("send-laboratory").addEventListener("click", () => handle(() => sendAll("laboratory")));
$("send-background").addEventListener("click", () => handle(() => sendAll("background")));
$("reset").addEventListener("click", restart);

start().catch((error) => {
  $("progress").hidden = true;
  $("status").className = "failed";
  $("status").textContent = `The model did not start. ${error.message}`;
});
