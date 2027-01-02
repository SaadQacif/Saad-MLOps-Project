// The app around the model: photographs in, answers, comparisons and the monitor's evidence out.

import * as ort from "./runtime/ort.wasm.min.mjs";
import { Predictor, Watch } from "./model.js";

const MAX_RATIO = 8; // the limits of the service
const MAX_PIXELS = { "image/jpeg": 50_000_000, "image/png": 16_000_000, "image/webp": 16_000_000 };
const NAMES = { early_blight: "Early blight", late_blight: "Late blight", healthy: "Healthy" };
const CLASSIFIERS = { linear: "Linear", svm: "SVM", mlp: "MLP", forest: "Random forest" };
const TESTS = {
  new_leaves: ["Held-out", "PlantVillage leaves that were excluded from training, on the original background."],
  new_background: ["Background", "The same leaves on random backgrounds."],
  web: ["Web", "PlantDoc images, collected from the web."],
};
const REPOSITORY = "https://github.com/SaadQacif/Saad-MLOps-Project";
const $ = (id) => document.getElementById(id);
const all = (selector) => document.querySelectorAll(selector);
const percent = (x, digits = 1) => `${(100 * x + 1e-9).toFixed(digits)}%`;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

let predictor, watch, current, busy = true, steps = [], test = "new_leaves";

const SVG = ["svg", "use", "line", "path", "circle", "text", "title"];
function make(tag, attributes = {}, ...children) {
  const node = SVG.includes(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}
const icon = (name) => make("svg", { "aria-hidden": "true" }, make("use", { href: `#i-${name}` }));

// Views -----------------------------------------------------------------------------------------

function open(name) {
  const views = [...all("[role=tabpanel]")].map((view) => view.id);
  if (!views.includes(name)) name = views[0];
  for (const view of views) {
    $(view).hidden = view !== name;
    $(`tab-${view}`).setAttribute("aria-selected", String(view === name));
    $(`tab-${view}`).tabIndex = view === name ? 0 : -1;
  }
}

for (const tab of all("[role=tab]")) {
  tab.addEventListener("click", () => {
    history.replaceState(null, "", `#${tab.getAttribute("aria-controls")}`);
    open(tab.getAttribute("aria-controls"));
    scrollTo(0, 0);
  });
  tab.addEventListener("keydown", (event) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const tabs = [...all("[role=tab]")], next = tabs.at((tabs.indexOf(tab) + step) % tabs.length);
    next.focus();
    next.click();
  });
}
addEventListener("hashchange", () => open(location.hash.slice(1)));
open(location.hash.slice(1));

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
  showExamples();
  showTests();
  showAbout();
  busy = false;
  for (const node of all("main button, #file")) node.disabled = false;
  $("invite").hidden = true;
  $("status").textContent = "Model ready";
  $("status").title = `Model ${predictor.info.version}. Its files match their checksums and it repeats the reference prediction.`;
  document.body.classList.add("ready");
  const first = predictor.info.examples.findIndex((e) => e.label === "late_blight" && e.kind === "laboratory");
  await handle(() => tryExample(first));
  document.body.dataset.ready = "yes";
}

// Photographs -----------------------------------------------------------------------------------

/** The pixels of a file as three bytes each, turned as the camera's rotation flag says. */
async function decode(file) {
  let bitmap;
  try {
    if (!(file.type in MAX_PIXELS)) throw new TypeError(file.type);
    bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new Error("The file is not a valid JPEG, PNG or WebP image.");
  }
  const { width, height } = bitmap;
  const limit = MAX_PIXELS[file.type];
  if (width * height > limit) throw new Error(`Images in this format are limited to ${limit / 1e6} megapixels.`);
  if (Math.max(width, height) > MAX_RATIO * Math.min(width, height))
    throw new Error(`The aspect ratio exceeds the limit of ${MAX_RATIO}.`);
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

/** Answer for one photograph and let the monitor see it. */
async function answer(file, caption) {
  const image = await decode(file), begin = performance.now();
  const result = await predictor.predict(image), milliseconds = performance.now() - begin;
  current = { image, result, url: URL.createObjectURL(file) };
  $("photo").src = current.url;
  $("photo").alt = "Selected image";
  $("photo").hidden = false;
  $("caption").textContent = caption;
  $("drop").classList.remove("new");
  void $("drop").offsetWidth; // starts the sweep again
  $("drop").classList.add("new");
  hideParts();
  showAnswer(result, milliseconds);
  steps.push({ ...watch.add(result.familiarity_bound), url: current.url, familiar: result.familiar });
  showMonitor();
}

/** Do one thing at a time, and show what went wrong in place of an answer. */
async function handle(work) {
  if (busy) return;
  busy = true;
  document.body.dataset.busy = "yes";
  try {
    await work();
  } catch (error) {
    $("answer").dataset.kind = "unknown";
    $("known").replaceChildren(icon("alert"), "Not a usable file");
    $("label").textContent = "No prediction";
    $("advice").textContent = error.message;
    $("ring").toggleAttribute("hidden", true);
  }
  busy = false;
  delete document.body.dataset.busy;
}

/** The answer as the service gives it: without a diagnosis it names no class and no probability of any classifier. */
const shown = (result) => (result.familiar ? result : { ...result, label: null, probabilities: null, others: null });

const best = (p) => predictor.classes.reduce((a, b) => (p[b] > p[a] ? b : a));

function showAnswer(result, milliseconds) {
  const { false_alarm, results, classifier, others } = predictor.info;
  const { label, probabilities, familiar, familiarity } = result;
  $("answer").dataset.answer = JSON.stringify(shown(result));
  $("answer").dataset.kind = familiar ? label : "unknown";
  $("known").replaceChildren(icon(familiar ? "check" : "alert"), familiar ? "In distribution" : "Out of distribution");
  $("label").textContent = familiar ? NAMES[label] : "No diagnosis";
  $("advice").textContent = familiar
    ? "The image is consistent with the training distribution."
    : `The image is out of distribution. The accuracy on web images is only ${percent(results.classifiers[classifier].web.value, 0)}.`;
  $("ring").toggleAttribute("hidden", !familiar);
  $("explain").disabled = !familiar; // without a diagnosis there is nothing to explain
  const [, arc, text] = $("ring").children;
  arc.style.strokeDasharray = `${familiar ? 100 * probabilities[label] : 0} 100`;
  text.textContent = familiar ? percent(probabilities[label], 0) : "";

  if (!$("bars").children.length)
    $("bars").append(...predictor.classes.map((name) => make("div", { class: "bar", "data-kind": name }, NAMES[name], make("i"), make("b"))));
  predictor.classes.forEach((name, i) => {
    const row = $("bars").children[i];
    row.style.setProperty("--share", familiar ? percent(probabilities[name]) : "0%");
    row.lastChild.textContent = familiar ? percent(probabilities[name]) : "withheld";
  });
  $("time").textContent = `in ${Math.round(milliseconds)} ms on your device`;
  $("facts").textContent = `p = ${familiarity.toPrecision(2)}, rejected below ${false_alarm}`;
  $("meter").style.setProperty("--place", `${(100 * (Math.log10(familiarity) + 3)) / 3}%`);

  if (!familiar) {
    $("votes").replaceChildren(make("li", {}, "No output is displayed for an image without a diagnosis."));
    showGaps("No diagnosis", "the image is out of distribution");
    return;
  }
  const votes = [[classifier, probabilities], ...others.map((kind) => [kind, result.others[kind]])];
  $("votes").replaceChildren(...votes.map(([kind, p]) =>
    make("li", { "data-kind": best(p) }, make("span", {}, CLASSIFIERS[kind]), make("span", {}, percent(p[best(p)], 0)), make("b", {}, NAMES[best(p)]))));
  const agree = votes.filter(([, p]) => best(p) === label).length;
  showGaps(`${agree} of ${votes.length}`, "classifiers agree");
}

function showExamples() {
  const place = { laboratory: 0, background: 0 };
  $("examples").append(...predictor.info.examples.map(({ file, label, kind }, i) => {
    const alt = `${NAMES[label]}${kind === "background" ? ", replaced background" : ""}`;
    const button = make("button", { type: "button", class: "leaf", "aria-pressed": "false", title: alt }, make("img", { src: file, alt }));
    button.style.gridArea = `${kind === "laboratory" ? 1 : 2} / ${++place[kind]}`;
    button.addEventListener("click", () => handle(() => tryExample(i)));
    return button;
  }));
}

async function tryExample(i) {
  const { file, label } = predictor.info.examples[i];
  await answer(await (await fetch(file)).blob(), `labelled ${NAMES[label].toLowerCase()}`);
  all(".leaf").forEach((leaf, j) => leaf.setAttribute("aria-pressed", String(i === j)));
}

function own(file) {
  if (!file) return;
  handle(async () => {
    await answer(file, file.name);
    for (const leaf of all(".leaf")) leaf.setAttribute("aria-pressed", "false");
  });
}
$("choose").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (event) => {
  own(event.target.files[0]);
  event.target.value = ""; // the same file can be chosen again
});
for (const name of ["dragover", "dragleave", "drop"])
  $("drop").addEventListener(name, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", name === "dragover");
    if (name === "drop") own(event.dataTransfer.files[0]);
  });

// What the answer rests on ----------------------------------------------------------------------

function hideParts() {
  $("heat").hidden = true;
  $("explain").setAttribute("aria-pressed", "false");
  $("explain").lastChild.textContent = "Explain";
  $("legend").hidden = true;
}

/** Leave the parts in the light that the answer rests on, and darken the others. */
async function showParts() {
  const { image, result } = current;
  const { side, falls } = await predictor.explain(image, result.label, async (share) => {
    $("explain").lastChild.textContent = percent(share, 0);
    await new Promise((go) => setTimeout(go));
  });
  const most = Math.max([...falls].sort((a, b) => a - b).at(-6), 1e-9), small = new OffscreenCanvas(side, side), canvas = $("heat");
  const pixels = new Uint8ClampedArray(4 * side * side);
  falls.forEach((fall, i) => (pixels[4 * i + 3] = 200 * (1 - Math.min(1, Math.max(0, fall) / most))));
  small.getContext("2d").putImageData(new ImageData(pixels, side, side), 0, 0);
  canvas.width = canvas.height = 448;
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, 0, 448, 448);
  canvas.hidden = false;
  $("explain").setAttribute("aria-pressed", "true");
  $("explain").lastChild.textContent = "Explain";
  $("legend").hidden = false;
}
$("explain").addEventListener("click", () => {
  if (!busy && !$("heat").hidden) hideParts();
  else if (current?.result.familiar) handle(showParts);
});

// Comparison ------------------------------------------------------------------------------------

function showTests() {
  const { classifier, others, results } = predictor.info;
  $("tests").append(...Object.entries(TESTS).map(([name, [title]]) => {
    const button = make("button", { type: "button", "data-test": name }, title);
    button.addEventListener("click", () => ((test = name), showRace()));
    return button;
  }));
  $("race").append(...[classifier, ...others].map((kind) => {
    const name = make("div", {}, make("strong", {}, CLASSIFIERS[kind]));
    if (kind === classifier) name.firstChild.append(make("em", {}, "served"));
    return make("li", { "data-classifier": kind }, name, make("i"), make("span", { class: "value" }));
  }));
  showRace();
  showGaps("4 outputs", "for every image");

  function showRace() {
    for (const button of $("tests").children) button.setAttribute("aria-pressed", String(button.dataset.test === test));
    $("test-text").textContent = TESTS[test][1];
    for (const row of $("race").children) {
      const { value, low, high } = results.classifiers[row.dataset.classifier][test];
      for (const [key, x] of Object.entries({ value, low, high })) row.style.setProperty(`--${key}`, percent(x, 2));
      row.lastChild.replaceChildren(percent(value), make("small", {}, `${percent(low)} to ${percent(high)}`));
    }
  }
}

const tile = (title, figure, text, strong) =>
  make("div", { class: `card tile${strong ? " strong" : ""}` }, make("h3", {}, title), make("p", { class: "figure" }, figure), make("small", {}, text));

function showGaps(figure, text) {
  const { results } = predictor.info;
  $("gaps").replaceChildren(
    tile("Your last image", figure, text, true),
    tile("Web images rejected", percent(results.flagged_web), "by the novelty test"),
    tile("Held-out leaves rejected", percent(results.flagged_new_leaves), "nominal level 1%"),
  );
}

// Monitor ---------------------------------------------------------------------------------------

function restart() {
  watch = new Watch(predictor.info.mean_run);
  steps = [];
  showMonitor();
}

/** The money of the monitor as a multiple of its stake. */
function format(level) {
  return `${Number((level * predictor.info.mean_run).toPrecision(2)).toLocaleString("en")}×`;
}

function showMonitor() {
  const alarms = steps.flatMap((s, i) => (s.alarm ? [i + 1] : []));
  $("seen").textContent = steps.length;
  $("money").textContent = format(steps.at(-1)?.level ?? 1 / predictor.info.mean_run);
  $("state").classList.toggle("raised", alarms.length > 0);
  $("alarm").textContent = alarms.length ? `Alarm at image ${alarms.join(" and ")}` : steps.length ? "No shift detected" : "No image yet";
  $("stream").replaceChildren(...steps.slice(-40).map((s) => make("img", { src: s.url, alt: "", class: s.familiar ? "" : "odd" })));
  drawChart();
}

function drawChart() {
  const width = $("chart").clientWidth, height = 280, left = 58, right = 14, top = 26, bottom = 30;
  if (!width) return; // the view is hidden
  const count = Math.max(24, steps.length), decades = [-4, -3, -2, -1, 0];
  const x = (i) => left + ((i + 0.5) / count) * (width - left - right);
  const y = (level) => top + ((0.35 - Math.max(-4.5, Math.min(0.35, Math.log10(level)))) / 4.85) * (height - top - bottom);
  const parts = decades.flatMap((d) => [
    make("line", { x1: left, x2: width - right, y1: y(10 ** d), y2: y(10 ** d), class: d ? "grid" : "limit" }),
    make("text", { x: left - 10, y: y(10 ** d) + 4, "text-anchor": "end" }, `${(10 ** (d + 4)).toLocaleString("en")}×`),
  ]);
  parts.push(make("text", { x: left + 6, y: y(1) - 9, class: "name" }, "alarm"));
  parts.push(make("text", { x: left, y: height - 6 }, "image 1"), make("text", { x: width - right, y: height - 6, "text-anchor": "end" }, `image ${count}`));
  const point = (i) => `${x(i).toFixed(1)},${y(steps[i].level).toFixed(1)}`;
  // after an alarm the bets start again, and so does the line
  const runs = steps.reduce((runs, s, i) => ((!i || steps[i - 1].alarm ? runs.push([i]) : runs.at(-1).push(i)), runs), []);
  for (const run of runs) {
    const line = run.map(point).join("L"), floor = height - bottom;
    parts.push(make("path", { class: "area", d: `M${x(run[0])},${floor}L${line}L${x(run.at(-1))},${floor}Z` }), make("path", { class: "path", d: `M${line}` }));
  }
  steps.forEach((s, i) => {
    const tip = make("title", {}, `Image ${i + 1}: ${format(s.level)}`);
    parts.push(make("circle", { cx: x(i), cy: y(s.level), r: s.alarm ? 8 : 5, class: s.alarm ? "alarm" : "" }, tip));
  });
  $("chart").replaceChildren(...parts);
}
new ResizeObserver(() => predictor && drawChart()).observe($("chart"));

async function sendAll(kind) {
  for (const [i, example] of predictor.info.examples.entries())
    if (example.kind === kind) {
      await tryExample(i);
      if (!calm.matches) await new Promise((go) => setTimeout(go, 130));
    }
}
$("send-laboratory").addEventListener("click", () => handle(() => sendAll("laboratory")));
$("send-background").addEventListener("click", () => handle(() => sendAll("background")));
$("reset").addEventListener("click", () => busy || restart());

// About -----------------------------------------------------------------------------------------

function showAbout() {
  const { version, released, built, commit, run, results, classifier } = predictor.info;
  const { new_leaves, web } = results.classifiers[classifier];
  const day = (time) => new Date(time).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const range = (r) => `95% interval ${percent(r.low)} to ${percent(r.high)}`;
  $("figures").append(
    tile("Accuracy, held-out leaves", percent(new_leaves.value), range(new_leaves), true),
    tile("Accuracy, web images", percent(web.value), range(web)),
    tile("Web images rejected", percent(results.flagged_web), "no diagnosis is displayed for them"),
    ...Object.entries(results.farms).map(([year, r]) => tile(`Balanced accuracy, farms ${year}`, percent(r.value), range(r))),
    tile("Farm photographs rejected", percent(results.flagged_farms), "no diagnosis is displayed for them"),
  );
  $("step-photos").textContent = `${results.photographs.toLocaleString("en")} photographs of ${results.leaves} leaves`;
  $("version").textContent = `Model ${version}, released on ${day(released)}. Page built on ${day(built)}${commit ? ` from commit ${commit.slice(0, 7)}` : ""}.`;
  if (run) {
    $("run").href = `${REPOSITORY}/actions/runs/${run}`;
    $("run").hidden = false;
  }
}

start().catch((error) => {
  $("invite").textContent = "";
  document.body.classList.add("failed");
  $("status").textContent = "The model did not start";
  $("label").textContent = "The model did not start";
  $("advice").textContent = error.message;
});
