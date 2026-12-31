// The released model in a browser. Every step repeats the Python code of the service: images.preprocess,
// classifiers.py, novelty.Novelty, predict.Predictor and bets.Watch. tests/test_page.py compares the two.

const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const POWERS = [0.5, 0.8];
const COVER = 56; // side of the square that `explain` covers, and how far it moves each time
const STEP = 28;

// Resizing --------------------------------------------------------------------------------------
// Pillow's bicubic filter with its fixed-point arithmetic, because a browser's own resizing gives other pixels.

const BITS = 22;

function cubic(x) {
  x = Math.abs(x);
  if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
  if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  return 0;
}

/** For each output pixel, the first input pixel that counts and the weight of that one and the following ones. */
function coefficients(from, start, end, to) {
  start = Math.fround(start); // Pillow keeps the box in single precision
  const scale = Math.fround(Math.fround(end) - start) / to, stretch = Math.max(scale, 1), support = 2 * stretch;
  return Array.from({ length: to }, (_, i) => {
    const centre = start + (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - support + 0.5));
    const last = Math.min(from, Math.trunc(centre + support + 0.5));
    const raw = Array.from({ length: last - first }, (_, j) => cubic((first + j - centre + 0.5) / stretch));
    const sum = raw.reduce((a, b) => a + b, 0);
    const weights = raw.map((w) => Math.trunc((w / sum) * 2 ** BITS + (w < 0 ? -0.5 : 0.5)));
    return { first, weights };
  });
}

const clip = (sum) => Math.min(255, Math.max(0, (sum + 2 ** (BITS - 1)) >> BITS));

/** Make every row between `start` and `end` as long as `columns`. */
function shrinkRows(data, width, start, end, columns) {
  const size = columns.length, out = new Uint8Array(3 * size * (end - start));
  for (let y = start; y < end; y++)
    for (let x = 0; x < size; x++) {
      const { first, weights } = columns[x];
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = 0; j < weights.length; j++) sum += data[3 * (y * width + first + j) + c] * weights[j];
        out[3 * ((y - start) * size + x) + c] = clip(sum);
      }
    }
  return out;
}

/** Make every column as long as `rows`. The first row in `data` is row `start` of the photograph. */
function shrinkColumns(data, width, start, rows) {
  const size = rows.length, out = new Uint8Array(3 * width * size);
  for (let y = 0; y < size; y++) {
    const { first, weights } = rows[y];
    for (let i = 0; i < 3 * width; i++) {
      let sum = 0;
      for (let j = 0; j < weights.length; j++) sum += data[3 * (first - start + j) * width + i] * weights[j];
      out[3 * y * width + i] = clip(sum);
    }
  }
  return out;
}

/** Resize a part of an RGB image, given as three bytes per pixel, to a square, in the order that Pillow chooses. */
export function resize({ width, height, data }, size, [left, top, right, bottom]) {
  const columns = coefficients(width, left, right, size), rows = coefficients(height, top, bottom, size);
  const wide = left || right !== width || size !== width, high = top || bottom !== height || size !== height;
  if (height > size && height - size > 2 * (width - size)) {
    data = shrinkColumns(data, width, 0, rows);
    return wide ? shrinkRows(data, width, 0, size, columns) : data;
  }
  if (!wide) return high ? shrinkColumns(data, width, 0, rows) : data;
  const start = rows[0].first, end = rows[size - 1].first + rows[size - 1].weights.length;
  data = shrinkRows(data, width, start, end, columns);
  return high ? shrinkColumns(data, size, start, rows) : data;
}

/** Round to the nearest whole number, and halves to the even one, as Python does. */
function round(x) {
  const low = Math.floor(x);
  return x - low === 0.5 ? low + (low % 2) : Math.round(x);
}

/** The centre square that the network sees, as left, top, right and bottom. */
export function centre(width, height) {
  const scale = SIZE / Math.min(width, height);
  const [[left, right], [top, bottom]] = [width, height].map((side) => {
    const resized = Math.max(SIZE, round(side * scale)), start = Math.floor((resized - SIZE) / 2);
    return [(start * side) / resized, Math.min(side, ((start + SIZE) * side) / resized)];
  });
  return [left, top, right, bottom];
}

/** Turn an RGB image of any size into the input of the network. */
export function preprocess(image) {
  const data = resize(image, SIZE, centre(image.width, image.height)), out = new Float32Array(data.length);
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < SIZE * SIZE; i++) out[c * SIZE * SIZE + i] = (data[3 * i + c] / 255 - MEAN[c]) / STD[c];
  return out;
}

/** The drawn leaf of predict.drawn_leaf, whose stored answer the model has to repeat. */
export function drawnLeaf() {
  const width = 256, height = 320, data = new Uint8Array(3 * width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const grey = 150 + ((x + 2 * y) % 32);
      let colour = [grey, grey, grey];
      if (((x - 128) / 90) ** 2 + ((y - 160) / 130) ** 2 < 1) colour = [70, 130, 60];
      if ((x - 100) ** 2 + (y - 120) ** 2 < 300 || (x - 150) ** 2 + (y - 200) ** 2 < 300) colour = [90, 65, 45];
      data.set(colour, 3 * (y * width + x));
    }
  return { width, height, data };
}

// Classifiers -----------------------------------------------------------------------------------

/** A row vector times a matrix that is stored row by row, plus a bias. */
function product(x, matrix, bias) {
  const n = bias.length, out = Array.from(bias);
  for (let i = 0; i < x.length; i++) for (let k = 0; k < n; k++) out[k] += x[i] * matrix[i * n + k];
  return out;
}

function softmax(scores) {
  const top = Math.max(...scores), powers = scores.map((s) => Math.exp(s - top));
  const sum = powers.reduce((a, b) => a + b, 0);
  return powers.map((x) => x / sum);
}

const centred = (x, mean) => Array.from(x, (value, i) => value - mean[i]);
const reduced = (x, { mean, axes }) => product(centred(x, mean), axes, new Float64Array(axes.length / mean.length));

/** The probabilities of each kind of classifier, computed from the embedding and the arrays of that kind. */
const KINDS = {
  linear: (x, { mean, scale, weights, bias }) =>
    softmax(product(centred(x, mean).map((value, i) => value / scale[i]), weights, bias)),

  svm(x, a) {
    const z = reduced(x, a), margins = Array.from(a.offsets), n = margins.length;
    for (let row = 0; row < a.vectors.length / z.length; row++) {
      let square = 0;
      for (let i = 0; i < z.length; i++) square += (z[i] - a.vectors[row * z.length + i]) ** 2;
      const kernel = Math.exp(-a.gamma[0] * square);
      for (let k = 0; k < n; k++) margins[k] += kernel * a.duals[row * n + k];
    }
    return softmax(product(margins, a.weights, a.bias));
  },

  mlp(x, a) {
    const hidden = product(reduced(x, a), a.weights1, a.bias1).map((h) => Math.max(h, 0));
    return softmax(product(hidden, a.weights2, a.bias2));
  },

  forest(x, a) {
    const z = Float32Array.from(reduced(x, a)), n = a.shares.length / a.feature.length;
    const sum = new Array(n).fill(0);
    for (let node of a.roots) {
      for (let last = -1; node !== last; ) {
        last = node;
        node = z[a.feature[node]] <= a.threshold[node] ? a.left[node] : a.right[node];
      }
      for (let k = 0; k < n; k++) sum[k] += a.shares[node * n + k] / a.roots.length;
    }
    return sum;
  },
};

// Model -----------------------------------------------------------------------------------------

const TYPES = { float64: Float64Array, float32: Float32Array, int32: Int32Array };
const hex = (buffer) => Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");

export class Predictor {
  /**
   * Load the model that python -m potato_leaf.page wrote. `read(name)` returns the bytes of a file, and `ort`
   * is ONNX Runtime. Like the service, the model refuses to start when a file does not match its checksum
   * or when the test image gives another answer than the stored one.
   */
  static async load(read, ort) {
    const model = new Predictor();
    model.info = JSON.parse(new TextDecoder().decode(await read("model.json")));
    const files = {};
    for (const [name, expected] of Object.entries(model.info.files)) {
      files[name] = await read(name);
      if (hex(await crypto.subtle.digest("SHA-256", files[name])) !== expected)
        throw new Error(`${name} does not match its checksum.`);
    }
    model.classes = model.info.classes;
    const array = ({ type, start, shape }) =>
      new TYPES[type](files["arrays.bin"], start, shape.reduce((a, b) => a * b, 1));
    model.arrays = Object.fromEntries(
      Object.entries(model.info.arrays).map(([part, arrays]) => [
        part,
        Object.fromEntries(Object.entries(arrays).map(([name, place]) => [name, array(place)])),
      ]),
    );
    model.ort = ort;
    model.session = await ort.InferenceSession.create(new Uint8Array(files["backbone.onnx"]));
    const { probabilities } = await model.predict(drawnLeaf());
    const expected = model.info.test_card;
    if (!model.classes.every((name, i) => Math.abs(probabilities[name] - expected[i]) < 1e-3))
      throw new Error("The model does not repeat its stored answer to the test image.");
    return model;
  }

  async embed(input) {
    const image = new this.ort.Tensor("float32", input, [1, 3, SIZE, SIZE]);
    return (await this.session.run({ image })).embedding.data;
  }

  /** The log odds of a class for the served classifier. */
  async odds(input, k) {
    const { classifier } = this.info, p = KINDS[classifier](await this.embed(input), this.arrays[classifier]);
    return Math.log(p[k]) - Math.log(p.reduce((sum, x, i) => (i === k ? sum : sum + x), 0));
  }

  /**
   * What an answer rests on. A square is covered with the mean colour, which is zero for the network, and the
   * fall in the log odds of the answer is measured, for every place on a grid. Each cell of the result is the
   * mean fall over the squares that covered it, row by row.
   */
  async explain(image, label, progress = () => {}) {
    const input = preprocess(image), k = this.classes.indexOf(label), side = SIZE / STEP, places = side - COVER / STEP + 1;
    const before = await this.odds(input, k), falls = new Float64Array(side * side), covers = new Float64Array(side * side);
    for (let row = 0; row < places; row++)
      for (let column = 0; column < places; column++) {
        const covered = input.slice();
        for (let c = 0; c < 3; c++)
          for (let y = row * STEP; y < row * STEP + COVER; y++) {
            const start = (c * SIZE + y) * SIZE + column * STEP;
            covered.fill(0, start, start + COVER);
          }
        const fall = before - (await this.odds(covered, k));
        for (let i = row; i < row + COVER / STEP; i++)
          for (let j = column; j < column + COVER / STEP; j++) {
            falls[i * side + j] += fall;
            covers[i * side + j] += 1;
          }
        await progress((row * places + column + 1) / places ** 2);
      }
    return { side, falls: falls.map((sum, i) => sum / covers[i]) };
  }

  async predict(image) {
    const embedding = await this.embed(preprocess(image));
    const { classifier, others, false_alarm, version } = this.info;
    const named = (kind) => {
      const p = KINDS[kind](embedding, this.arrays[kind]);
      return Object.fromEntries(this.classes.map((name, i) => [name, p[i]]));
    };
    const probabilities = named(classifier), { familiarity, bound } = this.familiarity(embedding);
    return {
      label: this.classes.reduce((a, b) => (probabilities[b] > probabilities[a] ? b : a)),
      probabilities,
      familiarity,
      familiar: familiarity >= false_alarm,
      familiarity_bound: bound,
      model: version,
      others: Object.fromEntries(others.map((kind) => [kind, named(kind)])),
    };
  }

  familiarity(embedding) {
    const { leaves, neighbours, calibration, bounds } = this.arrays.novelty, size = embedding.length;
    const length = Math.sqrt(embedding.reduce((sum, x) => sum + x * x, 0));
    const similarity = [];
    for (let row = 0; row < leaves.length; row += size) {
      let sum = 0;
      for (let i = 0; i < size; i++) sum += leaves[row + i] * embedding[i];
      similarity.push(sum / length);
    }
    const nearest = similarity.sort((a, b) => b - a).slice(0, neighbours[0]);
    const score = 1 - nearest.reduce((a, b) => a + b, 0) / nearest.length;
    const higher = calibration.reduce((count, c) => count + (c >= score), 0);
    return { familiarity: (1 + higher) / (calibration.length + 1), bound: bounds[higher] ?? 1 };
  }
}

// Monitor ---------------------------------------------------------------------------------------

/** Bets on small values of `familiarity_bound` and raises an alarm when the photographs have changed. */
export class Watch {
  constructor(meanRun) {
    this.meanRun = meanRun;
    this.money = POWERS.map(() => 1);
  }

  get level() {
    return this.money.reduce((a, b) => a + b, 0) / POWERS.length / this.meanRun;
  }

  add(p) {
    this.money = this.money.map((m, i) => Math.max(m, 1) * POWERS[i] * p ** (POWERS[i] - 1));
    const level = this.level, alarm = level >= 1;
    if (alarm) this.money = POWERS.map(() => 1);
    return { level, alarm };
  }
}
