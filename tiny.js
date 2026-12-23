// Plain-JS inference for the TinyGPT exported by train.py.
// No framework, no WASM: works in any browser, Safari on iOS included.
//
//   const m = loadTiny(manifestJson, arrayBufferOfWeightsBin);
//   m.generate("Привет", 80, 0.9)  -> string

export function loadTiny(manifest, buffer) {
  const W = new Float32Array(buffer);
  const tensors = new Map();
  for (const t of manifest.tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    tensors.set(t.name, W.subarray(t.offset, t.offset + n));
  }
  const get = (name) => {
    const t = tensors.get(name);
    if (!t) throw new Error("missing tensor " + name);
    return t;
  };

  const chars = Array.from(manifest.chars);
  const stoi = new Map(chars.map((c, i) => [c, i]));
  const V = chars.length;
  const D = manifest.n_embd;
  const H = manifest.n_head;
  const L = manifest.n_layer;
  const BLOCK = manifest.block;
  const HD = D / H;
  const TOK = get("tok.weight");
  const POS = get("pos.weight");
  const LNF_W = get("lnf.weight");
  const LNF_B = get("lnf.bias");

  function layerNorm(x, g, b) {
    let m = 0;
    for (let i = 0; i < D; i++) m += x[i];
    m /= D;
    let v = 0;
    for (let i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    v /= D;
    const inv = 1 / Math.sqrt(v + 1e-5);
    const out = new Float32Array(D);
    for (let i = 0; i < D; i++) out[i] = (x[i] - m) * inv * g[i] + b[i];
    return out;
  }

  // PyTorch nn.Linear: weight is [out, in], row-major.
  function linear(x, w, b, inDim, outDim) {
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let s = b[o];
      const off = o * inDim;
      for (let i = 0; i < inDim; i++) s += w[off + i] * x[i];
      out[o] = s;
    }
    return out;
  }

  function gelu(x) {
    const c = Math.sqrt(2 / Math.PI);
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      out[i] = 0.5 * v * (1 + Math.tanh(c * (v + 0.044715 * v * v * v)));
    }
    return out;
  }

  // Logits for the last position of ids (ids.length <= BLOCK).
  function logitsLast(ids) {
    const T = ids.length;
    let xs = new Array(T);
    for (let t = 0; t < T; t++) {
      const x = new Float32Array(D);
      const tokOff = ids[t] * D;
      const posOff = t * D;
      for (let i = 0; i < D; i++) x[i] = TOK[tokOff + i] + POS[posOff + i];
      xs[t] = x;
    }

    const scale = 1 / Math.sqrt(HD);
    for (let l = 0; l < L; l++) {
      const p = `blocks.${l}.`;
      const qkvW = get(p + "qkv.weight"), qkvB = get(p + "qkv.bias");
      const projW = get(p + "proj.weight"), projB = get(p + "proj.bias");
      const fcW = get(p + "fc.weight"), fcB = get(p + "fc.bias");
      const fc2W = get(p + "fc2.weight"), fc2B = get(p + "fc2.bias");

      const qkv = xs.map((x) => {
        const h = layerNorm(x, get(p + "ln1.weight"), get(p + "ln1.bias"));
        return linear(h, qkvW, qkvB, D, 3 * D);
      });

      // Causal multi-head attention.
      const ys = xs.map(() => new Float32Array(D));
      for (let hh = 0; hh < H; hh++) {
        const qo = hh * HD, ko = D + hh * HD, vo = 2 * D + hh * HD;
        for (let t = 0; t < T; t++) {
          const scores = new Float32Array(t + 1);
          let maxS = -Infinity;
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            for (let j = 0; j < HD; j++) dot += qkv[t][qo + j] * qkv[s][ko + j];
            scores[s] = dot * scale;
            if (scores[s] > maxS) maxS = scores[s];
          }
          let sum = 0;
          for (let s = 0; s <= t; s++) {
            scores[s] = Math.exp(scores[s] - maxS);
            sum += scores[s];
          }
          for (let s = 0; s <= t; s++) {
            const pr = scores[s] / sum;
            for (let j = 0; j < HD; j++) ys[t][hh * HD + j] += pr * qkv[s][vo + j];
          }
        }
      }

      for (let t = 0; t < T; t++) {
        const pr = linear(ys[t], projW, projB, D, D);
        for (let i = 0; i < D; i++) xs[t][i] += pr[i];
        const h2 = layerNorm(xs[t], get(p + "ln2.weight"), get(p + "ln2.bias"));
        const f = gelu(linear(h2, fcW, fcB, D, 4 * D));
        const f2 = linear(f, fc2W, fc2B, 4 * D, D);
        for (let i = 0; i < D; i++) xs[t][i] += f2[i];
      }
    }

    const last = layerNorm(xs[T - 1], LNF_W, LNF_B);
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      let s = 0;
      const off = v * D;
      for (let i = 0; i < D; i++) s += TOK[off + i] * last[i];
      logits[v] = s;
    }
    return logits;
  }

  function sample(rawLogits, temp, bias = null) {
    const logits = bias ? rawLogits.map((v, i) => v + bias[i]) : rawLogits;
    let maxL = -Infinity;
    for (const v of logits) if (v > maxL) maxL = v;
    const probs = new Float64Array(V);
    let sum = 0;
    for (let i = 0; i < V; i++) {
      probs[i] = Math.exp((logits[i] - maxL) / temp);
      sum += probs[i];
    }
    let r = Math.random() * sum;
    for (let i = 0; i < V; i++) {
      r -= probs[i];
      if (r <= 0) return i;
    }
    return V - 1;
  }

  function generate(prompt, n, temp = 0.9) {
    let ids = Array.from(prompt).filter((c) => stoi.has(c)).map((c) => stoi.get(c));
    if (ids.length === 0) ids = [0];
    const out = ids.slice();
    for (let k = 0; k < n; k++) {
      const ctx = out.slice(-BLOCK);
      out.push(sample(logitsLast(ctx), temp));
    }
    return out.map((i) => chars[i]).join("");
  }

  // One sampled token id from the running context ids (array of token ids).
  function step(ids, temp = 0.9, bias = null) {
    return sample(logitsLast(ids.slice(-BLOCK)), temp, bias);
  }

  // Additive logit bias per token: value is added to the logit of every
  // character matching the pattern (e.g. a negative value discourages it).
  function makeBias(pattern, value) {
    const bias = new Float32Array(V);
    for (let i = 0; i < V; i++) if (pattern.test(chars[i])) bias[i] = value;
    return bias;
  }

  function encode(text) {
    return Array.from(text).filter((c) => stoi.has(c)).map((c) => stoi.get(c));
  }

  return { generate, step, encode, makeBias, chars, logitsLast, stoi };
}
