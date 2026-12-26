// Clean Plate detector: finds graphics laid over a video (watermarks, logos, captions, labels, timestamps).
// Two finders work together. A small text model (PP-OCRv3, run by ONNX Runtime on this device) finds lettering in frames
// across the video; lettering that stays in exactly the same place is an overlay. For logos without text, it looks for edges
// that stay put while the picture around them changes. The first also works when the camera never moves; the second can't.
const Detector = (() => {
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;

  // Small greyscale + colour copies of frames spread over the video.
  async function samples(src, onProgress) {
    const k = Math.min(1, 640 / Math.max(src.W, src.H)), w = Math.round(src.W * k), h = Math.round(src.H * k), D = src.duration, n = clamp(Math.round(D * 3), 10, 60);
    let times = Array.from({ length: n }, (_, i) => D * (i + 0.5) / n);
    if (D > 90) { // long video: full frames only, which are far quicker to reach
      const sink = new Mediabunny.EncodedPacketSink(src.track), snap = []; for (const t of times) { const p = await sink.getKeyPacket(t); if (p && p.timestamp !== snap[snap.length - 1]) snap.push(p.timestamp); }
      if (snap.length >= 24) times = snap;
    }
    const g = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true }), out = []; let i = 0; g.imageSmoothingQuality = 'medium';
    for await (const s of src.sink.samplesAtTimestamps(times)) { i++; onProgress?.(i / times.length); if (!s) continue; const f = shrink(g, s, w, h); f.t = s.timestamp; s.close(); if (!out.length || f.t > out[out.length - 1].t + 1e-3) out.push(f); }
    return { list: out, w, h, k };
  }
  function shrink(g, s, w, h) {
    s.draw(g, 0, 0, w, h); const px = g.getImageData(0, 0, w, h).data, n = w * h, y = new Float32Array(n), gx = new Int16Array(n), gy = new Int16Array(n);
    for (let i = 0; i < n; i++) y[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
    for (let r = 1; r < h - 1; r++) for (let c = 1; c < w - 1; c++) { const p = r * w + c; gx[p] = y[p + 1] - y[p - 1]; gy[p] = y[p + w] - y[p - w]; }
    return { px, gx, gy };
  }

  // Edges that stay put over a set of frames. Returns the mean edge (mx, my), a keep map, and how still the scene is.
  function lasting(fr, w, h, share = 0.8) {
    const n = w * h, N = fr.length, mx = new Float32Array(n), my = new Float32Array(n), act = new Float32Array(n), keep = new Uint8Array(n); let busy = 0, held = 0;
    for (const f of fr) for (let i = 0; i < n; i++) { const a = f.gx[i], b = f.gy[i]; mx[i] += a; my[i] += b; act[i] += Math.abs(a) + Math.abs(b); }
    const hits = new Uint8Array(n); for (let i = 0; i < n; i++) { mx[i] /= N; my[i] /= N; act[i] /= N; }
    for (const f of fr) for (let i = 0; i < n; i++) { const m = Math.abs(mx[i]) + Math.abs(my[i]); if (m < 9) continue; if (Math.abs(f.gx[i] - mx[i]) + Math.abs(f.gy[i] - my[i]) < 0.6 * m + 6) hits[i]++; }
    for (let i = 0; i < n; i++) { const k = hits[i] >= share * N; keep[i] = k ? 1 : 0; if (act[i] > 14) { busy++; if (k) held++; } }
    // Black bars around the picture and borders are not overlays: drop lines that run nearly right across.
    for (let r = 0; r < h; r++) { let c = 0; for (let x = 0; x < w; x++) c += keep[r * w + x]; if (c > 0.6 * w) keep.fill(0, r * w, r * w + w); }
    for (let x = 0; x < w; x++) { let c = 0; for (let r = 0; r < h; r++) c += keep[r * w + x]; if (c > 0.6 * h) for (let r = 0; r < h; r++) keep[r * w + x] = 0; }
    return { mx, my, keep, still: busy ? held / busy : 1 };
  }
  // Group marked pixels that sit close together (rx, ry apart) into boxes.
  function groups(m, w, h, rx, ry) {
    const cw = Math.ceil(w / rx), ch = Math.ceil(h / ry), cell = new Uint16Array(cw * ch), id = new Int32Array(cw * ch).fill(-1), out = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) cell[((y / ry) | 0) * cw + ((x / rx) | 0)]++;
    for (let s = 0; s < cell.length; s++) {
      if (cell[s] < 2 || id[s] >= 0) continue; const q = [s]; id[s] = out.length;
      const b = { x0: w, y0: h, x1: 0, y1: 0, n: 0 };
      while (q.length) { const c = q.pop(), X = c % cw, Y = (c / cw) | 0;
        for (let y = Y * ry; y < Math.min(h, Y * ry + ry); y++) for (let x = X * rx; x < Math.min(w, X * rx + rx); x++) if (m[y * w + x]) { b.n++; if (x < b.x0) b.x0 = x; if (x > b.x1) b.x1 = x; if (y < b.y0) b.y0 = y; if (y > b.y1) b.y1 = y; }
        for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const x = X + i, y = Y + j; if (x < 0 || y < 0 || x >= cw || y >= ch) continue; const k = y * cw + x; if (cell[k] >= 2 && id[k] < 0) { id[k] = out.length; q.push(k); } } }
      out.push({ x: b.x0, y: b.y0, w: b.x1 - b.x0 + 1, h: b.y1 - b.y0 + 1, n: b.n });
    }
    return out;
  }
  const area = b => b.w * b.h, cross = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const join = (a, b) => { const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y); a.w = Math.max(a.x + a.w, b.x + b.w) - x; a.h = Math.max(a.y + a.h, b.y + b.h) - y; a.x = x; a.y = y; };
  const sane = (b, w, h) => b.w >= 8 && b.h >= 5 && b.n >= 24 && area(b) < 0.3 * w * h && b.n / area(b) > 0.05 && !(b.w > 25 * b.h && b.h < 7) && !(b.h > 12 * b.w && b.w < 10);

  // The middle colour of a pixel over some frames, for a whole picture.
  function middle(fr, w, h) { const n = w * h, o = new Uint8Array(3 * n), v = new Uint8Array(Math.min(7, fr.length)), use = Array.from(v, (_, i) => fr[Math.round(i * (fr.length - 1) / Math.max(1, v.length - 1))]); for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) { for (let k = 0; k < v.length; k++) { const z = use[k].px[4 * i + c]; let j = k; while (j > 0 && v[j - 1] > z) { v[j] = v[j - 1]; j--; } v[j] = z; } o[3 * i + c] = v[v.length >> 1]; } return o; }
  // The most common colour in a box: its share, and the colour itself.
  function mainColour(M, w, b) { const H = new Map(); let best = 0, key = 0, n = 0; for (let y = b.y; y < b.y + b.h; y++) for (let x = b.x; x < b.x + b.w; x++) { const p = 3 * (y * w + x), k = (M[p] >> 4) << 8 | (M[p + 1] >> 4) << 4 | M[p + 2] >> 4, c = (H.get(k) || 0) + 1; H.set(k, c); n++; if (c > best) { best = c; key = k; } }
    const col = [(key >> 8) * 16 + 8, ((key >> 4) & 15) * 16 + 8, (key & 15) * 16 + 8]; let s = 0; for (let y = b.y; y < b.y + b.h; y++) for (let x = b.x; x < b.x + b.w; x++) { const p = 3 * (y * w + x); if (Math.abs(M[p] - col[0]) + Math.abs(M[p + 1] - col[1]) + Math.abs(M[p + 2] - col[2]) < 42) s++; } return { share: s / n, col }; }

  // Flat, straight-sided boxes in a still picture.
  function flatBoxes(M, w, h) {
    const n = w * h, seen = new Uint8Array(n), out = [], stack = new Int32Array(n);
    for (let s = 0; s < n; s += 7) {
      if (seen[s]) continue; const r = M[3 * s], g = M[3 * s + 1], b = M[3 * s + 2]; let top = 0, c = 0, x0 = w, x1 = 0, y0 = h, y1 = 0; stack[top++] = s; seen[s] = 1;
      while (top) { const p = stack[--top], x = p % w, y = (p / w) | 0; c++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const q of [x ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) if (q >= 0 && q < n && !seen[q] && Math.abs(M[3 * q] - r) + Math.abs(M[3 * q + 1] - g) + Math.abs(M[3 * q + 2] - b) < 26) { seen[q] = 1; stack[top++] = q; } }
      const bx = { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, n: c }; if (c < 0.0015 * n || area(bx) > 0.2 * n || bx.h < 9 || bx.w < 1.3 * bx.h || c / area(bx) < 0.5) continue;
      // all four sides must be straight: the fill reaches the box edge almost everywhere, and the colour changes just outside
      const same = (x, y) => { if (x < 0 || y < 0 || x >= w || y >= h) return false; const q = 3 * (y * w + x); return Math.abs(M[q] - r) + Math.abs(M[q + 1] - g) + Math.abs(M[q + 2] - b) < 40; };
      let inn = 0, outn = 0, tot = 0; for (let x = x0 + 2; x < x1 - 1; x++) for (const [i, o] of [[y0 + 1, y0 - 3], [y1 - 1, y1 + 3]]) { tot++; inn += same(x, i); outn += same(x, o); } for (let y = y0 + 2; y < y1 - 1; y++) for (const [i, o] of [[x0 + 1, x0 - 3], [x1 - 1, x1 + 3]]) { tot++; inn += same(i, y); outn += same(o, y); }
      if (inn > 0.93 * tot && outn < 0.12 * tot) { // and it must hold something, such as lettering
        let ink = 0; for (let y = y0 + 2; y < y1 - 1; y++) for (let x = x0 + 2; x < x1 - 1; x++) if (!same(x, y)) ink++; if (ink > 0.03 * area(bx)) out.push(bx);
      }
    }
    return out;
  }
  // ---------- the text model ----------
  const here = document.currentScript?.src || '', load = name => new Promise((ok, no) => { const s = document.createElement('script'); s.src = new URL(name, here || location.href).href; s.onload = ok; s.onerror = () => no(new Error('load ' + name)); document.head.append(s); });
  const bytes = t => { const b = atob(t), o = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) o[i] = b.charCodeAt(i); return o; };
  let model = null;
  function reader() {
    return model ||= (async () => {
      await load('ort.wasm.min.js'); await Promise.all([load('ort-wasm.js'), load('text-model.js')]);
      ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false; const u = URL.createObjectURL(new Blob([bytes(ORT_WASM)], { type: 'application/wasm' })); ort.env.wasm.wasmPaths = { 'ort-wasm-simd.wasm': u, 'ort-wasm.wasm': u, 'ort-wasm-simd-threaded.wasm': u, 'ort-wasm-threaded.wasm': u };
      const net = await ort.InferenceSession.create(bytes(TEXT_MODEL), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }); self.ORT_WASM = self.TEXT_MODEL = null; return net;
    })().catch(e => { model = null; throw e; });
  }
  // Text boxes in one frame, in units of the small w*h copy.
  async function readText(net, src, t, w, h) {
    const s = await src.sink.getSample(t); if (!s) return []; const k = Math.min(1, 960 / Math.max(src.W, src.H)), W = Math.max(32, Math.round(src.W * k / 32) * 32), H = Math.max(32, Math.round(src.H * k / 32) * 32), n = W * H;
    const g = new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'medium'; s.draw(g, 0, 0, W, H); s.close(); const px = g.getImageData(0, 0, W, H).data, inp = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { inp[i] = (px[4 * i + 2] / 255 - 0.485) / 0.229; inp[n + i] = (px[4 * i + 1] / 255 - 0.456) / 0.224; inp[2 * n + i] = (px[4 * i] / 255 - 0.406) / 0.225; }
    const res = await net.run({ [net.inputNames[0]]: new ort.Tensor('float32', inp, [1, 3, H, W]) }), P = res[net.outputNames[0]].data, seen = new Uint8Array(n), stack = new Int32Array(n), out = [];
    for (let s = 0; s < n; s++) {
      if (P[s] < 0.3 || seen[s]) continue; let top = 0, c = 0, sum = 0, x0 = W, x1 = 0, y0 = H, y1 = 0; stack[top++] = s; seen[s] = 1;
      while (top) { const p = stack[--top], x = p % W, y = (p / W) | 0; c++; sum += P[p]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; for (const q of [x ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < n && !seen[q] && P[q] >= 0.3) { seen[q] = 1; stack[top++] = q; } }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1; if (sum / c < 0.6 || bw < 8 || bh < 3 || c / (bw * bh) < 0.45) continue; // unsure, tiny, or slanted
      const g = 0.75 * bw * bh / (bw + bh) + 1, X = clamp(x0 - g, 0, W), Y = clamp(y0 - g, 0, H); out.push({ x: X * w / W, y: Y * h / H, w: (clamp(x1 + 1 + g, 0, W) - X) * w / W, h: (clamp(y1 + 1 + g, 0, H) - Y) * h / H, score: sum / c });
    }
    return out;
  }

  // Pull a box in to where most of its edges are, dropping stray lines that happened to touch it.
  function trim(b, keep, w) {
    for (let turn = 0; turn < 2; turn++) for (const row of [true, false]) {
      const len = row ? b.h : b.w, c = new Float32Array(len); for (let r = 0; r < b.h; r++) for (let x = 0; x < b.w; x++) if (keep[(b.y + r) * w + b.x + x]) c[row ? r : x]++;
      const peak = [...c].sort((p, q) => q - p)[Math.min(len - 1, 2)], cutoff = Math.max(0.9, peak * 0.14), gap = row ? Math.max(3, b.h * 0.12) : Math.max(8, b.h * 1.1); let best = [0, len, -1], i = 0;
      while (i < len) { if (c[i] < cutoff) { i++; continue; } let e = i, last = i, sum = 0; while (e < len && e - last <= gap) { if (c[e] >= cutoff) { last = e; sum += c[e]; } e++; } if (sum > best[2]) best = [i, last + 1, sum]; i = last + 1; while (i < len && c[i] < cutoff) i++; }
      if (row) { b.y += best[0]; b.h = best[1] - best[0]; } else { b.x += best[0]; b.w = best[1] - best[0]; }
    }
    b.n = 0; for (let r = 0; r < b.h; r++) for (let x = 0; x < b.w; x++) b.n += keep[(b.y + r) * w + b.x + x]; return b;
  }
  // Is the picture around the box really changing? If not, lasting edges prove nothing.
  function alive(fr, L, b, w, h) {
    const pad = Math.round(Math.max(b.h, 14)); let busy = 0, held = 0, n = 0;
    for (let y = Math.max(1, b.y - pad); y < Math.min(h - 1, b.y + b.h + pad); y += 2) for (let x = Math.max(1, b.x - pad); x < Math.min(w - 1, b.x + b.w + pad); x += 2) {
      if (x >= b.x - 3 && x < b.x + b.w + 3 && y >= b.y - 3 && y < b.y + b.h + 3) continue; const p = y * w + x; let lo = 255, hi = 0; for (const f of fr) { const v = f.px[4 * p + 1]; if (v < lo) lo = v; if (v > hi) hi = v; } n++; if (hi - lo > 34) busy++; if (L.keep[p]) held++;
    }
    return n > 0 && busy > 0.45 * n && held < 0.04 * n;
  }
  // Grow a box over a solid backing: pixels joined to it that hardly change while the video does.
  function backing(fr, b, w, h) {
    const use = Array.from({ length: Math.min(12, fr.length) }, (_, i, l) => fr[Math.round(i * (fr.length - 1) / 11)] || fr[0]), calm = new Int8Array(w * h).fill(-1);
    const quiet = p => { if (calm[p] >= 0) return calm[p]; let s = 0, s2 = 0; for (const f of use) { const v = f.px[4 * p] + f.px[4 * p + 1] + f.px[4 * p + 2]; s += v; s2 += v * v; } const m = s / use.length; return calm[p] = Math.sqrt(Math.max(0, s2 / use.length - m * m)) < 15 ? 1 : 0; };
    let inside = 0; for (let y = b.y; y < b.y + b.h; y++) for (let x = b.x; x < b.x + b.w; x++) inside += quiet(y * w + x); if (inside < 0.72 * area(b)) return null; // see-through
    let { x, y } = b, X = b.x + b.w, Y = b.y + b.h; const row = r => { let c = 0; for (let i = x; i < X; i++) c += quiet(r * w + i); return c > 0.8 * (X - x); }, col = q => { let c = 0; for (let i = y; i < Y; i++) c += quiet(i * w + q); return c > 0.8 * (Y - y); };
    for (let go = true; go;) { go = false; if (y > 0 && row(y - 1)) { y--; go = true; } if (Y < h && row(Y)) { Y++; go = true; } if (x > 0 && col(x - 1)) { x--; go = true; } if (X < w && col(X)) { X++; go = true; } }
    const g = { x, y, w: X - x, h: Y - y }; return area(g) < 0.3 * w * h && area(g) < 12 * area(b) ? g : { x: b.x, y: b.y, w: b.w, h: b.h };
  }

  // The overlay's own edges inside a box, learnt from frames that have it; then how strongly they show in any frame (1 = there, 0 = gone).
  function learn(fr, b, w) {
    const X = Math.floor(b.x), Y = Math.floor(b.y), W = Math.ceil(b.x + b.w) - X, H = Math.ceil(b.y + b.h) - Y, mx = new Float32Array(W * H), my = new Float32Array(W * H), N = fr.length; let z = 0, c = 0;
    for (const f of fr) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const p = (y + Y) * w + x + X; mx[y * W + x] += f.gx[p] / N; my[y * W + x] += f.gy[p] / N; }
    for (let i = 0; i < W * H; i++) { if (Math.abs(mx[i]) + Math.abs(my[i]) < 9) mx[i] = my[i] = 0; else c++; z += mx[i] ** 2 + my[i] ** 2; } return { X, Y, W, H, mx, my, z, edge: Math.sqrt(z / Math.max(1, c)) };
  }
  function shows(f, T, w) { let a = 0, e = 0; for (let y = 0; y < T.H; y++) for (let x = 0; x < T.W; x++) { const i = y * T.W + x, m = T.mx[i] ** 2 + T.my[i] ** 2; if (!m) continue; const p = (y + T.Y) * w + x + T.X, gx = f.gx[p], gy = f.gy[p]; a += clamp(gx * T.mx[i] + gy * T.my[i], -m, 1.5 * m); e += Math.min(4 * m, gx * gx + gy * gy); } return e ? a / Math.sqrt(T.z * Math.max(e, 0.3 * T.z)) : 0; }

  // kind: 'all' | 'watermark' | 'label'. Returns [{x, y, w, h (0..1), from, to, kind}], best first.
  async function find(src, kind = 'all', onProgress) {
    const { list: fr, w, h } = await samples(src, p => onProgress?.(p * 0.3)); if (fr.length < 3) return [];
    const found = [], N = fr.length, rx = Math.max(6, Math.round(Math.max(w, h) / 80)), ry = Math.max(4, Math.round(Math.max(w, h) / 130));
    // 1. Lettering that is in the same place in several frames.
    const picks = [], K = Math.min(N, clamp(Math.round(src.duration / 1.2), 7, 20)); for (let i = 0; i < K; i++) picks.push(Math.round((i + 0.5) * N / K - 0.5));
    try {
      const net = await reader(), seen = []; let done = 0;
      for (const i of picks) {
        for (const b of await readText(net, src, fr[i].t, w, h)) {
          const k = seen.find(c => { const o = cross(b, c), u = area(b) + area(c) - o; return o > 0.55 * u && Math.abs(b.y - c.y) < 0.3 * c.h + 1.5; });
          if (k) { if (k.at[k.at.length - 1] !== i) k.at.push(i); k.all.push(b); } else seen.push({ ...b, at: [i], all: [b] });
        }
        onProgress?.(0.3 + 0.55 * ++done / K); await new Promise(r => setTimeout(r));
      }
      for (const c of seen) { if (c.at.length < Math.min(2, K)) continue; const mid = f => c.all.map(f).sort((a, b) => a - b)[c.all.length >> 1], x = mid(b => b.x), y = mid(b => b.y), X = mid(b => b.x + b.w), Y = mid(b => b.y + b.h); found.push({ x, y, w: X - x, h: Y - y, n: 1e4 * c.at.length, why: 'text', at: c.at, on: c.at.map(i => fr[i]) }); }
    } catch (e) { console.warn('text model', e); }
    // 2. Logos: edges that last while the scene moves.
    const size = Math.min(N, 12), hop = Math.max(4, Math.ceil((N - size) / 5)), sets = [fr]; if (N > size) for (let i = 0; i + size <= N; i += hop) sets.push(fr.slice(i, i + size));
    for (const set of sets) { await new Promise(r => setTimeout(r)); const L = lasting(set, w, h, 0.85); if (L.still > 0.25) continue; for (const g of groups(L.keep, w, h, rx, ry)) { if (g.n < 40) continue; const b = trim(g, L.keep, w); if (sane(b, w, h) && b.n > 40 && alive(set, L, b, w, h)) found.push({ ...b, why: 'edges', on: set }); } }
    // When does each one show? Then merge repeats of the same thing.
    const items = [];
    for (const b of found) {
      const T = learn(b.on, b, w); if (!T.z) continue; const on = fr.map(f => shows(f, T, w) > 0.5), runs = []; on.forEach((v, i) => { const r = runs[runs.length - 1]; if (!v) return; if (r && i - r[1] <= 2) r[1] = i; else runs.push([i, i]); });
      for (const [i, j] of runs) { const many = j - i + 1; if (b.why === 'edges' ? many < 0.65 * N || !alive(fr.slice(i, j + 1), { keep: new Uint8Array(w * h) }, b, w, h) : many < Math.min(3, N) || b.at.filter(k => k >= i && k <= j).length < Math.max(1, 0.45 * picks.filter(k => k >= i && k <= j).length)) continue; // the model must agree most of the time
        if (b.why === 'text' && (b.w < 1.5 * b.h || T.edge < 24) && !alive(fr, { keep: new Uint8Array(w * h) }, b, w, h)) continue; // squarish or faint shapes in a still scene are usually real things
        const v = { ...b, T, i, j }; delete v.on; items.push(v); }
    }
    items.sort((a, b) => (b.why === 'text') - (a.why === 'text') || (b.j - b.i) - (a.j - a.i) || area(b) - area(a)); const kept = [];
    for (const a of items) { const k = kept.find(b => { const c = cross(a, b), t = Math.min(a.j, b.j) - Math.max(a.i, b.i) + 1; return t > 0.5 * (a.j - a.i + 1) && c > 0.3 * Math.min(area(a), area(b)); }); if (!k) kept.push(a); else if (a.why === 'text' && k.why === 'text' && area(a) > area(k) && area(a) < 1.6 * area(k)) join(k, a); }
    // Pieces of one line of text, or an icon beside its name, belong together.
    for (let again = true; again;) { again = false; outer: for (const a of kept) for (const b of kept) { if (a === b || Math.abs(a.i - b.i) > 1 || Math.abs(a.j - b.j) > 1) continue; const gx = Math.max(a.x, b.x) - Math.min(a.x + a.w, b.x + b.w), gy = Math.max(a.y, b.y) - Math.min(a.y + a.h, b.y + b.h), H = Math.min(a.h, b.h); if ((gx < 1.1 * H + 4 && gy < -0.4 * H) || (gy < 0.6 * H + 2 && gx < -0.5 * Math.min(a.w, b.w))) { join(a, b); kept.splice(kept.indexOf(b), 1); again = true; break outer; } } }
    // Name them: a flat backing or a short stay makes a label; see-through or bare lettering that stays is a watermark.
    const out = [], best = kept.filter(b => area(b) < 0.35 * w * h).sort((a, b) => (b.j - b.i) - (a.j - a.i) || b.n - a.n).slice(0, 12);
    for (const b of best) {
      const mine = fr.slice(b.i, b.j + 1), M = middle(mine, w, h); for (const k of ['x', 'y']) { const e = Math.ceil(b[k] + b[k === 'x' ? 'w' : 'h']); b[k] = Math.max(0, Math.floor(b[k])); b[k === 'x' ? 'w' : 'h'] = Math.min(k === 'x' ? w : h, e) - b[k]; }
      const box = flatBoxes(M, w, h).filter(f => cross(f, b) > 0.75 * area(b) && area(f) < 14 * area(b)).sort((p, q) => area(p) - area(q))[0], moving = alive(mine, { keep: new Uint8Array(w * h) }, b, w, h), back = box || (moving ? backing(mine, b, w, h) : null); if (back) { const { x, y, w, h } = back; join(b, { x, y, w, h }); }
      const c = mainColour(M, w, b), long = (b.j - b.i + 1) / N; let ring = 0, rn = 0;
      for (let x = b.x - 5; x < b.x + b.w + 5; x += 2) for (const y of [b.y - 5, b.y + b.h + 4]) if (x >= 0 && y >= 0 && x < w && y < h) { const p = 3 * (y * w + x); rn++; if (Math.abs(M[p] - c.col[0]) + Math.abs(M[p + 1] - c.col[1]) + Math.abs(M[p + 2] - c.col[2]) < 60) ring++; }
      const solid = !!box || (!!back && c.share > 0.35 && ring < 0.5 * rn), twin = best.some(o => o !== b && !cross(o, b) && Math.abs(o.w - b.w) < 0.15 * b.w && Math.abs(o.h - b.h) < 0.25 * b.h && (o.i > b.j || o.j < b.i)), type = solid || (long < 0.3 && !twin) ? 'label' : 'watermark'; // twins: a watermark that jumps about
      if (kind !== 'all' && kind !== type) continue;
      const step = fr.length > 1 ? (fr[fr.length - 1].t - fr[0].t) / (fr.length - 1) : 0, from = b.i === 0 ? 0 : await edge(src, b, fr[b.i - 1].t, fr[b.i].t, w, h, false), to = b.j === fr.length - 1 ? src.duration : await edge(src, b, fr[b.j].t, fr[b.j + 1].t, w, h, true);
      const pad = solid ? 3 : b.why === 'text' ? 1 : 4, x0 = clamp(b.x - pad, 0, w), y0 = clamp(b.y - pad, 0, h);
      out.push({ x: x0 / w, y: y0 / h, w: (clamp(b.x + b.w + pad, 0, w) - x0) / w, h: (clamp(b.y + b.h + pad, 0, h) - y0) / h, from, to, kind: type, solid, why: b.why, n: b.n }); onProgress?.(0.85 + 0.15 * out.length / kept.length);
    }
    onProgress?.(1); return out.sort((a, b) => (b.to - b.from) - (a.to - a.from) || b.n - a.n).slice(0, 12);
  }
  // Narrow down the moment an overlay appears (or goes, if last) between two times.
  async function edge(src, b, lo, hi, w, h, last) {
    const g = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
    for (let k = 0; k < 5 && hi - lo > 0.05; k++) { const t = (lo + hi) / 2, s = await src.sink.getSample(t); if (!s) break; const on = shows(shrink(g, s, w, h), b.T, w) > 0.3; s.close(); if (on === last) lo = t; else hi = t; }
    return last ? Math.min(src.duration, hi + 0.05) : Math.max(0, lo - 0.05);
  }
  return { find };
})();
