// Clean Plate engine: hides a marked area of a video by rebuilding what is behind it.
// For every frame it (1) borrows real pixels from nearby frames where the background was visible,
// tracking camera movement, and (2) paints whatever is left from the surrounding picture.
function makeEngine() { // a named function, so its own source can be handed to a worker
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;

  // ---------- small image helpers (all work on a crop of w*h pixels) ----------
  function luma(rgba, n) {
    const y = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) y[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    return y;
  }
  // Half-size luma that ignores hidden pixels.
  function half(y, ok, w, h) {
    const W = w >> 1, H = h >> 1, Y = new Float32Array(W * H), K = new Uint8Array(W * H);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const p = 2 * j * w + 2 * i, q = j * W + i;
      Y[q] = (y[p] + y[p + 1] + y[p + w] + y[p + w + 1]) / 4;
      K[q] = ok[p] & ok[p + 1] & ok[p + w] & ok[p + w + 1];
    }
    return { y: Y, ok: K, w: W, h: H };
  }
  function dilate(m, w, h, r) {
    if (r < 1) return m.slice();
    const t = new Uint8Array(w * h), o = new Uint8Array(w * h);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (m[j * w + i])
      for (let k = Math.max(0, i - r); k <= Math.min(w - 1, i + r); k++) t[j * w + k] = 1;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (t[j * w + i])
      for (let k = Math.max(0, j - r); k <= Math.min(h - 1, j + r); k++) o[k * w + i] = 1;
    return o;
  }

  // Smooth fill: coarse-to-fine solve so the hole takes on the colours around it.
  // rgb: Float32Array(n*3); hole: 1 = to fill, 0 = known, 2 = neither (left alone and not looked at). Edits rgb in place.
  function smoothFill(rgb, hole, w, h, rounds = 12) {
    let m = 0; for (let i = 0; i < hole.length; i++) if (hole[i] === 1) m++;
    if (!m) return;
    const list = new Int32Array(m), nb = new Int32Array(4 * m); m = 0;
    for (let i = 0; i < hole.length; i++) if (hole[i] === 1) list[m++] = i;
    if (w > 3 && h > 3) {
      const W = (w + 1) >> 1, H = (h + 1) >> 1, C = new Float32Array(W * H * 3), K = new Uint8Array(W * H);
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        let r = 0, g = 0, b = 0, c = 0, want = 0;
        for (let y = 2 * j; y < 2 * j + 2 && y < h; y++) for (let x = 2 * i; x < 2 * i + 2 && x < w; x++) {
          const p = y * w + x; if (hole[p]) { if (hole[p] === 1) want = 1; continue; }
          r += rgb[3 * p]; g += rgb[3 * p + 1]; b += rgb[3 * p + 2]; c++;
        }
        const q = j * W + i;
        if (c) { C[3 * q] = r / c; C[3 * q + 1] = g / c; C[3 * q + 2] = b / c; } else K[q] = want ? 1 : 2;
      }
      smoothFill(C, K, W, H, rounds);
      for (let k = 0; k < m; k++) {
        const p = list[k], x = p % w, y = (p / w) | 0, X = x >> 1, Y = y >> 1; let X2 = X + (x & 1 ? 1 : -1), Y2 = Y + (y & 1 ? 1 : -1); if (X2 < 0 || X2 >= W) X2 = X; if (Y2 < 0 || Y2 >= H) Y2 = Y;
        const a = Y * W + X; let b = Y * W + X2, c = Y2 * W + X, d = Y2 * W + X2; if (K[b] === 2) b = a; if (K[c] === 2) c = a; if (K[d] === 2) d = a;
        for (let v = 0; v < 3; v++) rgb[3 * p + v] = 0.5625 * C[3 * a + v] + 0.1875 * (C[3 * b + v] + C[3 * c + v]) + 0.0625 * C[3 * d + v];
      }
    }
    for (let k = 0; k < m; k++) {
      const p = list[k], x = p % w; let l = x ? p - 1 : p + 1, r = x < w - 1 ? p + 1 : p - 1, u = p >= w ? p - w : p + w, d = p + w < hole.length ? p + w : p - w;
      const ok = q => q >= 0 && q < hole.length && hole[q] !== 2 ? 3 * q : 3 * p; nb[4 * k] = ok(l); nb[4 * k + 1] = ok(r); nb[4 * k + 2] = ok(u); nb[4 * k + 3] = ok(d);
    }
    for (let it = 0; it < rounds; it++) for (let j = 0; j < m; j++) {
      const k = it & 1 ? m - 1 - j : j, p = 3 * list[k], a = nb[4 * k], b = nb[4 * k + 1], c = nb[4 * k + 2], d = nb[4 * k + 3];
      rgb[p] = (rgb[a] + rgb[b] + rgb[c] + rgb[d]) * 0.25; rgb[p + 1] = (rgb[a + 1] + rgb[b + 1] + rgb[c + 1] + rgb[d + 1]) * 0.25; rgb[p + 2] = (rgb[a + 2] + rgb[b + 2] + rgb[c + 2] + rgb[d + 2]) * 0.25;
    }
  }

  // Texture fill: finds, for each hidden pixel, a visible spot whose surroundings match (PatchMatch).
  // Returns an offset map, so later frames can reuse the same choice and stay steady.
  function textureMap(rgb0, hole, w, h) {
    const levels = [{ rgb: rgb0, hole, w, h }];
    while (Math.min(levels[0].w, levels[0].h) > 48 && levels.length < 5) {
      const L = levels[0], W = L.w >> 1, H = L.h >> 1, C = new Float32Array(W * H * 3), K = new Uint8Array(W * H);
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const p = 2 * j * L.w + 2 * i, q = j * W + i, a = [p, p + 1, p + L.w, p + L.w + 1]; let c = 0, r = 0, g = 0, b = 0;
        for (const s of a) if (!L.hole[s]) { r += L.rgb[3 * s]; g += L.rgb[3 * s + 1]; b += L.rgb[3 * s + 2]; c++; }
        if (c) { C[3 * q] = r / c; C[3 * q + 1] = g / c; C[3 * q + 2] = b / c; }
        K[q] = c < 4 ? 1 : 0;
      }
      levels.unshift({ rgb: C, hole: K, w: W, h: H });
    }
    let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    let prev = null;
    for (const [li, L] of levels.entries()) {
      const { w, h } = L, img = L.rgb.slice(), H = L.hole; let count = 0; for (const v of H) count += v;
      const big = count > 12000, R = big ? 2 : 3, near = dilate(H, w, h, R);
      if (!prev) smoothFill(img, H, w, h);
      // Allowed sources: patches that are fully visible.
      const src = []; const okS = new Uint8Array(w * h);
      for (let y = R; y < h - R; y++) for (let x = R; x < w - R; x++) if (!near[y * w + x]) { okS[y * w + x] = 1; src.push(y * w + x); }
      if (src.length < 20) return null;
      const T = []; for (let p = 0; p < w * h; p++) if (near[p]) T.push(p);
      const nn = new Int32Array(w * h).fill(-1);
      for (const p of T) {
        const x = p % w, y = (p / w) | 0; let s = -1;
        if (prev) {
          const q = Math.min(prev.h - 1, y >> 1) * prev.w + Math.min(prev.w - 1, x >> 1), o = prev.nn[q];
          if (o >= 0) { const sx = x + 2 * (o % prev.w - q % prev.w), sy = y + 2 * (((o / prev.w) | 0) - ((q / prev.w) | 0)); if (sx >= 0 && sy >= 0 && sx < w && sy < h && okS[sy * w + sx]) s = sy * w + sx; }
        }
        nn[p] = s >= 0 ? s : src[(rnd() * src.length) | 0];
      }
      const paint = () => {
        const out = new Float32Array(T.length * 3);
        T.forEach((p, k) => {
          if (!H[p]) return; const x = p % w, y = (p / w) | 0; let r = 0, g = 0, b = 0, c = 0;
          for (let v = -R; v <= R; v += 1) for (let u = -R; u <= R; u += 1) {
            const X = x + u, Y = y + v; if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
            const o = nn[Y * w + X]; if (o < 0) continue;
            const s = o - v * w - u, wt = 1 / (0.05 + dist[Y * w + X]) / (1 + u * u + v * v);
            r += wt * L.rgb[3 * s]; g += wt * L.rgb[3 * s + 1]; b += wt * L.rgb[3 * s + 2]; c += wt;
          }
          if (c) { out[3 * k] = r / c; out[3 * k + 1] = g / c; out[3 * k + 2] = b / c; }
        });
        T.forEach((p, k) => { if (H[p]) for (let c = 0; c < 3; c++) img[3 * p + c] = out[3 * k + c]; });
      };
      const dist = new Float32Array(w * h).fill(1e9);
      const D = (p, s, best) => {
        const x = p % w, y = (p / w) | 0; let d = 0, n = 0;
        for (let v = -R; v <= R; v++) {
          const Y = y + v; if (Y < 0 || Y >= h) continue;
          for (let u = -R; u <= R; u++) {
            const X = x + u; if (X < 0 || X >= w) continue;
            const a = 3 * (Y * w + X), b = 3 * (s + v * w + u), wt = H[Y * w + X] ? 1 : 3;
            const e0 = img[a] - L.rgb[b], e1 = img[a + 1] - L.rgb[b + 1], e2 = img[a + 2] - L.rgb[b + 2];
            d += wt * (e0 * e0 + e1 * e1 + e2 * e2); n += wt;
          }
          if (d > best * 150) return 1e9;
        }
        return d / n;
      };
      if (prev) { for (const p of T) dist[p] = 1; paint(); }
      const rounds = big ? 1 : li === levels.length - 1 ? 2 : li === levels.length - 2 ? 3 : 6;
      for (let round = 0; round < rounds; round++) {
        for (const p of T) dist[p] = D(p, nn[p], 1e9);
        for (let it = 0; it < (big ? 2 : 3); it++) {
          const f = it & 1 ? -1 : 1;
          for (let k = 0; k < T.length; k++) {
            const p = T[f > 0 ? k : T.length - 1 - k], x = p % w;
            for (const q of [p - f, p - f * w]) {
              if (q < 0 || q >= w * h || nn[q] < 0) continue;
              const s = nn[q] + (p - q); if (s < 0 || s >= w * h || !okS[s]) continue;
              const d = D(p, s, dist[p]); if (d < dist[p]) { dist[p] = d; nn[p] = s; }
            }
            for (let r = big ? 0 : Math.max(w, h) >> 1; r > 1; r >>= 1) {
              const sx = (nn[p] % w) + (((rnd() * 2 - 1) * r) | 0), sy = ((nn[p] / w) | 0) + (((rnd() * 2 - 1) * r) | 0);
              if (sx < 0 || sy < 0 || sx >= w || sy >= h || !okS[sy * w + sx]) continue;
              const s = sy * w + sx, d = D(p, s, dist[p]); if (d < dist[p]) { dist[p] = d; nn[p] = s; }
            }
          }
        }
        if (round < rounds - 1) paint();
      }
      prev = { nn, w, h };
    }
    return prev.nn;
  }
  // ---------- camera movement between two crops ----------
  const at = (a, w, x, y) => { const i = x | 0, j = y | 0, fx = x - i, fy = y - j, p = j * w + i; return (a[p] * (1 - fx) + a[p + 1] * fx) * (1 - fy) + (a[p + w] * (1 - fx) + a[p + w + 1] * fx) * fy; };
  // d such that B(x) looks like A(x - d). guess: the last movement, tried first because cameras move steadily.
  function motion(A, B, guess) {
    const a = A[2], b = B[2], w = a.w, h = a.h;
    if (!b.pts) { const st = Math.max(1, Math.round(Math.sqrt(w * h / 420))), l = []; for (let y = 1; y < h - 1; y += st) for (let x = 1; x < w - 1; x += st) if (b.ok[y * w + x]) l.push(x, y); b.pts = Int32Array.from(l); }
    const pts = b.pts, need = Math.max(12, pts.length * 0.15), R = 11; let best = 1e9, bx = 0, by = 0, zero = 1e9;
    const test = (dx, dy) => {
      let e = 0, n = 0;
      for (let k = 0; k < pts.length; k += 2) {
        const x = pts[k] - dx, y = pts[k + 1] - dy; if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const q = y * w + x; if (!a.ok[q]) continue; const d = Math.abs(a.y[q] - b.y[pts[k + 1] * w + pts[k]]); e += d < 40 ? d : 40; n++;
      }
      if (n < need) return; e = e / n + 0.02 * (Math.abs(dx) + Math.abs(dy));
      if (!dx && !dy) zero = e; if (e < best) { best = e; bx = dx; by = dy; }
    };
    const gx = Math.round(guess[0] / 4), gy = Math.round(guess[1] / 4); test(0, 0);
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) if (Math.abs(gx + dx) <= R && Math.abs(gy + dy) <= R) test(gx + dx, gy + dy);
    if (best > 7 || Math.abs(bx - gx) === 2 || Math.abs(by - gy) === 2) for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) test(dx, dy);
    if (zero < best + 0.15) { bx = by = 0; }
    let dx = bx * 2, dy = by * 2, err = best;
    for (const l of [1, 0]) {
      const P = A[l], Q = B[l], w = P.w, h = P.h, st = Math.max(1, Math.round(Math.sqrt(w * h / 1600)));
      for (let it = 0; it < 4; it++) {
        let gxx = 0, gxy = 0, gyy = 0, ex = 0, ey = 0, s = 0, n = 0;
        for (let y = 2; y < h - 2; y += st) for (let x = 2; x < w - 2; x += st) {
          const p = y * w + x; if (!Q.ok[p]) continue;
          const X = x - dx, Y = y - dy; if (X < 1 || Y < 1 || X >= w - 2 || Y >= h - 2) continue;
          const i = X | 0, j = Y | 0, q = j * w + i; if (!P.ok[q] || !P.ok[q + 1] || !P.ok[q + w] || !P.ok[q + w + 1]) continue;
          const gx = (at(P.y, w, X + 1, Y) - at(P.y, w, X - 1, Y)) / 2, gy = (at(P.y, w, X, Y + 1) - at(P.y, w, X, Y - 1)) / 2;
          const e = at(P.y, w, X, Y) - Q.y[p], wt = 1 / (1 + (e * e) / 64), ae = Math.abs(e);
          gxx += wt * gx * gx; gxy += wt * gx * gy; gyy += wt * gy * gy; ex += wt * gx * e; ey += wt * gy * e; s += ae < 40 ? ae : 40; n++;
        }
        if (n < 20) break; err = s / n;
        const r = 0.5 * n / 100 + 1; gxx += r; gyy += r;
        const det = gxx * gyy - gxy * gxy; if (det < 1e-3) break;
        const ux = clamp((gyy * ex - gxy * ey) / det, -2, 2), uy = clamp((gxx * ey - gxy * ex) / det, -2, 2);
        dx += ux; dy += uy; if (ux * ux + uy * uy < 4e-4) break;
      }
      if (l) { dx *= 2; dy *= 2; }
    }
    if (Math.abs(dx) < 0.06) dx = 0; if (Math.abs(dy) < 0.06) dy = 0;
    return { dx, dy, cut: err > 21 };
  }

  // ---------- marks ----------
  // mark: {shape:'box'|'brush', x,y,w,h (0..1), strokes:[{r,pts:[x,y,...]}], from, to, tight, mask}
  function rasterise(marks, crop, W, H) {
    const c = new OffscreenCanvas(crop.w, crop.h), g = c.getContext('2d', { willReadFrequently: true });
    const o = new Uint8Array(crop.w * crop.h);
    for (const m of marks) {
      if (m.tight && m.mask) { // lettering found inside the mark, stored at full picture scale
        const M = m.mask;
        for (let y = 0; y < M.h; y++) for (let x = 0; x < M.w; x++) if (M.d[y * M.w + x]) {
          const X = x + M.x - crop.x, Y = y + M.y - crop.y; if (X >= 0 && Y >= 0 && X < crop.w && Y < crop.h) o[Y * crop.w + X] = 1;
        }
        continue;
      }
      g.clearRect(0, 0, crop.w, crop.h); g.fillStyle = g.strokeStyle = '#fff'; drawMark(g, m, W, H, -crop.x, -crop.y);
      const d = g.getImageData(0, 0, crop.w, crop.h).data; for (let i = 0; i < o.length; i++) if (d[4 * i + 3] > 40) o[i] = 1;
    }
    return o;
  }
  function drawMark(g, m, W, H, ox = 0, oy = 0) {
    if (m.shape === 'box') { const x = Math.floor(m.x * W), y = Math.floor(m.y * H); g.fillRect(x + ox, y + oy, Math.ceil((m.x + m.w) * W) - x, Math.ceil((m.y + m.h) * H) - y); return; }
    g.lineCap = g.lineJoin = 'round';
    for (const s of m.strokes) {
      g.lineWidth = Math.max(2, s.r * 2 * W); g.beginPath(); g.moveTo(s.pts[0] * W + ox, s.pts[1] * H + oy);
      for (let i = 2; i < s.pts.length; i += 2) g.lineTo(s.pts[i] * W + ox, s.pts[i + 1] * H + oy);
      if (s.pts.length === 2) g.lineTo(s.pts[0] * W + ox + 0.01, s.pts[1] * H + oy); g.stroke();
    }
  }
  function pixelBox(m, W, H, pad = 0) {
    const x = clamp(Math.floor(m.x * W) - pad, 0, W - 1), y = clamp(Math.floor(m.y * H) - pad, 0, H - 1);
    return { x, y, w: clamp(Math.ceil((m.x + m.w) * W) + pad, x + 1, W) - x, h: clamp(Math.ceil((m.y + m.h) * H) + pad, y + 1, H) - y };
  }
  const isOn = (m, t) => t >= m.from - 1e-3 && t <= m.to + 1e-3;

  // Find only the lettering / logo inside a mark: whatever stays put and differs from its surroundings.
  async function findShape(sink, m, W, H) {
    const pad = 6, b = pixelBox(m, W, H, pad), n = b.w * b.h, N = 15, c = new OffscreenCanvas(b.w, b.h), g = c.getContext('2d', { willReadFrequently: true });
    const inside = rasterise([{ ...m, tight: false }], b, W, H), shots = [], times = [];
    for (let i = 0; i < N; i++) times.push(m.from + (m.to - m.from) * (i + 0.5) / N);
    for await (const s of sink.samplesAtTimestamps(times)) { if (!s) continue; s.draw(g, b.x, b.y, b.w, b.h, 0, 0, b.w, b.h); s.close(); shots.push(g.getImageData(0, 0, b.w, b.h).data); }
    if (!shots.length) return null;
    const med = new Float32Array(n * 3), v = new Array(shots.length);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { for (let s = 0; s < v.length; s++) v[s] = shots[s][4 * i + k]; v.sort((a, b) => a - b); med[3 * i + k] = v[v.length >> 1]; }
    const back = med.slice(); smoothFill(back, inside, b.w, b.h);
    let tot = 0; for (let i = 0; i < n; i++) tot += inside[i];
    const finish = (d, lo, hi) => {
      const all = []; for (let i = 0; i < n; i++) if (inside[i]) all.push(d[i]);
      all.sort((a, b) => a - b); const thr = Math.max(7, all[(all.length * 0.98) | 0] * lo);
      const hit = new Uint8Array(n); for (let i = 0; i < n; i++) if (inside[i] && d[i] > thr) hit[i] = 1;
      for (let y = 1; y < b.h - 1; y++) for (let x = 1; x < b.w - 1; x++) { const p = y * b.w + x; if (hit[p] && hit[p - 1] + hit[p + 1] + hit[p - b.w] + hit[p + b.w] === 0) hit[p] = 0; } // specks
      const g = Math.max(3, Math.round(Math.min(W, H) / 200)), o = dilate(hit, b.w, b.h, g + 3); let c = 0; // grow, then pull back a little: closes pinholes
      for (let i = 0; i < n; i++) o[i] ^= 1; const back = dilate(o, b.w, b.h, 3); for (let i = 0; i < n; i++) o[i] = back[i] ^ 1;
      for (let i = 0; i < n; i++) { o[i] &= inside[i]; c += o[i]; }
      return c > tot * 0.01 && c < tot * hi ? o : null;
    };
    // First try: anything unlike the picture around the mark.
    const d = new Float32Array(n);
    for (let i = 0; i < n; i++) d[i] = Math.max(Math.abs(med[3 * i] - back[3 * i]), Math.abs(med[3 * i + 1] - back[3 * i + 1]), Math.abs(med[3 * i + 2] - back[3 * i + 2]));
    let hit = finish(d, 0.2, 0.45);
    if (!hit) { // busy, still background: look for thin strokes that are lighter (or darker) than what is beside them
      const y = new Float32Array(n), r = clamp(Math.round((b.h - 2 * pad) * 0.09), 3, 16); for (let i = 0; i < n; i++) y[i] = 0.299 * med[3 * i] + 0.587 * med[3 * i + 1] + 0.114 * med[3 * i + 2];
      const best = (a, sg) => { const t = new Float32Array(n), o = new Float32Array(n); // sliding max (sg=1) or min (sg=-1)
        for (let j = 0; j < b.h; j++) for (let i = 0; i < b.w; i++) { let v = -1e9; for (let k = Math.max(0, i - r); k <= Math.min(b.w - 1, i + r); k++) v = Math.max(v, sg * a[j * b.w + k]); t[j * b.w + i] = v; }
        for (let j = 0; j < b.h; j++) for (let i = 0; i < b.w; i++) { let v = -1e9; for (let k = Math.max(0, j - r); k <= Math.min(b.h - 1, j + r); k++) v = Math.max(v, t[k * b.w + i]); o[j * b.w + i] = sg * v; } return o; };
      const open = best(best(y, -1), 1), close = best(best(y, 1), -1), li = y.map((v, i) => v - open[i]), dk = y.map((v, i) => close[i] - v);
      const sum = a => a.reduce((s, v, i) => s + (inside[i] ? Math.max(0, v - 10) : 0), 0), sl = sum(li), sd = sum(dk);
      hit = finish(sl > 1.6 * sd ? li : sd > 1.6 * sl ? dk : li.map((v, i) => Math.max(v, dk[i])), 0.3, 0.75);
    }
    if (!hit) return null; // nothing clear to trace: hide the whole mark
    return { ...b, d: hit };
  }

  // Hidden pixels as runs [start, end) along rows, and for each pixel where the present state (usable or not) ends.
  function toRuns(list) { const r = []; for (let k = 0; k < list.length;) { let e = k + 1; while (e < list.length && list[e] === list[e - 1] + 1) e++; r.push(list[k], list[e - 1] + 1); k = e; } return Int32Array.from(r); }
  function jumps(ok, w, h) { const j = new Int32Array(w * h); for (let y = 0; y < h; y++) { let e = y * w + w; for (let p = e - 1; p >= y * w; p--) { if (p + 1 < y * w + w && ok[p] !== ok[p + 1]) e = p + 1; j[p] = e; } } return j; }

  // ---------- main worker ----------
  class Cleaner {
    constructor(sink, marks, W, H, opt = {}) {
      this.sink = sink; this.W = W; this.H = H; this.opt = { fill: 'auto', only: null, share: 1, fps: 30, ...opt }; const only = this.opt.only;
      const pad = Math.round(clamp(Math.max(W, H) * 0.045, 28, 90));
      this.areas = marks.filter((m, i) => !only || only.includes(i)).map(m => { const crop = pixelBox(m, W, H, pad), box = pixelBox(m, W, H, 4); return { m, crop, box, near: marks.filter(o => { const b = pixelBox(o, W, H); return b.x < crop.x + crop.w && b.x + b.w > crop.x && b.y < crop.y + crop.h && b.y + b.h > crop.y; }), masks: new Map(), plate: null, last: [0, 0] }; });
      const bytes = this.areas.reduce((s, a) => s + a.crop.w * a.crop.h * 4, 0);
      this.N = clamp(Math.floor(480e6 / this.opt.share / bytes / 2), 6, 60); // frames kept on each side
      this.buf = []; this.done = false; this.it = null;
      const cw = Math.max(...this.areas.map(a => a.crop.w)), ch = Math.max(...this.areas.map(a => a.crop.h));
      this.rc = new OffscreenCanvas(cw, ch).getContext('2d', { willReadFrequently: true });
    }
    // Visible-pixel map for an area at a time (shared between frames with the same marks on).
    mask(a, t) {
      let key = ''; const on = a.near.filter(m => { const y = isOn(m, t); key += y ? 1 : 0; return y; });
      let k = a.masks.get(key);
      if (!k) {
        const { w, h } = a.crop, n = w * h, hide = dilate(rasterise(on, a.crop, this.W, this.H), w, h, 1), ok = new Uint8Array(n), ok4 = new Uint8Array(n), soft = dilate(hide, w, h, 1);
        for (let i = 0; i < n; i++) ok[i] = soft[i] ? 0 : 1;
        for (let y = 1; y < h - 2; y++) for (let x = 1; x < w - 2; x++) { const q = y * w + x; ok4[q] = ok[q] & ok[q + 1] & ok[q + w] & ok[q + w + 1]; }
        const list = [], ring = [];
        for (let i = 0; i < n; i++) { if (hide[i]) list.push(i); }
        // Check points: visible pixels, mostly close to the mark.
        const near = dilate(hide, w, h, 14), all = []; for (let i = 0; i < n; i++) if (ok[i] && near[i]) all.push(i);
        for (let i = 0, st = Math.max(1, all.length / 900); i < all.length; i += st) ring.push(all[i | 0]);
        a.masks.set(key, k = { hide, ok, ok4, list: Int32Array.from(list), runs: toRuns(list), jump: jumps(ok4, w, h), ring: Int32Array.from(ring), key });
      }
      return k;
    }
    async grab(s, crop) { // the crop's pixels; straight from the decoded frame where the browser gives the same colours that way
      const { x, y, w, h } = crop, g = this.rc, draw = () => { s.draw(g, x, y, w, h, 0, 0, w, h); return g.getImageData(0, 0, w, h).data; };
      if (this.direct === false || s.rotation || s.flip || s.displayWidth !== s.visibleRect.width || s.displayHeight !== s.visibleRect.height) return draw();
      let f; try {
        f = s.toVideoFrame(); const px = new Uint8ClampedArray(w * h * 4), v = f.visibleRect; await f.copyTo(px, { rect: { x: x + v.x, y: y + v.y, width: w, height: h }, format: 'RGBA' });
        if (this.direct === undefined) { const c = draw(); let e = 0, n = 0; for (let i = 0; i < px.length; i += 4 * 37) { e += Math.abs(px[i] - c[i]) + Math.abs(px[i + 1] - c[i + 1]) + Math.abs(px[i + 2] - c[i + 2]); n += 3; } this.direct = e / n < 0.8; if (!this.direct) return c; }
        return px;
      } catch { this.direct = false; return draw(); } finally { f?.close(); }
    }
    async read(s) {
      const f = { t: s.timestamp, a: [] }, last = this.buf[this.buf.length - 1];
      for (const [i, a] of this.areas.entries()) {
        const { w, h } = a.crop, px = await this.grab(s, a.crop, i), M = this.mask(a, f.t), y0 = { y: luma(px, w * h), ok: M.ok, w, h }, y1 = half(y0.y, M.ok, w, h), y2 = half(y1.y, y1.ok, y1.w, y1.h);
        const e = { px, M, X: 0, Y: 0, shot: 0 }, pyr = [y0, y1, y2];
        if (last) {
          const L = last.a[i], d = motion(a.pyr, pyr, a.last); a.last = d.cut ? [0, 0] : [d.dx, d.dy];
          e.shot = L.shot + (d.cut ? 1 : 0); e.X = d.cut ? 0 : L.X + d.dx; e.Y = d.cut ? 0 : L.Y + d.dy;
        }
        a.pyr = pyr; f.a.push(e);
      }
      return f;
    }
    // Make sure the buffer reaches N frames past time t.
    async ahead(t) {
      const last = this.buf[this.buf.length - 1];
      if (!this.it || (last && last.t < t - 3)) { // start, or jump over a stretch with nothing to clean
        await this.it?.return?.(); this.buf = []; this.done = false; for (const a of this.areas) { a.pyr = a.plate = null; a.last = [0, 0]; }
        this.it = this.sink.samples(Math.max(0, t - Math.min(2.5, this.N / this.opt.fps)));
      }
      for (;;) {
        let after = 0; for (let i = this.buf.length - 1; i >= 0 && this.buf[i].t > t + 1e-4; i--) after++;
        if (after >= this.N || this.done) break;
        const r = await this.it.next(); if (r.done) { this.done = true; break; }
        this.buf.push(await this.read(r.value)); r.value.close();
      }
      let i = this.buf.findIndex(f => f.t >= t - 1e-4); if (i < 0) i = this.buf.length - 1;
      if (i > this.N) { this.buf.splice(0, i - this.N); i = this.N; }
      return i;
    }
    // Does frame S, shifted by (ox, oy), agree with what is visible around the mark? Returns its colour offset, or null.
    agrees(E, S, w, h, ox, oy) {
      const A = E.px, B = S.px, ok = S.M.ok, ring = E.M.ring, rx = Math.round(ox), ry = Math.round(oy), fx = ox - Math.floor(ox), fy = oy - Math.floor(oy), W4 = 4 * w; let n = 0, good = 0, r = 0, g = 0, b = 0;
      const ix = Math.floor(ox), iy = Math.floor(oy), k00 = (1 - fx) * (1 - fy), k10 = fx * (1 - fy), k01 = (1 - fx) * fy, k11 = fx * fy;
      for (let k = 0; k < ring.length; k++) {
        const p = ring[k], x = p % w, y = (p / w) | 0, X = x + ix, Y = y + iy; if (X < 0 || Y < 0 || X >= w - 1 || Y >= h - 1 || !ok[(y + ry) * w + x + rx]) continue;
        const q = 4 * (Y * w + X), a = 4 * p, dr = A[a] - (B[q] * k00 + B[q + 4] * k10 + B[q + W4] * k01 + B[q + W4 + 4] * k11), dg = A[a + 1] - (B[q + 1] * k00 + B[q + 5] * k10 + B[q + W4 + 1] * k01 + B[q + W4 + 5] * k11), db = A[a + 2] - (B[q + 2] * k00 + B[q + 6] * k10 + B[q + W4 + 2] * k01 + B[q + W4 + 6] * k11);
        n++; if (Math.abs(0.3 * dr + 0.59 * dg + 0.11 * db) < 11) { good++; r += dr; g += dg; b += db; }
      }
      return n < 25 || good < n * 0.6 ? null : [r / good, g / good, b / good];
    }
    fillArea(ai, i) {
      const a = this.areas[ai], { w, h } = a.crop, E = this.buf[i].a[ai], M = E.M, n = w * h, px = new Uint8ClampedArray(E.px);
      const get = [], tried = []; let left = M.runs, L = M.list.length;
      // Pass 1: real background from neighbouring frames, nearest first.
      const step = Math.max(1.5, Math.min(w, h) / 45);
      for (let k = 1; k <= this.N && L; k++) for (const j of [i - k, i + k]) {
        if (!L) break; const F = this.buf[j]; if (!F) continue; const S = F.a[ai]; if (S.shot !== E.shot) continue;
        const ox = S.X - E.X, oy = S.Y - E.Y; if (S.M === M && Math.abs(ox) < 1 && Math.abs(oy) < 1) continue;
        if (Math.abs(ox) >= w || Math.abs(oy) >= h || tried.some(t => t[2] === S.M && Math.abs(t[0] - ox) < step && Math.abs(t[1] - oy) < step)) continue; // nearly the same view as one already used
        tried.push([ox, oy, S.M]);
        const ix = Math.floor(ox + 0.04), iy = Math.floor(oy + 0.04), fx = Math.max(0, ox - ix), fy = Math.max(0, oy - iy), ok4 = S.M.ok4, jump = S.M.jump, d = iy * w + ix, rest = []; let c = 0; get.length = 0;
        const later = (a, b) => { if (b <= a) return; if (rest.length && rest[rest.length - 1] === a && a % w) rest[rest.length - 1] = b; else rest.push(a, b); };
        for (let k = 0; k < left.length; k += 2) { // cut each hidden run into parts this frame can show and parts it can't
          let p = left[k]; const e = left[k + 1], row = p - p % w, y = row / w + iy, lo = y > 0 && y < h - 2 ? row + Math.max(0, 1 - ix) : e, hi = Math.min(e, row + Math.min(w, w - 2 - ix));
          if (p < lo) { const m = Math.min(e, lo); later(p, m); p = m; }
          while (p < hi) { const q = p + d, m = Math.min(hi, jump[q] - d); if (ok4[q]) { get.push(p, m); c += m - p; } else later(p, m); p = m; }
          later(Math.max(p, hi), e);
        }
        if (!c) continue; const add = this.agrees(E, S, w, h, ox, oy); if (!add) continue;
        L -= c; left = rest; this.copy(px, S.px, get, d, fx, fy, w, add);
      }
      const total = M.list.length, borrowed = total - L;
      if (L) { let l = M.list; if (borrowed) { l = new Int32Array(L); let k = 0; for (let r = 0; r < left.length; r += 2) for (let p = left[r]; p < left[r + 1]; p++) l[k++] = p; } this.paintRest(a, ai, i, E, px, l, borrowed); }
      const b = a.box, out = new ImageData(b.w, b.h), o = new Uint32Array(out.data.buffer), all = new Uint32Array(px.buffer), dx = b.x - a.crop.x, dy = b.y - a.crop.y;
      for (let y = 0; y < b.h; y++) o.set(all.subarray((y + dy) * w + dx, (y + dy) * w + dx + b.w), y * b.w);
      return { img: out, x: b.x, y: b.y, borrowed, total };
    }
    // Copy pixels from a shifted picture. In-between positions use a sharp (Catmull-Rom) filter, so nothing goes soft.
    copy(px, sp, runs, d, fx, fy, w, add) {
      const W4 = 4 * w, D = 4 * d, [r, g, b] = add, still = fx < 0.08 && fy < 0.08;
      const cr = t => [((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1, ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t], [x0, x1, x2, x3] = cr(fx), [y0, y1, y2, y3] = cr(fy), max = sp.length - 16, A = new Float32Array(4 * w + 32);
      for (let k = 0; k < runs.length; k += 2) {
        const p = 4 * runs[k], len = 4 * (runs[k + 1] - runs[k]), q = p + D, q0 = q - W4, q2 = q + W4, q3 = q2 + W4;
        if (still || q0 < 4 || q3 + len > max) { for (let i = 0; i < len; i += 4) { px[p + i] = sp[q + i] + r; px[p + i + 1] = sp[q + i + 1] + g; px[p + i + 2] = sp[q + i + 2] + b; } continue; }
        for (let i = -4; i < len + 8; i++) A[i + 4] = y0 * sp[q0 + i] + y1 * sp[q + i] + y2 * sp[q2 + i] + y3 * sp[q3 + i];
        for (let i = 0; i < len; i += 4) {
          px[p + i] = x0 * A[i] + x1 * A[i + 4] + x2 * A[i + 8] + x3 * A[i + 12] + r;
          px[p + i + 1] = x0 * A[i + 1] + x1 * A[i + 5] + x2 * A[i + 9] + x3 * A[i + 13] + g;
          px[p + i + 2] = x0 * A[i + 2] + x1 * A[i + 6] + x2 * A[i + 10] + x3 * A[i + 14] + b;
        }
      }
    }
    // Pass 2: what no nearby frame shows. A finished picture of the background (the "plate") is painted once and then
    // moves with the camera, so the fill stays steady. Its colours are levelled to the live picture around the hole.
    paintRest(a, ai, i, E, px, left, borrowed) {
      const { w, h } = a.crop, n = w * h, G = Math.max(1, Math.round(Math.sqrt(n / 8000))), gw = Math.ceil(w / G), gh = Math.ceil(h / G), hole = new Uint8Array(n); for (let k = 0; k < left.length; k++) hole[left[k]] = 1;
      let P = null;
      if (this.opt.fill !== 'smooth' && left.length > 40) {
        P = a.plate; const fits = () => { const ox = Math.round(P.X - E.X), oy = Math.round(P.Y - E.Y); for (let k = 0; k < left.length; k += 5) { const x = left[k] % w + ox, y = ((left[k] / w) | 0) + oy; if (x < 3 || y < 3 || x > w - 4 || y > h - 4) return false; } return true; };
        if (!P || P.shot !== E.shot || !fits()) P = a.plate = this.makePlate(a, ai, i, E, px, hole, P && P.shot === E.shot ? P : null);
      }
      // Compare plate and live picture along the rim of the hole.
      const diff = new Float32Array(gw * gh * 3), col = new Float32Array(gw * gh * 3), miss = new Float32Array(gw * gh * 3), cnt = new Uint16Array(gw * gh), ox = P ? Math.round(P.X - E.X) : 0, oy = P ? Math.round(P.Y - E.Y) : 0; let big = !P;
      const rim = p => {
        if (hole[p]) return; hole[p] = 2; const x = p % w, y = (p / w) | 0, c = ((y / G) | 0) * gw + ((x / G) | 0); let m = 0;
        if (P) { const X = x + ox, Y = y + oy; if (X < 0 || Y < 0 || X >= w || Y >= h) return; const q = 4 * (Y * w + X); for (let v = 0; v < 3; v++) { const d = px[4 * p + v] - P.px[q + v]; diff[3 * c + v] += d < -40 ? -40 : d > 40 ? 40 : d; if (d > m) m = d; else if (-d > m) m = -d; } }
        miss[3 * c] += m; for (let v = 0; v < 3; v++) col[3 * c + v] += px[4 * p + v]; cnt[c]++;
      };
      for (let k = 0; k < left.length; k++) { const p = left[k], x = p % w; if (x > 1) { if (hole[p - 1] !== 1) { rim(p - 1); rim(p - 2); } } if (x < w - 2) { if (hole[p + 1] !== 1) { rim(p + 1); rim(p + 2); } } if (p >= 2 * w && hole[p - w] !== 1) { rim(p - w); rim(p - 2 * w); } if (p < n - 2 * w && hole[p + w] !== 1) { rim(p + w); rim(p + 2 * w); } }
      const gap = new Uint8Array(gw * gh); for (let c = 0; c < cnt.length; c++) if (cnt[c]) { for (let v = 0; v < 3; v++) { diff[3 * c + v] /= cnt[c]; col[3 * c + v] /= cnt[c]; } miss[3 * c] /= cnt[c]; if (miss[3 * c] > 14) big = true; } else gap[c] = 2;
      for (let k = 0; k < left.length; k++) { const p = left[k], x = p % w, c = (((p / w) | 0) / G | 0) * gw + ((x / G) | 0); if (gap[c] === 2) gap[c] = 1; }
      if (P) smoothFill(diff, gap, gw, gh, 6); if (big) { smoothFill(col, gap, gw, gh, 6); smoothFill(miss, gap, gw, gh, 6); }
      // Walk along each row; inside a cell the levels change in a straight line, so only small steps are added per pixel.
      const lv = (A, c, r, d, ax, ay, v) => (A[c + v] * (1 - ax) + A[c + r + v] * ax) * (1 - ay) + (A[c + d + v] * (1 - ax) + A[c + d + r + v] * ax) * ay, val = new Float64Array(7), inc = new Float64Array(7), pp = P && P.px, shift = oy * w + ox;
      for (let k = 0; k < left.length;) {
        const p0 = left[k], x = p0 % w, y = (p0 / w) | 0, gx = clamp((x + 0.5) / G - 0.5, 0, gw - 1), gy = clamp((y + 0.5) / G - 0.5, 0, gh - 1), x0 = gx | 0, y0 = gy | 0, ay = gy - y0, c = 3 * (y0 * gw + x0), r = x0 < gw - 1 ? 3 : 0, d = y0 < gh - 1 ? 3 * gw : 0;
        const end = p0 + Math.max(1, Math.min(w - x, Math.ceil((x0 + 1.5) * G - 0.5) - x)); let ax = gx - x0;
        const f0 = big && P ? Math.max(miss[c], miss[c + r], miss[c + d], miss[c + d + r]) > 14 : !P;
        for (let v = 0; v < 3; v++) { const s0 = lv(diff, c, r, d, 0, ay, v); inc[v] = (lv(diff, c, r, d, 1, ay, v) - s0) / G; val[v] = s0 + inc[v] * G * ax; }
        if (f0) { for (let v = 0; v < 3; v++) { const s0 = lv(col, c, r, d, 0, ay, v); inc[3 + v] = (lv(col, c, r, d, 1, ay, v) - s0) / G; val[3 + v] = s0 + inc[3 + v] * G * ax; } const s0 = lv(miss, c, r, d, 0, ay, 0); inc[6] = (lv(miss, c, r, d, 1, ay, 0) - s0) / G; val[6] = s0 + inc[6] * G * ax; }
        let p = p0;
        do {
          p = left[k]; const s = p - p0, o = 4 * p, q = 4 * (p + shift);
          if (!f0) { px[o] = pp[q] + val[0] + inc[0] * s; px[o + 1] = pp[q + 1] + val[1] + inc[1] * s; px[o + 2] = pp[q + 2] + val[2] + inc[2] * s; }
          else { const f = P ? clamp((val[6] + inc[6] * s - 14) / 18, 0, 1) : 1; for (let v = 0; v < 3; v++) px[o + v] = (P ? (pp[q + v] + val[v] + inc[v] * s) * (1 - f) : 0) + (val[3 + v] + inc[3 + v] * s) * f; }
          k++;
        } while (k < left.length && left[k] === p + 1 && left[k] < end);
      }
    }
    makePlate(a, ai, i, E, px, hole, old) {
      const { w, h } = a.crop, n = w * h, out = new Uint8ClampedArray(px), left = hole.slice();
      // Take the middle value over several frames, so people walking by don't end up in the background.
      const shots = []; for (let k = 0; k < this.buf.length && shots.length < 60; k++) { const S = this.buf[k].a[ai]; if (S.shot === E.shot && Math.abs(S.X - E.X) < 24 && Math.abs(S.Y - E.Y) < 24) shots.push(S); }
      if (shots.length >= 5) {
        const use = []; for (let k = 0; k < 9; k++) use.push(shots[Math.round(k * (shots.length - 1) / 8)]); const v = new Int32Array(9), D = use.map(S => [Math.round(S.X - E.X), Math.round(S.Y - E.Y)]);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const p = y * w + x; if (!E.M.ok[p]) continue;
          for (let c = 0; c < 3; c++) { let m = 0; for (let k = 0; k < 9; k++) { const X = x + D[k][0], Y = y + D[k][1]; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const q = Y * w + X; if (!use[k].M.ok[q]) continue; const z = use[k].px[4 * q + c]; let j = m++; while (j > 0 && v[j - 1] > z) { v[j] = v[j - 1]; j--; } v[j] = z; } if (m > 2) out[4 * p + c] = v[m >> 1]; }
        }
      }
      if (old) { const ox = Math.round(old.X - E.X), oy = Math.round(old.Y - E.Y); for (let p = 0; p < n; p++) if (left[p]) { const X = p % w + ox, Y = ((p / w) | 0) + oy; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const q = 4 * (Y * w + X); out[4 * p] = old.px[q]; out[4 * p + 1] = old.px[q + 1]; out[4 * p + 2] = old.px[q + 2]; left[p] = 0; } }
      let any = 0; for (let p = 0; p < n; p++) any += left[p];
      if (any) {
        const rgb = new Float32Array(3 * n); for (let p = 0; p < n; p++) for (let c = 0; c < 3; c++) rgb[3 * p + c] = out[4 * p + c];
        const nn = textureMap(rgb, left, w, h);
        if (nn) { // copy the chosen spots, levelled so that no seam shows
          const diff = new Float32Array(3 * n), gap = new Uint8Array(n).fill(1), edge = dilate(left, w, h, 1);
          for (let p = 0; p < n; p++) if (edge[p] && !left[p] && nn[p] >= 0) { gap[p] = 0; for (let c = 0; c < 3; c++) diff[3 * p + c] = clamp(rgb[3 * p + c] - rgb[3 * nn[p] + c], -40, 40); }
          smoothFill(diff, gap, w, h); for (let p = 0; p < n; p++) if (left[p]) for (let c = 0; c < 3; c++) out[4 * p + c] = nn[p] >= 0 ? rgb[3 * nn[p] + c] + diff[3 * p + c] : rgb[3 * p + c];
        } else { smoothFill(rgb, left, w, h); for (let p = 0; p < n; p++) if (left[p]) for (let c = 0; c < 3; c++) out[4 * p + c] = rgb[3 * p + c]; }
      }
      return { px: out, X: E.X, Y: E.Y, shot: E.shot };
    }
    // Patches (picture pieces with their place) that clean the frame at time t.
    async patches(t) {
      const live = this.areas.map((a, i) => isOn(a.m, t) ? i : -1).filter(i => i >= 0); if (!live.length) return [];
      const i = await this.ahead(t); return live.map(ai => this.fillArea(ai, i));
    }
    async close() { try { await this.it?.return?.(); } catch { } this.buf = []; }
  }

  async function open(file) {
    const M = Mediabunny, input = new M.Input({ source: new M.BlobSource(file), formats: M.ALL_FORMATS });
    const track = await input.getPrimaryVideoTrack(); if (!track) throw new Error('no-video');
    if (!(await track.canDecode())) throw new Error('codec');
    // Small videos with no colour label are shown by browsers as standard-definition colour; decode them the same way, or reds shift.
    const conf = await track.getDecoderConfig();
    if (conf && !conf.colorSpace?.matrix && Math.min(track.displayWidth, track.displayHeight) < 720) {
      const get = track.getDecoderConfig.bind(track), sd = { primaries: 'smpte170m', transfer: 'smpte170m', matrix: 'smpte170m', fullRange: false };
      track.getDecoderConfig = async (...a) => { const c = await get(...a); return c && { ...c, colorSpace: sd }; };
    }
    return { file, input, track, sink: new M.VideoSampleSink(track), W: track.displayWidth, H: track.displayHeight, duration: await input.computeDuration() };
  }

  // One cleaned frame, for the preview.
  async function frame(src, marks, t, opt) {
    const s = await src.sink.getSample(t); if (!s) return null;
    const c = new Cleaner(src.sink, marks, src.W, src.H, { ...opt }); c.N = Math.min(c.N, 40);
    const canvas = new OffscreenCanvas(src.W, src.H), g = canvas.getContext('2d'); s.draw(g, 0, 0, src.W, src.H); const at = s.timestamp; s.close();
    for (const p of await c.patches(at)) g.putImageData(p.img, p.x, p.y); await c.close(); return { canvas };
  }

  // ---------- background workers: each takes some of the marks, so they are cleaned side by side ----------
  // The page decodes the video and hands each worker only the pixels around its marks; the worker sends back cleaned patches.
  const LEAD = 2.6; // seconds of video a mark may borrow from on either side
  function spawn() {
    return new Promise(done => {
      let w; const end = ok => { clearTimeout(stop); if (!ok) w?.terminate(); done(ok ? w : null); }, stop = setTimeout(end, 4000);
      try { const u = URL.createObjectURL(new Blob([`(${makeEngine})().serve();`], { type: 'text/javascript' })); w = new Worker(u); w.onerror = () => end(false); w.onmessage = e => { URL.revokeObjectURL(u); w.onerror = null; end(e.data === 'ready'); }; } catch { end(false); }
    });
  }
  function serve() { // runs inside a worker
    let c = null, mine = [], over = false, credit = 0, wake = null; const inbox = [], times = [];
    const wait = () => new Promise(r => { wake = r; }), sink = { async *samples(from) { for (;;) { while (!inbox.length) { if (over) return; await wait(); } const f = inbox.shift(); seen(f); if (f.timestamp >= from - 1e-3) yield f; } } };
    const seen = f => { if (!f.seen) { f.seen = true; postMessage({ pulled: 1 }); } };
    const work = async () => {
      try {
        for (;;) {
          while (!times.length) { if (over) return; await wait(); }
          const t = times.shift(); if (!mine.some(m => isOn(m, t))) { // nothing to clean yet: keep the last few seconds in hand, and ask for more
            for (const f of inbox) if (f.timestamp <= t + 1e-3) seen(f); while (inbox.length && inbox[0].timestamp < t - LEAD) inbox.shift(); continue;
          }
          while (credit < 1) await wait(); credit--;
          const p = await c.patches(t); postMessage({ t, p }, p.map(x => x.img.data.buffer));
        }
      } catch (x) { postMessage({ error: String(x?.message || x) }); }
    };
    onmessage = e => {
      const d = e.data;
      if (d.start) { const { marks, W, H, opt } = d.start; mine = marks.filter((m, i) => opt.only.includes(i)); c = new Cleaner(sink, marks, W, H, opt); c.grab = async (s, crop, i) => s.crops[i]; work(); }
      if (d.frame) { inbox.push({ ...d.frame, close() { } }); times.push(d.frame.timestamp); } if (d.over) over = true; if (d.more) credit += d.more;
      wake?.(); wake = null;
    };
    postMessage('ready');
  }
  async function crew(src, marks, opt) { // returns {patches(t), close()}
    let solo = null; const alone = () => solo ||= new Cleaner(src.sink, marks, src.W, src.H, opt), want = Math.min(marks.length, Math.max(1, (navigator.hardwareConcurrency || 4) - 1), 6), ws = want ? await Promise.all(Array.from({ length: want }, spawn)) : [];
    if (!want || ws.some(w => !w)) { ws.forEach(w => w?.terminate()); return { workers: 0, patches: t => alone().patches(t), close: () => solo?.close() }; }
    // Biggest marks first, each to the least busy worker.
    const load = ws.map(() => 0), jobs = ws.map(() => []); marks.map((m, i) => [m.w * m.h * (m.to - m.from), i]).sort((a, b) => b[0] - a[0]).forEach(([s, i]) => { const k = load.indexOf(Math.min(...load)); load[k] += s; jobs[k].push(i); });
    let shut = false, quit = false; const crews = ws.map((w, k) => {
      const o = { ...opt, only: jobs[k], share: ws.length }, L = { q: [], wake: null, unread: 0, ready: null, error: null, mine: marks.filter((m, i) => jobs[k].includes(i)), eye: new Cleaner(src.sink, marks, src.W, src.H, o), w };
      w.onmessage = e => { if (e.data.pulled) { L.unread--; L.ready?.(); L.ready = null; return; } if (e.data.error) L.error = e.data.error; else L.q.push(e.data); L.wake?.(); L.wake = null; }; w.onerror = e => { L.error = e.message || 'worker'; L.wake?.(); };
      w.postMessage({ start: { marks, W: src.W, H: src.H, opt: o } }); w.postMessage({ more: 8 }); return L;
    });
    // One pass over the video feeds every worker; it pauses while any of them has enough waiting.
    (async () => {
      const from = Math.min(...marks.map(m => m.from)) - LEAD, to = Math.max(...marks.map(m => m.to)) + LEAD;
      for await (const s of src.sink.samples(Math.max(0, from), to)) {
        try {
          if (shut) return; const t = s.timestamp;
          for (const L of crews) {
            if (L.error || !L.mine.some(m => t > m.from - LEAD && t < m.to + LEAD)) continue; while (L.unread > 5 && !shut && !L.error) await new Promise(r => { L.ready = r; }); if (shut) return;
            const crops = []; for (const [i, a] of L.eye.areas.entries()) crops.push(await L.eye.grab(s, a.crop, i)); L.unread++; L.w.postMessage({ frame: { timestamp: t, crops } }, crops.map(c => c.buffer));
          }
        } finally { s.close(); }
      }
      crews.forEach(L => L.w.postMessage({ over: true }));
    })().catch(e => crews.forEach(L => { L.error = String(e); L.wake?.(); }));
    const next = async (L, t) => { if (!L.mine.some(m => isOn(m, t))) return []; for (;;) { while (!L.q.length) { if (shut) throw new Error('stopped'); if (L.error) throw new Error(L.error); await new Promise(r => { L.wake = r; }); } const m = L.q[0]; if (m.t > t + 1e-3) return []; L.q.shift(); L.w.postMessage({ more: 1 }); if (m.t > t - 1e-3) return m.p; } };
    const close = () => { shut = true; crews.forEach(L => { L.w.terminate(); L.ready?.(); L.wake?.(); }); };
    return { workers: ws.length, close: () => { quit = true; close(); solo?.close(); }, patches: async t => { if (solo) return solo.patches(t); try { return (await Promise.all(crews.map(L => next(L, t)))).flat(); } catch (e) { if (quit) throw e; console.warn('Workers stopped; carrying on without them.', e); close(); return alone().patches(t); } } };
  }

  async function exportVideo(src, marks, opt, onProgress) {
    const M = Mediabunny, { track, W, H } = src, w = W & ~1, h = H & ~1;
    const stats = await track.computePacketStats(200), fps = stats.averagePacketRate || 30;
    const eff = { avc: 1, hevc: 1.7, vp9: 1.6, av1: 2, vp8: 1 }[track.codec] || 1;
    const bitrate = Math.round(clamp(stats.averageBitrate * 2 * eff, w * h * Math.max(fps, 24) * 0.14, w * h * Math.max(fps, 24) * 0.4 + 3e6));
    const codec = await M.getFirstEncodableVideoCodec(['avc', 'hevc', 'vp9', 'av1', 'vp8'], { width: w, height: h, quality: new M.Quality({ bitrate }) }).catch(() => null) || 'avc';
    const mp4 = codec !== 'vp8', target = new M.BufferTarget();
    const output = new M.Output({ format: mp4 ? new M.Mp4OutputFormat({ fastStart: 'in-memory' }) : new M.WebMOutputFormat(), target });
    const c = await crew(src, marks, { ...opt, fps }), cv = new OffscreenCanvas(W, H), cx = cv.getContext('2d', { alpha: false });
    const conv = await M.Conversion.init({
      input: src.input, output, tracks: 'primary', showWarnings: false, trim: { start: 0 }, // keep the original clock
      video: { width: w, height: h, fit: 'fill', codec, quality: new M.Quality({ bitrate }), forceTranscode: true, allowTransformationMetadata: false, process: async s => { const p = await c.patches(s.timestamp); s.draw(cx, 0, 0, W, H); for (const x of p) cx.putImageData(x.img, x.x, x.y); return new M.VideoSample(cv, { timestamp: s.timestamp, duration: s.duration }); } }
    });
    if (!conv.isValid) throw new Error('convert');
    const lostAudio = conv.discardedTracks.some(d => d.track.type === 'audio');
    conv.onProgress = p => onProgress(p);
    return { workers: c.workers, cancel: () => { const done = conv.cancel(); c.close(); return done; }, done: conv.execute().then(() => ({ blob: new Blob([target.buffer], { type: mp4 ? 'video/mp4' : 'video/webm' }), ext: mp4 ? 'mp4' : 'webm', fps, lostAudio })).finally(() => c.close()) };
  }
  // ---------- saving in another size ----------
  // p is the short side, as in 720p; portrait videos keep their shape.
  const RATE = { 144: 0.25, 360: 0.8, 480: 1.5, 720: 3.5, 1080: 7, 1440: 14, 2160: 28 }; // Mbps at 30 frames a second
  function sizeFor(W, H, p) { const k = p / Math.min(W, H), even = v => Math.max(2, Math.round(v * k / 2) * 2); const w = even(W), h = even(H), long = Math.round(p * 16 / 18) * 2; // widescreen snaps to the standard frame, e.g. 3840 x 2160
    return Math.abs(Math.max(w, h) - long) <= 4 ? (w > h ? { w: long, h } : { w, h: long }) : { w, h }; }
  const rateFor = (p, fps) => RATE[p] * 1e6 * Math.pow(clamp(fps, 10, 120) / 30, 0.7);
  async function resize(blob, p, onProgress) {
    const M = Mediabunny, input = new M.Input({ source: new M.BlobSource(blob), formats: M.ALL_FORMATS }), track = await input.getPrimaryVideoTrack();
    const { w, h } = sizeFor(track.displayWidth, track.displayHeight, p), fps = (await track.computePacketStats(200)).averagePacketRate || 30, quality = new M.Quality({ bitrate: Math.round(rateFor(p, fps)) });
    const mp4 = blob.type !== 'video/webm', codec = await M.getFirstEncodableVideoCodec(mp4 ? ['avc', 'hevc', 'vp9', 'av1'] : ['vp8', 'vp9'], { width: w, height: h, quality });
    if (!codec) throw new Error('size');
    const target = new M.BufferTarget(), output = new M.Output({ format: mp4 ? new M.Mp4OutputFormat({ fastStart: 'in-memory' }) : new M.WebMOutputFormat(), target });
    const cv = new OffscreenCanvas(w, h), cx = cv.getContext('2d', { alpha: false }); cx.imageSmoothingQuality = 'high';
    const conv = await M.Conversion.init({
      input, output, tracks: 'primary', showWarnings: false, trim: { start: 0 },
      video: { codec, quality, forceTranscode: true, processedWidth: w, processedHeight: h, process: v => { v.draw(cx, 0, 0, w, h); return new M.VideoSample(cv, { timestamp: v.timestamp, duration: v.duration }); } }
    });
    if (!conv.isValid) throw new Error('convert');
    conv.onProgress = onProgress;
    return { cancel: () => conv.cancel(), done: conv.execute().then(() => new Blob([target.buffer], { type: blob.type })) };
  }
  return { serve, open, frame, exportVideo, resize, sizeFor, rateFor, findShape, drawMark, clamp, Cleaner };
}
const Engine = makeEngine();
