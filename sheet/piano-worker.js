/* 피아노 음 추출 작업자. 모델: Transkun 2.0 (Yujia Yan, MIT License)를 브라우저용으로 옮긴 것.
   16초 조각마다 멜 스펙트럼 → 신경망 → 음 구간 점수까지 계산해 두고, finish 때 앞 조각에서 이어받아 음을 확정 */
const SR = 44100, N = 4096, HOP = 1024, SEG = 705600, STEP = 345 * HOP, T = 691, F = 229, C = 6, P = 90, D = 256, LAST = 689;
  const PITCH = [-64, -67, ...Array.from({ length: 88 }, (_, i) => 21 + i)];
  const SIGMA = [0.2367305, 0.3076590, 0.6513311, 0.3360314, 0.2292506], CENTER = [0.3427625, 0.4463802, 0.4921024, 0.5828545, 0.7200336];
  /* ---------- 멜 스펙트럼 ---------- */
  const COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2), REV = new Uint16Array(N);
  for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = -Math.sin(2 * Math.PI * i / N); }
  for (let i = 0; i < N; i++) { let r = 0; for (let j = 0; j < 12; j++) if (i >> j & 1) r |= 1 << (11 - j); REV[i] = r; }
  function fft(re, im) {
    for (let i = 0; i < N; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let s = 2; s <= N; s <<= 1) { const h = s >> 1, k = N / s; for (let i = 0; i < N; i += s) for (let j = 0, w = 0; j < h; j++, w += k) { const a = i + j, b = a + h, c = COS[w], d = SIN[w], x = re[b] * c - im[b] * d, y = re[b] * d + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
  }
  const WIN = [Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N)), ...SIGMA.map((s, k) => Float32Array.from({ length: N }, (_, i) => Math.exp(-0.5 * ((i - N * CENTER[k]) / (s * N / 2)) ** 2)))];
  const MEL = (() => { const m = f => 2595 * Math.log10(1 + f / 700), inv = v => 700 * (10 ** (v / 2595) - 1), a = m(30), b = m(8000), p = Array.from({ length: F + 2 }, (_, i) => inv(a + (b - a) * i / (F + 1))), out = []; for (let k = 0; k < F; k++) { const w = []; for (let i = 0; i <= N / 2; i++) { const f = i * (SR / 2) / (N / 2), v = Math.max(0, Math.min((f - p[k]) / (p[k + 1] - p[k]), (p[k + 2] - f) / (p[k + 2] - p[k + 1]))); if (v > 0) w.push([i, v]); } out.push([w.length ? w[0][0] : 0, Float32Array.from(w, x => x[1])]); } return out; })();
  async function features(L, R, st) {
    const at = (x, i) => i >= 0 && i < SEG && st + i >= 0 && st + i < x.length ? x[st + i] : 0;
    // 틀(frame)마다 세는 횟수까지 원래 모델과 같게 평균·표준편차
    let s = 0, q = 0; const cnt = T * N * 2; for (let i = -N / 2; i < SEG + N; i++) { const lo = Math.max(0, Math.ceil((i + N / 2 - N + 1) / HOP)), hi = Math.min(T - 1, Math.floor((i + N / 2) / HOP)); if (hi < lo) continue; const c = hi - lo + 1, a = at(L, i), b = at(R, i); s += c * (a + b); q += c * (a * a + b * b); }
    const mean = s / cnt, sd = Math.sqrt(Math.max(0, (q - cnt * mean * mean) / (cnt - 1))) + 1e-8, out = new Float32Array(T * F * C), re = new Float64Array(N), im = new Float64Array(N), pw = new Float32Array(N / 2 + 1), le = Math.log(1e-5);
    const l = new Float32Array(N), r = new Float32Array(N);
    for (let t = 0; t < T; t++) {
      const o = t * HOP - N / 2; for (let i = 0; i < N; i++) { l[i] = (at(L, o + i) - mean) / sd; r[i] = (at(R, o + i) - mean) / sd; }
      for (let w = 0; w < C; w++) {
        const W = WIN[w]; for (let i = 0; i < N; i++) { re[i] = l[i] * W[i]; im[i] = r[i] * W[i]; } fft(re, im);
        for (let k = 0; k <= N / 2; k++) { const j = (N - k) & (N - 1); pw[k] = (re[k] * re[k] + im[k] * im[k] + re[j] * re[j] + im[j] * im[j]) / 4 / N; }
        for (let k = 0; k < F; k++) { const [b, v] = MEL[k]; let e = 0; for (let i = 0; i < v.length; i++) e += v[i] * pw[b + i]; out[(t * F + k) * C + w] = (Math.log(e + 1e-5) - le) / -le; }
      }
    }
    return out;
  }


const sig = x => 1 / (1 + Math.exp(-x)), cbMean = l => { const a = sig(l); return Math.abs(a - 0.5) < 1e-3 ? 0.5 + (a - 0.5) / 3 : a / (2 * a - 1) + 1 / (2 * Math.atanh(1 - 2 * a)); };
let net, attr, score, raw, backend = 'wasm'; const mk = (b, ep) => ort.InferenceSession.create(new Uint8Array(b), { executionProviders: ep, graphOptimizationLevel: 'all' }), hold = new Map(), time = { mel: 0, net: 0, score: 0 };
// 그래픽 가속 자가 점검: 정해진 입력의 결과가 CPU로 미리 구해 둔 값과 같은지
const WANT = [-9.754, -19.972, -20.228, -20.967, -17.137, -18.351, -20.261, -20.87, -11.269, -19.544, -19.217, -19.177, -14.295, -18.603, -18.791, -19.277, -22.837, -19.518, -20.97, -18.156, -22.87, -19.939, -19.825, -19.758, -0.066, -0.355, -2.722, 0.518, -19.119, 0.123, -0.329, -0.331, -0.264, -0.508, -0.329, -0.408, -0.004, 0.379, -0.284, 0.731, 0.669, 0.159, 11.385, -0.063, 0.524, 0.06, -0.729, -0.254];
async function check() {
  const x = Float32Array.from({ length: T * F * C }, (_, i) => (i * 7919 % 1000) / 1000), t = performance.now(), o = await net.run({ x: new ort.Tensor('float32', x, [1, T, F, C]) }), [d, c] = await Promise.all([o.diag.getData(), o.ctx.getData()]);
  for (let k = 0; k < 24; k++) if (!(Math.abs(d[k * 2591] - WANT[k]) < 0.1 + 0.05 * Math.abs(WANT[k])) || !(Math.abs(c[k * 663001] - WANT[k + 24]) < 0.1 + 0.05 * Math.abs(WANT[k + 24]))) throw new Error('self-check');
  if (performance.now() - t > 25000) throw new Error('slow');
}
async function init(m) {
  importScripts(m.cdn + (m.gpu ? 'ort.webgpu.min.js' : 'ort.wasm.min.js')); ort.env.wasm.wasmPaths = m.cdn; ort.env.logLevel = 'error'; ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = m.wasm; raw = m.net;
  if (m.gpu) { try { if (!await navigator.gpu?.requestAdapter()) throw new Error('no adapter'); net = await mk(raw, ['webgpu', 'wasm']); await check(); backend = 'webgpu'; } catch (e) { throw new Error('GPU:' + e.message); } } else net = await mk(raw, ['wasm']);
  attr = await mk(m.attr, ['wasm']); score = await mk(m.score, ['wasm']);
}
async function run(id, L, R) {
  let t0 = performance.now(); const lap = k => { const t = performance.now(); time[k] += t - t0; t0 = t; };
  const x = new ort.Tensor('float32', await features(L, R, 0), [1, T, F, C]); lap('mel');
  const o = await net.run({ x }), [ctx, q, k, dg] = await Promise.all(['ctx', 'q', 'k', 'diag'].map(n => o[n].getData())), dim = q.length / P / T, sel = new Int16Array(P * T).fill(-1), B = 6; lap('net'); if (!Number.isFinite(dg[0]) || !Number.isFinite(ctx[ctx.length >> 1]) || !Number.isFinite(q[q.length - 1])) throw new Error('계산 결과가 올바르지 않아요.');
  for (let p0 = 0; p0 < P; p0 += B) {
    const n = Math.min(B, P - p0), sl = a => new ort.Tensor('float32', a.subarray(p0 * T * dim, (p0 + n) * T * dim), [n, T, dim]), s = await (await score.run({ q: sl(q), k: sl(k) })).s.getData();
    for (let z = 0; z < n; z++) { // 뒤에서부터 가장 그럴듯한 음 구간 고르기
      const p = p0 + z, S = z * T * T, V = new Float32Array(T); V[T - 1] = Math.max(0, dg[p * T + T - 1]);
      for (let b = T - 2; b >= 0; b--) { let v = V[b + 1], w = -1; const row = S + b * T; for (let e = b + 1; e < T; e++) { const c = V[e] + s[row + e] * (e - b); if (c > v) { v = c; w = e; } } sel[p * T + b] = w; V[b] = v + Math.max(0, dg[p * T + b]); }
    }
  }
  lap('score'); hold.set(id, { ctx, dg, sel });
}
async function finish(id, start) {
  const { ctx, dg, sel } = hold.get(id); hold.delete(id); const all = [], notes = [], last = new Array(P).fill(0);
  for (let p = 0; p < P; p++) { let j = start[p]; const O = p * T; while (j < T - 1) { if (dg[O + j] > 0) all.push([p, j, j]); const e = sel[O + j]; if (e < 0) j++; else { all.push([p, j, e]); j = e; } } if (dg[O + T - 1] > 0) all.push([p, T - 1, T - 1]); }
  if (!all.length) return { notes, last };
  const X = new Float32Array(all.length * D * 3); all.forEach(([p, a, b], i) => { const A = (p * T + a) * D, E = (p * T + b) * D, O = i * D * 3; for (let j = 0; j < D; j++) { const u = ctx[A + j], v = ctx[E + j]; X[O + j] = u; X[O + D + j] = v; X[O + 2 * D + j] = u * v; } });
  const y = await attr.run({ x: new ort.Tensor('float32', X, [all.length, D * 3]) }), vel = await y.vel.getData(), of = await y.of.getData(), fd = HOP / SR; let pp = -1, end = 0;
  all.forEach(([p, a, b], i) => {
    if (p !== pp) { pp = p; end = 0; } const f = z => Math.max(-0.5, Math.min(0.5, (cbMean(of[i * 4 + z]) - 0.5) / 0.99)), on = a > 0 || of[i * 4 + 2] > 0, off = b < LAST || of[i * 4 + 3] > 0;
    const t = Math.max((a + f(0)) * fd, end), e = Math.max((b + f(1)) * fd, t + 1e-8); end = e; notes.push({ t, e, p: PITCH[p], v: vel[i], on, off }); if (off) last[p] = b;
  });
  return { notes, last };
}
let line = Promise.resolve();
onmessage = ({ data: m }) => { line = line.then(async () => { let r; if (m.do === 'init') await init(m); if (m.do === 'run') await run(m.id, m.L, m.R); if (m.do === 'finish') r = await finish(m.id, m.start); postMessage({ n: m.n, r, backend, time }); }).catch(e => postMessage({ n: m.n, error: e?.message || String(e) })); };
