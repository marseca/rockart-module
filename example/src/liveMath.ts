/**
 * Matemática del modo cámara en vivo (worklets).
 *
 * Replica el núcleo C++ (cpp/RockenhancerCore.hpp), ya validado contra DStretch, pero
 * calculando solo las ESTADÍSTICAS sobre una muestra pequeña del fotograma; el filtrado por
 * píxel lo hace un shader en GPU (ver LIVE_SHADER):
 *  - YXX / RGB / CRGB son lineales en RGB: todo se reduce a out = M·rgb + b.
 *  - LXX no es lineal: el shader convierte a Lab, aplica T·(x − μ) + μ y vuelve a RGB.
 */
import type { Mode } from './presets';

type Mat3 = number[][]; // [fila][columna]

/** Uniforms del shader, en orden de declaración (float3x3 va en column-major). */
export type LiveParams = {
  lab: boolean;
  m: number[]; // 9, column-major
  b: number[]; // 3
  mu: number[]; // 3 (solo LXX)
  lp: number[]; // 4: l1, l2, la, lb (solo LXX)
};

export const IDENTITY_PARAMS: LiveParams = {
  lab: false,
  m: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  b: [0, 0, 0],
  mu: [0, 0, 0],
  lp: [1, 1, 1, 1],
};

export function toUniforms(p: LiveParams): number[] {
  'worklet';
  return [p.lab ? 1 : 0, ...p.m, ...p.b, ...p.mu, ...p.lp];
}

export function blendParams(prev: LiveParams, next: LiveParams, alpha: number): LiveParams {
  'worklet';
  const mix = (a: number[], c: number[]) => a.map((v, i) => v + (c[i] - v) * alpha);
  return { ...next, m: mix(prev.m, next.m), b: mix(prev.b, next.b), mu: mix(prev.mu, next.mu) };
}

function mul(a: Mat3, c: Mat3): Mat3 {
  'worklet';
  const r: Mat3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) r[i][j] = a[i][0] * c[0][j] + a[i][1] * c[1][j] + a[i][2] * c[2][j];
  return r;
}

function transpose(a: Mat3): Mat3 {
  'worklet';
  return [0, 1, 2].map((i) => [a[0][i], a[1][i], a[2][i]]);
}

function mulVec(a: Mat3, v: number[]): number[] {
  'worklet';
  return [0, 1, 2].map((i) => a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2]);
}

function invert(a: Mat3): Mat3 {
  'worklet';
  const [[a0, a1, a2], [b0, b1, b2], [c0, c1, c2]] = a;
  const det = a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
  const d = Math.abs(det) < 1e-12 ? 1e-12 : det;
  return [
    [(b1 * c2 - b2 * c1) / d, (a2 * c1 - a1 * c2) / d, (a1 * b2 - a2 * b1) / d],
    [(b2 * c0 - b0 * c2) / d, (a0 * c2 - a2 * c0) / d, (a2 * b0 - a0 * b2) / d],
    [(b0 * c1 - b1 * c0) / d, (a1 * c0 - a0 * c1) / d, (a0 * b1 - a1 * b0) / d],
  ];
}

/** T = k · V · diag(1/sqrt(λ)) · Vᵀ (Jacobi sobre la covarianza 3x3). */
function stretchMatrix(cov: Mat3, k: number): Mat3 {
  'worklet';
  const a = cov.map((r) => r.slice());
  const v: Mat3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let iter = 0; iter < 32; iter++) {
    let p = 0;
    let q = 1;
    let max = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > max) { p = 0; q = 2; max = Math.abs(a[0][2]); }
    if (Math.abs(a[1][2]) > max) { p = 1; q = 2; max = Math.abs(a[1][2]); }
    if (max < 1e-14) break;
    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p][q] = 0;
    a[q][p] = 0;
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = a[p][r] = c * arp - s * arq;
        a[r][q] = a[q][r] = s * arp + c * arq;
      }
    }
    for (let r = 0; r < 3; r++) {
      const vp = v[r][p];
      const vq = v[r][q];
      v[r][p] = c * vp - s * vq;
      v[r][q] = s * vp + c * vq;
    }
  }
  const g = [0, 1, 2].map((i) => k / Math.sqrt(Math.max(Math.abs(a[i][i]), 1e-12)));
  const t: Mat3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      t[r][c] = v[r][0] * g[0] * v[c][0] + v[r][1] * g[1] * v[c][1] + v[r][2] * g[2] * v[c][2];
  return t;
}

function srgbToLin(c: number) {
  'worklet';
  return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
}

function fLab(t: number) {
  'worklet';
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

/** RGB [0,1] -> espacio LXX (L en 0..100), igual que rgbToLxx del núcleo C++. Escribe en out[o..o+2]. */
function rgbToLxx(r: number, g: number, b: number, lp: number[], out: Float32Array, o: number): void {
  'worklet';
  const R = srgbToLin(r);
  const G = srgbToLin(g);
  const B = srgbToLin(b);
  const fx = fLab(((0.4124 * R + 0.3576 * G + 0.1805 * B) * 100) / 95.047);
  const fy = fLab((0.2126 * R + 0.7152 * G + 0.0722 * B) * 100 / 100);
  const fz = fLab(((0.0193 * R + 0.1192 * G + 0.9505 * B) * 100) / 108.883);
  out[o] = 116 * fy - 16;
  out[o + 1] = (250 / lp[0]) * (fx - lp[2] * fy);
  out[o + 2] = (100 / lp[1]) * (lp[3] * fy - fz);
}

/** Media y covarianza muestral de n tripletas guardadas en un array plano (sin objetos intermedios). */
function meanCov(v: Float32Array, n: number): { mean: number[]; cov: Mat3 } {
  'worklet';
  let m0 = 0;
  let m1 = 0;
  let m2 = 0;
  for (let i = 0; i < n * 3; i += 3) {
    m0 += v[i];
    m1 += v[i + 1];
    m2 += v[i + 2];
  }
  m0 /= n;
  m1 /= n;
  m2 /= n;
  let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (let i = 0; i < n * 3; i += 3) {
    const d0 = v[i] - m0;
    const d1 = v[i + 1] - m1;
    const d2 = v[i + 2] - m2;
    c00 += d0 * d0; c01 += d0 * d1; c02 += d0 * d2;
    c11 += d1 * d1; c12 += d1 * d2; c22 += d2 * d2;
  }
  const mean = [m0, m1, m2];
  const cov: Mat3 = [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]];
  const denom = Math.max(1, n - 1);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i][j] /= denom;
  return { mean, cov };
}

function packColumnMajor(m: Mat3): number[] {
  'worklet';
  return [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]];
}

/**
 * Calcula los parámetros del shader a partir de píxeles RGBA (8 bits) muestreados.
 * Devuelve null si la muestra es casi uniforme (sin información para estirar).
 * `scale` es la "s" de DStretch.
 */
export function computeLiveParams(
  rgba: Uint8Array | Float32Array,
  pixelCount: number,
  mode: Mode,
  factors: number[],
  scale: number,
): LiveParams | null {
  'worklet';
  const toUnit = rgba instanceof Float32Array ? 1 : 1 / 255;
  const rgb = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    rgb[i * 3] = rgba[i * 4] * toUnit;
    rgb[i * 3 + 1] = rgba[i * 4 + 1] * toUnit;
    rgb[i * 3 + 2] = rgba[i * 4 + 2] * toUnit;
  }
  const { mean, cov } = meanCov(rgb, pixelCount);
  // Muestra casi uniforme (p. ej. el primer fotograma negro al arrancar la cámara): la ganancia
  // 1/sqrt(λ) se dispararía y saturaría la imagen. Se descarta y se mantienen los parámetros previos.
  if (cov[0][0] + cov[1][1] + cov[2][2] < 1e-5) return null;

  if (mode === 'crgb') {
    const s = scale / 10;
    const m: Mat3 = [[0.37, 0.34, 0.3], [-3.8, 7.7, -4.0], [-1.8, 0.22, 2.0]].map((r) =>
      r.map((v) => v * s),
    );
    const mm = mulVec(m, mean);
    return { ...IDENTITY_PARAMS, m: packColumnMajor(m), b: [0, 1, 2].map((i) => mean[i] - mm[i]) };
  }

  if (mode === 'lxx') {
    const lp =
      factors.length >= 4
        ? factors.slice(0, 4)
        : factors.length >= 3
          ? [factors[0], factors[0], factors[1], factors[2]]
          : [1, 1, 1, 1];
    const labv = new Float32Array(pixelCount * 3);
    for (let i = 0; i < pixelCount * 3; i += 3) rgbToLxx(rgb[i], rgb[i + 1], rgb[i + 2], lp, labv, i);
    const lab = meanCov(labv, pixelCount);
    const t = stretchMatrix(lab.cov, 1.5 * scale);
    return { lab: true, m: packColumnMajor(t), b: [0, 0, 0], mu: lab.mean, lp };
  }

  // YXX (y RGB con A = identidad): Cy = A·C·Aᵀ; M = A⁻¹·T·A; b = μ − M·μ.
  let a: Mat3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  if (mode === 'yxx') {
    const [my, mu, mv] = factors.length >= 3 ? factors : [1, 0.8, 0.4];
    const y = [0.299, 0.587, 0.114];
    a = [y, [-my * mu * y[0], -my * mu * y[1], my * (1 - mu * y[2])], [my * (1 - mv * y[0]), -my * mv * y[1], -my * mv * y[2]]];
  }
  const t = stretchMatrix(mul(mul(a, cov), transpose(a)), (3 * scale) / 255);
  const m = mul(mul(invert(a), t), a);
  const mm = mulVec(m, mean);
  return { ...IDENTITY_PARAMS, m: packColumnMajor(m), b: [0, 1, 2].map((i) => mean[i] - mm[i]) };
}

/** Shader SkSL: aplica M·rgb + b (lineal) o la cadena LXX completa. */
export const LIVE_SHADER = `
uniform shader src;
uniform float lab;
uniform float3x3 M;
uniform float3 b;
uniform float3 mu;
uniform float4 lp;

float toLin(float c) { return c > 0.04045 ? pow((c + 0.055) / 1.055, 2.4) : c / 12.92; }
float toSrgb(float c) { c = max(c, 0.0); return c > 0.0031308 ? 1.055 * pow(c, 1.0 / 2.4) - 0.055 : 12.92 * c; }
float fLab(float t) { return t > 0.008856 ? pow(t, 1.0 / 3.0) : 7.787 * t + 16.0 / 116.0; }
float fInv(float f) { float f3 = f * f * f; return f3 > 0.008856 ? f3 : (f - 16.0 / 116.0) / 7.787; }

half4 main(float2 xy) {
  float3 c = clamp(float3(src.eval(xy).rgb), 0.0, 1.0);
  float3 o;
  if (lab < 0.5) {
    o = M * c + b;
  } else {
    float3 l = float3(toLin(c.r), toLin(c.g), toLin(c.b));
    float fx = fLab((0.4124 * l.r + 0.3576 * l.g + 0.1805 * l.b) * 100.0 / 95.047);
    float fy = fLab(0.2126 * l.r + 0.7152 * l.g + 0.0722 * l.b);
    float fz = fLab((0.0193 * l.r + 0.1192 * l.g + 0.9505 * l.b) * 100.0 / 108.883);
    float3 x = float3(116.0 * fy - 16.0, (250.0 / lp.x) * (fx - lp.z * fy), (100.0 / lp.y) * (lp.w * fy - fz));
    x = M * (x - mu) + mu;
    float gy = (x.x + 16.0) / 116.0;
    float gx = clamp(lp.x * x.y * 0.004 + lp.z * gy, 0.0, 1.0);
    float gz = clamp(gy * lp.w - lp.y * x.z * 0.01, 0.0, 1.0);
    gy = clamp(gy, 0.0, 1.0);
    float X = fInv(gx) * 0.95047;
    float Y = fInv(gy);
    float Z = fInv(gz) * 1.08883;
    o = float3(
      toSrgb(3.2406 * X - 1.5372 * Y - 0.4986 * Z),
      toSrgb(-0.9689 * X + 1.8758 * Y + 0.0415 * Z),
      toSrgb(0.0557 * X - 0.2040 * Y + 1.0570 * Z));
  }
  return half4(half3(clamp(o, 0.0, 1.0)), 1.0);
}
`;
