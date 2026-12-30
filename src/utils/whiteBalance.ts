// Warmth and Tint as the colour engine applies them (`white_balance_gains` in
// src-tauri/src/color_engine/plan.rs; both sides' tests pin the same numbers),
// and back: the sliders that make a given correction.

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** CIE xy of a black body at `k` kelvin (Kim et al. cubic fit, 1667–25000 K). */
export function planckXy(k: number): [number, number] {
  const t = clamp(k, 1667, 25000);
  const x =
    t <= 4000
      ? -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.17991
      : -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.24039;
  const y =
    t <= 2222
      ? -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683
      : t <= 4000
        ? -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
        : 3.081758 * x ** 3 - 5.8733867 * x ** 2 + 3.75112997 * x - 0.37001483;
  return [x, y];
}

const xyToUv = ([x, y]: [number, number]) => {
  const d = -2 * x + 12 * y + 3;
  return [(4 * x) / d, (6 * y) / d];
};
const uvToXy = ([u, v]: number[]): [number, number] => {
  const d = 2 * u - 8 * v + 4;
  return [(3 * u) / d, (2 * v) / d];
};

/** The white of a light at `k` kelvin, moved `duv` off the black-body curve (positive is greener). */
export function whiteXy(k: number, duv: number): [number, number] {
  const a = xyToUv(planckXy(k));
  const b = xyToUv(planckXy(k + 10));
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  // Perpendicular to the curve; the curve runs right-to-left as kelvin rise, so this points to green.
  const n = [(b[1] - a[1]) / len, -(b[0] - a[0]) / len];
  const sign = n[1] > 0 ? 1 : -1;
  return uvToXy([a[0] + sign * n[0] * duv, a[1] + sign * n[1] * duv]);
}

const BRADFORD = [
  [0.8951, 0.2664, -0.1614],
  [-0.7502, 1.7135, 0.0367],
  [0.0389, -0.0685, 1.0296],
];
export const lms = ([x, y]: [number, number]) => {
  const xyz = [x / y, 1, (1 - x - y) / y];
  return BRADFORD.map((row) => row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2]);
};

/** What the sliders multiply the long, medium and short cone signals by. */
export function whiteBalanceGains(temperature: number, tint: number): number[] {
  const t = Math.abs(temperature);
  const mireds = temperature >= 0 ? t * (3.7 - 0.012 * t) : t * (4.59 - 0.0138 * t);
  const n = Math.abs(tint);
  const duv = tint >= 0 ? n * (0.00034 + 0.0000056 * n) : n * (0.000297 + 0.00000558 * n);
  const daylight = lms(whiteXy(6504, 0));
  const warm = lms(whiteXy(1e6 / (1e6 / 6504 + mireds), 0));
  const green = lms(whiteXy(6504, duv));
  const g = daylight.map((d, i) => {
    const warmer = d / warm[i];
    const greener = d / green[i];
    return (temperature >= 0 ? 1 / warmer : warmer) * (tint >= 0 ? greener : 1 / greener);
  });
  return g.map((v) => v / g[1]);
}

/** The Warmth and Tint that multiply the cone signals by `gains`, as near as −100..100 comes. */
export function warmthAndTintFor(gains: number[]): { temperature: number; tint: number } {
  const logs = (g: number[]) => [Math.log2(g[0] / g[1]), Math.log2(g[2] / g[1])];
  const want = logs(gains);
  let [temperature, tint] = [0, 0];
  const off = (a: number, b: number) => logs(whiteBalanceGains(a, b)).map((v, i) => want[i] - v);
  for (let pass = 0; pass < 24; pass++) {
    const e = off(temperature, tint);
    const [dt, dn] = [off(temperature + 0.1, tint), off(temperature, tint + 0.1)];
    const [a, b, c, d] = [e[0] - dt[0], e[0] - dn[0], e[1] - dt[1], e[1] - dn[1]].map((v) => v / 0.1);
    const det = a * d - b * c;
    temperature = clamp(temperature + (d * e[0] - b * e[1]) / det, -100, 100);
    tint = clamp(tint + (a * e[1] - c * e[0]) / det, -100, 100);
  }
  return { temperature, tint };
}

const SRGB_TO_XYZ = [
  [0.4123908, 0.3575843, 0.1804808],
  [0.212639, 0.7151687, 0.0721923],
  [0.0193308, 0.1191948, 0.9505322],
];

/** The sliders that turn a colour on screen (linear sRGB) grey, from where they are now. */
export function neutralise(rgb: number[], now: { temperature?: number; tint?: number }) {
  const cones = ([r, g, b]: number[]) => {
    const xyz = SRGB_TO_XYZ.map((m) => m[0] * r + m[1] * g + m[2] * b);
    return BRADFORD.map((m) => m[0] * xyz[0] + m[1] * xyz[1] + m[2] * xyz[2]);
  };
  const [grey, own] = [cones([1, 1, 1]), cones(rgb.map((v) => Math.max(v, 1e-4)))];
  const had = whiteBalanceGains(now.temperature ?? 0, now.tint ?? 0);
  return warmthAndTintFor(had.map((v, i) => (v * grey[i]) / own[i]));
}
