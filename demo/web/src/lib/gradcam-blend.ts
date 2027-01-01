/**
 * Perceptually uniform Matplotlib `magma` colormap LUT and client-side canvas blending
 * for zero-latency Grad-CAM opacity scrubbing (matching spermtriage.explain.gradcam.overlay).
 */

const MAGMA_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [0, 0, 4]],
  [0.14, [28, 16, 68]],
  [0.29, [79, 18, 123]],
  [0.43, [129, 37, 129]],
  [0.57, [181, 54, 122]],
  [0.71, [229, 89, 100]],
  [0.86, [251, 155, 107]],
  [1.0, [252, 253, 191]],
];

const MAGMA_LUT = new Uint8ClampedArray(256 * 3);

(() => {
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = MAGMA_STOPS[0];
    let s1 = MAGMA_STOPS[MAGMA_STOPS.length - 1];
    for (let k = 0; k < MAGMA_STOPS.length - 1; k++) {
      if (t >= MAGMA_STOPS[k][0] && t <= MAGMA_STOPS[k + 1][0]) {
        s0 = MAGMA_STOPS[k];
        s1 = MAGMA_STOPS[k + 1];
        break;
      }
    }
    const span = Math.max(s1[0] - s0[0], 1e-6);
    const f = (t - s0[0]) / span;
    MAGMA_LUT[i * 3] = Math.round(s0[1][0] + f * (s1[1][0] - s0[1][0]));
    MAGMA_LUT[i * 3 + 1] = Math.round(s0[1][1] + f * (s1[1][1] - s0[1][1]));
    MAGMA_LUT[i * 3 + 2] = Math.round(s0[1][2] + f * (s1[1][2] - s0[1][2]));
  }
})();

export function loadBase64Image(b64: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(err);
    img.src = `data:image/png;base64,${b64}`;
  });
}

export function renderBlendedCanvas(
  canvas: HTMLCanvasElement,
  baseImg: HTMLImageElement,
  camImg: HTMLImageElement | null,
  opacity: number,
  splitRatio: number | null
): void {
  const w = baseImg.naturalWidth || 224;
  const h = baseImg.naturalHeight || 224;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return;

  ctx.drawImage(baseImg, 0, 0, w, h);
  if (!camImg || opacity <= 0.001) return;

  const baseData = ctx.getImageData(0, 0, w, h);

  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const offCtx = off.getContext("2d", { willReadFrequently: true });
  if (!offCtx) return;
  offCtx.drawImage(camImg, 0, 0, w, h);
  const camData = offCtx.getImageData(0, 0, w, h);

  const b = baseData.data;
  const c = camData.data;
  const splitX = splitRatio === null ? 0 : Math.round(w * splitRatio);
  const alpha = Math.max(0, Math.min(1, opacity));
  const inv = 1 - alpha;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = splitX; x < w; x++) {
      const p = (rowOff + x) * 4;
      const v = c[p]; // grayscale 0..255
      const lut = v * 3;
      b[p] = Math.round(inv * b[p] + alpha * MAGMA_LUT[lut]);
      b[p + 1] = Math.round(inv * b[p + 1] + alpha * MAGMA_LUT[lut + 1]);
      b[p + 2] = Math.round(inv * b[p + 2] + alpha * MAGMA_LUT[lut + 2]);
    }
  }

  ctx.putImageData(baseData, 0, 0);
}
