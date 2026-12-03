export interface Point {
  x: number;
  y: number;
}

export interface MaskInput {
  width: number;
  height: number;
  depth: Float32Array;
  /** Height above the ground plane in metres, or null when no plane was found. */
  ground: Float32Array | null;
  cutoffMetres: number;
  /** Pixels closer than this to the ground plane count as floor/table. */
  groundToleranceMetres: number;
}

/** Foreground = nearer than the cut-off and, when a ground plane exists, above it. */
export function buildMask(input: MaskInput): Uint8Array {
  const { depth, ground, cutoffMetres, groundToleranceMetres } = input;
  const mask = new Uint8Array(depth.length);
  for (let i = 0; i < depth.length; i++) {
    const z = depth[i];
    if (!(z > 0 && z <= cutoffMetres)) continue;
    if (ground && !(ground[i] > groundToleranceMetres)) continue;
    mask[i] = 1;
  }
  return mask;
}

/** Otsu's threshold over finite values; maximises between-class variance. */
export function otsuThreshold(values: ArrayLike<number>, bins = 256): number {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!(max > min)) return min;

  const histogram = new Float64Array(bins);
  const scale = (bins - 1) / (max - min);
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    histogram[Math.round((v - min) * scale)]++;
    total++;
  }

  let sumAll = 0;
  for (let b = 0; b < bins; b++) sumAll += b * histogram[b];
  let weightLow = 0;
  let sumLow = 0;
  let bestBin = 0;
  let bestVariance = -1;
  for (let b = 0; b < bins; b++) {
    weightLow += histogram[b];
    if (weightLow === 0) continue;
    const weightHigh = total - weightLow;
    if (weightHigh === 0) break;
    sumLow += b * histogram[b];
    const meanLow = sumLow / weightLow;
    const meanHigh = (sumAll - sumLow) / weightHigh;
    const variance = weightLow * weightHigh * (meanLow - meanHigh) ** 2;
    if (variance > bestVariance) {
      bestVariance = variance;
      bestBin = b;
    }
  }
  return min + (bestBin + 0.5) / scale;
}

/** Default cut-off: Otsu on inverse depth (near/far split), ignoring floor pixels. */
export function autoCutoff(depth: Float32Array, ground: Float32Array | null, groundToleranceMetres: number): number {
  const inverse: number[] = [];
  for (let i = 0; i < depth.length; i += 4) {
    if (!(depth[i] > 0)) continue;
    if (ground && !(ground[i] > groundToleranceMetres)) continue;
    inverse.push(1 / depth[i]);
  }
  return inverse.length ? 1 / otsuThreshold(inverse) : Infinity;
}

export interface Region {
  label: number;
  size: number;
  /** How many of the four image borders the region touches. */
  sides: number;
  /** Centroid in pixels. */
  cx: number;
  cy: number;
}

/** Neighbours join a region only when their depths differ by less than this share (e.g. 0.04 = 4%). */
export interface DepthEdges {
  depth: Float32Array;
  maxStep: number;
}

const joins = (edges: DepthEdges | undefined, a: number, b: number) => {
  if (!edges) return true;
  const za = edges.depth[a];
  const zb = edges.depth[b];
  return Math.abs(za - zb) <= edges.maxStep * Math.min(za, zb);
};

/**
 * 4-connected labelling; label 0 is background and regions[label - 1] describes each label.
 * With `edges`, a depth jump between neighbours splits regions even when both are in the mask.
 */
export function labelRegions(
  mask: Uint8Array,
  width: number,
  height: number,
  edges?: DepthEdges,
): { labels: Int32Array; regions: Region[] } {
  const labels = new Int32Array(mask.length);
  const regions: Region[] = [];
  const stack: number[] = [];
  let label = 0;
  const visit = (from: number, to: number) => {
    if (mask[to] && !labels[to] && joins(edges, from, to)) {
      labels[to] = label;
      stack.push(to);
    }
  };
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    label = regions.length + 1;
    let size = 0;
    let sumX = 0;
    let sumY = 0;
    let borders = 0; // bit flags: left, right, top, bottom
    labels[start] = label;
    stack.push(start);
    while (stack.length) {
      const i = stack.pop()!;
      const x = i % width;
      const y = (i - x) / width;
      size++;
      sumX += x;
      sumY += y;
      if (x === 0) borders |= 1;
      if (x === width - 1) borders |= 2;
      if (y === 0) borders |= 4;
      if (y === height - 1) borders |= 8;
      if (x > 0) visit(i, i - 1);
      if (x < width - 1) visit(i, i + 1);
      if (y > 0) visit(i, i - width);
      if (y < height - 1) visit(i, i + width);
    }
    const sides = (borders & 1) + ((borders >> 1) & 1) + ((borders >> 2) & 1) + ((borders >> 3) & 1);
    regions.push({ label, size, sides, cx: sumX / size, cy: sumY / size });
  }
  return { labels, regions };
}

/**
 * Keep one region of the mask: the one under `seed` (snapping to the nearest foreground
 * pixel within `snapRadius`), or the most product-like one (see regionScore) without a seed.
 */
export function selectRegion(
  mask: Uint8Array,
  width: number,
  height: number,
  seed: Point | null,
  edges?: DepthEdges,
  snapRadius = 12,
): Uint8Array {
  const { labels, regions } = labelRegions(mask, width, height, edges);
  let keep = 0;
  if (seed) {
    keep = nearestLabel(labels, width, height, seed, snapRadius);
  } else {
    let bestScore = 0;
    for (const region of regions) {
      const score = regionScore(region, width, height);
      if (score > bestScore) (bestScore = score), (keep = region.label);
    }
  }
  const out = new Uint8Array(mask.length);
  if (keep) for (let i = 0; i < labels.length; i++) out[i] = labels[i] === keep ? 1 : 0;
  return out;
}

/** How product-like a region is: large, near the centre, clear of the photo's edges. */
export function regionScore(region: Region, width: number, height: number): number {
  const offCentre = Math.hypot(region.cx / width - 0.5, region.cy / height - 0.5) / Math.SQRT1_2;
  return region.size * (1 - 0.6 * offCentre) * EDGE_PENALTY ** region.sides;
}

const EDGE_PENALTY = 0.35;
const MIN_REGION_SHARE = 0.005;

/**
 * Pick a cut-off automatically: try cut-offs at depth quantiles and keep the one whose
 * best region scores highest. Falls back to Otsu.
 */
export function autoCutoffByRegion(input: Omit<MaskInput, "cutoffMetres">, maxStep = Infinity): number {
  const { depth, ground, groundToleranceMetres, width, height } = input;
  const candidates: number[] = [];
  for (let i = 0; i < depth.length; i += 7) {
    if (depth[i] > 0 && !(ground && !(ground[i] > groundToleranceMetres))) candidates.push(depth[i]);
  }
  if (!candidates.length) return Infinity;
  candidates.sort((a, b) => a - b);

  let best = { score: 0, cutoffMetres: autoCutoff(depth, ground, groundToleranceMetres) };
  for (let q = 0.1; q < 0.91; q += 0.05) {
    const cutoffMetres = candidates[Math.floor(q * (candidates.length - 1))];
    const edges = Number.isFinite(maxStep) ? { depth, maxStep } : undefined;
    const { regions } = labelRegions(buildMask({ ...input, cutoffMetres }), width, height, edges);
    for (const region of regions) {
      if (region.size < MIN_REGION_SHARE * depth.length) continue;
      const score = regionScore(region, width, height);
      if (score > best.score) best = { score, cutoffMetres };
    }
  }
  return best.cutoffMetres;
}

function nearestLabel(labels: Int32Array, width: number, height: number, seed: Point, radius: number): number {
  const cx = Math.round(seed.x);
  const cy = Math.round(seed.y);
  let best = 0;
  let bestDistance = Infinity;
  for (let dy = -radius; dy <= radius; dy++) {
    const y = cy + dy;
    if (y < 0 || y >= height) continue;
    for (let dx = -radius; dx <= radius; dx++) {
      const x = cx + dx;
      if (x < 0 || x >= width) continue;
      const label = labels[y * width + x];
      const distance = dx * dx + dy * dy;
      if (label && distance < bestDistance && distance <= radius * radius) {
        best = label;
        bestDistance = distance;
      }
    }
  }
  return best;
}

/** Mean over a (2r+1)² window, clamped at the borders, via an integral image. */
export function boxMean(src: Float32Array, width: number, height: number, r: number): Float32Array {
  const stride = width + 1;
  const integral = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    for (let x = 0; x < width; x++) {
      rowSum += src[y * width + x];
      integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + rowSum;
    }
  }
  const out = new Float32Array(src.length);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(height, y + r + 1);
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(width, x + r + 1);
      const sum = integral[y1 * stride + x1] - integral[y0 * stride + x1] - integral[y1 * stride + x0] + integral[y0 * stride + x0];
      out[y * width + x] = sum / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

/**
 * Guided filter (He et al.) with a greyscale guide: snaps a rough mask to edges in the photo
 * and turns it into a soft alpha matte. `guide` and `src` are in [0, 1].
 */
export function guidedFilter(guide: Float32Array, src: Float32Array, width: number, height: number, r: number, eps: number): Float32Array {
  if (r <= 0) return Float32Array.from(src);
  const n = src.length;
  const guideSq = new Float32Array(n);
  const guideSrc = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    guideSq[i] = guide[i] * guide[i];
    guideSrc[i] = guide[i] * src[i];
  }
  const meanI = boxMean(guide, width, height, r);
  const meanP = boxMean(src, width, height, r);
  const corrI = boxMean(guideSq, width, height, r);
  const corrIP = boxMean(guideSrc, width, height, r);

  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const variance = corrI[i] - meanI[i] * meanI[i];
    a[i] = (corrIP[i] - meanI[i] * meanP[i]) / (variance + eps);
    b[i] = meanP[i] - a[i] * meanI[i];
  }
  const meanA = boxMean(a, width, height, r);
  const meanB = boxMean(b, width, height, r);

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.min(1, Math.max(0, meanA[i] * guide[i] + meanB[i]));
  return out;
}
