import { describe, expect, test } from "bun:test";
import { autoCutoff, autoCutoffByRegion, boxMean, buildMask, guidedFilter, labelRegions, otsuThreshold, selectRegion } from "./matte";

// 1 = foreground; two blobs: a 2x2 at the top-left and a 3x3 at the bottom-right.
const W = 8;
const H = 6;
const twoBlobs = Uint8Array.from(
  [
    "11000000",
    "11000000",
    "00000000",
    "00000111",
    "00000111",
    "00000111",
  ].join(""),
  Number,
);
const count = (mask: Uint8Array) => mask.reduce((sum, v) => sum + v, 0);

describe("buildMask", () => {
  const depth = Float32Array.from([1, 1, 3, NaN]);

  test("keeps only pixels nearer than the cut-off", () => {
    expect([...buildMask({ width: 4, height: 1, depth, ground: null, cutoffMetres: 2, groundToleranceMetres: 0.02 })]).toEqual([1, 1, 0, 0]);
  });

  test("drops pixels on the ground plane even when they are near", () => {
    const ground = Float32Array.from([0.3, 0.01, 0.3, 0.3]);
    expect([...buildMask({ width: 4, height: 1, depth, ground, cutoffMetres: 2, groundToleranceMetres: 0.02 })]).toEqual([1, 0, 0, 0]);
  });
});

describe("thresholds", () => {
  test("otsu splits a bimodal set between the modes", () => {
    const t = otsuThreshold([...Array(50).fill(1), ...Array(50).fill(5), NaN]);
    expect(t).toBeGreaterThan(1);
    expect(t).toBeLessThan(5);
  });

  test("auto cut-off separates a near product from a far wall, ignoring the floor", () => {
    const depth = new Float32Array(400).fill(4); // wall at 4 m
    depth.fill(1, 0, 100); // product at 1 m
    depth.fill(0.8, 300, 400); // floor in front of the product
    const ground = new Float32Array(400).fill(1);
    ground.fill(0, 300, 400);
    const cutoff = autoCutoff(depth, ground, 0.02);
    expect(cutoff).toBeGreaterThan(1);
    expect(cutoff).toBeLessThan(4);
  });
});

describe("selectRegion", () => {
  test("without a seed keeps the most product-like region", () => {
    expect(count(selectRegion(twoBlobs, W, H, null))).toBe(9);
  });

  test("a seed keeps the region it lands on", () => {
    expect(count(selectRegion(twoBlobs, W, H, { x: 0, y: 0 }))).toBe(4);
  });

  test("a seed just off a region snaps to it; one far from any region keeps nothing", () => {
    expect(count(selectRegion(twoBlobs, W, H, { x: 3, y: 1 }, undefined, 2))).toBe(4);
    expect(count(selectRegion(twoBlobs, W, H, { x: 3, y: 4 }, undefined, 1))).toBe(0);
  });
});

describe("labelRegions", () => {
  test("reports size and which borders each region touches", () => {
    const { regions } = labelRegions(twoBlobs, W, H);
    expect(regions.map(({ size, sides }) => ({ size, sides }))).toEqual([
      { size: 4, sides: 2 }, // top-left corner: left + top
      { size: 9, sides: 2 }, // bottom-right corner: right + bottom
    ]);
  });
});

test("a depth jump splits touching pixels into separate regions", () => {
  const mask = new Uint8Array(4).fill(1);
  const depth = Float32Array.from([1, 1.01, 1.5, 1.52]); // object, then wall behind it
  expect(labelRegions(mask, 4, 1).regions).toHaveLength(1);
  expect(labelRegions(mask, 4, 1, { depth, maxStep: 0.04 }).regions.map((r) => r.size)).toEqual([2, 2]);
});

describe("autoCutoffByRegion", () => {
  // 40x30 scene: far wall at 3 m, a large near chair in the bottom-left corner at 0.6 m,
  // and a smaller product in the centre at 1.8 m.
  const width = 40;
  const height = 30;
  const depth = new Float32Array(width * height).fill(3);
  const fill = (x0: number, y0: number, x1: number, y1: number, z: number) => {
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) depth[y * width + x] = z;
  };
  fill(0, 18, 15, 30, 0.6);
  fill(16, 11, 24, 19, 1.8);

  test("prefers the centred product over a bigger object cut off by the frame", () => {
    const cutoffMetres = autoCutoffByRegion({ width, height, depth, ground: null, groundToleranceMetres: 0.02 });
    expect(cutoffMetres).toBeGreaterThanOrEqual(Math.fround(1.8));
    expect(cutoffMetres).toBeLessThan(3);
    const picked = selectRegion(buildMask({ width, height, depth, ground: null, cutoffMetres, groundToleranceMetres: 0.02 }), width, height, null);
    expect(count(picked)).toBe(64);
  });
});

describe("filters", () => {
  test("boxMean clamps the window at borders", () => {
    const out = boxMean(Float32Array.from([0, 3, 6]), 3, 1, 1);
    expect([...out]).toEqual([1.5, 3, 4.5]);
  });

  test("guided filter leaves a hard mask on a matching hard edge nearly unchanged", () => {
    const width = 20;
    const guide = new Float32Array(width * width);
    for (let i = 0; i < guide.length; i++) guide[i] = i % width < 10 ? 1 : 0;
    const alpha = guidedFilter(guide, guide, width, width, 3, 1e-4);
    expect(alpha[5 * width + 9]).toBeGreaterThan(0.95);
    expect(alpha[5 * width + 10]).toBeLessThan(0.05);
  });
});
