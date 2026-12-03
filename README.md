# Product cutout

Separate a product from its background using estimated depth from [Apple Depth Pro](https://github.com/apple-aiml-research/ml-depth-pro), and download it as a transparent PNG.

Drop in a product photo and the most product-like object is cut out automatically. If it picks the wrong thing, click the product. Sliders adjust the distance limit, how sharply depth jumps split objects, the floor removal and the edge refinement.

## Setup

Requires [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and about 2 GB of disk for the model checkpoint.

```sh
bun install
bun run setup   # Python 3.12 env in worker/.venv + checkpoints/depth_pro.pt (1.9 GB)
bun run dev     # http://localhost:3000
```

The model takes a few seconds to load at startup; the header shows "Model ready" when it can take photos. Set `PORT` to use another port.

## How it works

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant B as Browser<br/>(public/app.ts)
    participant S as Bun server<br/>(server.ts)
    participant W as Python worker<br/>(worker/depth_worker.py)

    Note over S,W: On startup the server spawns the worker,<br/>which loads Depth Pro once (MPS, CUDA or CPU)
    U->>B: Drop a product photo
    B->>S: POST /api/depth
    S->>W: JSON request line on stdin
    Note over W: Run Depth Pro,<br/>fit the floor or table plane
    W-->>S: Reply with size and plane info
    B->>S: GET image.jpg, depth.f32, plane.f32
    S-->>B: Files from .runs/id/

    loop Every slider change or click (no server call)
        Note over B: Drop far and floor pixels, split at depth jumps,<br/>keep one region, refine edges
    end
    U->>B: Download PNG
```

1. **Depth.** The worker runs Depth Pro on the photo, capped at 1536 px on the long side.
2. **Floor or table.** A product's supporting surface is usually *closer* to the camera than the product itself, so depth alone would keep it. The worker back-projects the lower half of the image to 3D and fits a plane with RANSAC. A plane is accepted only if the camera looks down onto it and no more than 35% of the scene lies below it (tables have legs and floor underneath). Every pixel then gets a height above that plane.
3. **Candidates.** In the browser, a pixel is a candidate when it is nearer than the cut-off distance and more than the floor tolerance above the plane.
4. **Regions.** Candidates are grouped into connected regions, but neighbours only join when their depths differ by less than the depth-jump threshold (4% by default). Depth Pro's boundaries are sharp, so a product splits from the wall behind it even when both are within the cut-off.
5. **Selection.** Without a click, the region kept is the most product-like one: large, near the centre, and not running off the photo's edges. On upload, the cut-off is chosen by trying a range of distances and keeping the one whose best region scores highest. A click keeps the region under it instead.
6. **Edges.** A [guided filter](https://kaiminghe.github.io/eccv10/) uses the photo's brightness to snap the mask to real edges and produce a soft alpha, which helps with hair, leaves and fabric.

All matte steps run in the browser (`public/matte.ts`), so sliders update the preview immediately.

## Limits

Depth separates things by distance, not by meaning, so this is a demo of what depth adds rather than a replacement for a dedicated background-removal model.

- **Things touching the product at the same depth** come along with it: a wall it leans on, a pen against the pot, a mug pressed against a teapot.
- **Automatic selection is a guess.** A large background region can outscore a small product; one click on the product fixes it.
- **Thin tabletops seen almost edge-on** are often too small for the plane fit, so the table stays attached to the product unless a depth jump separates them.
- **Top-down shots** of a product lying flat on a table don't show a floor plane in front of the camera, and the product is barely closer than the table.
- **Edges where the product and background are the same brightness** stay soft, because the guided filter only sees brightness.
- **Output size** matches the model's working size (1536 px on the long side), not the original photo.

## Tests

```sh
bun test
```

Covers the mask, thresholds, region labelling with depth-jump splits, automatic selection, and filters in `public/matte.ts`.

## License

Depth Pro's code and weights are under Apple's license (see the upstream repo). This demo only calls the published package.
