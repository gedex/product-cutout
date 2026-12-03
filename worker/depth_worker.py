"""Depth Pro worker: one JSON request per stdin line, one JSON reply per stdout line.

Request:  {"id": "...", "input": "/path/photo.jpg", "outDir": "/path/out"}
Reply:    {"id": "...", "ok": true, "width": W, "height": H, "groundPlane": bool, ...}
Writes to <outDir> (little-endian float32, row-major, H x W):
  image.jpg  oriented, resized RGB
  depth.f32  depth in metres
  plane.f32  signed height above the detected ground plane in metres (only if one was found)
"""

import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import depth_pro
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

# Depth Pro runs internally at 1536 px; larger inputs only cost memory and transfer.
MAX_SIDE = 1536
CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "depth_pro.pt"

# Ground plane search: RANSAC over the lower part of the image.
PLANE_REGION_START = 0.5  # fraction of image height where sampling starts
PLANE_ITERATIONS = 400
PLANE_MIN_INLIERS = 0.2  # fraction of sampled points that must lie on the plane
PLANE_MIN_UPRIGHT = 0.5  # minimum upward normal component; rejects walls (camera y points down)
PLANE_MAX_BELOW = 0.35  # max share of sampled points clearly below; tables have legs and floor under them

logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="[worker] %(message)s")
log = logging.getLogger("worker")
log.setLevel(logging.INFO)


def reply(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device: torch.device):
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(CHECKPOINT))
    model, transform = depth_pro.create_model_and_transforms(config=config, device=device)
    model.eval()
    return model, transform


def back_project(depth: np.ndarray, focal_px: float) -> np.ndarray:
    """Pixel grid to camera-space points (H x W x 3); principal point at the image centre."""
    h, w = depth.shape
    xs = (np.arange(w, dtype=np.float32) + 0.5 - w / 2) / focal_px
    ys = (np.arange(h, dtype=np.float32) + 0.5 - h / 2) / focal_px
    return np.stack([xs[None, :] * depth, ys[:, None] * depth, depth], axis=-1)


def fit_ground_plane(points: np.ndarray, rng: np.random.Generator):
    """RANSAC a floor/table plane from the lower image; returns (normal, offset, inlier ratio) or None.

    The normal is oriented so the camera side is positive, so objects resting on the plane
    have positive height and the plane itself is ~0.
    """
    h = points.shape[0]
    sample = points[int(h * PLANE_REGION_START) :: 4, ::4].reshape(-1, 3)
    sample = sample[np.isfinite(sample).all(axis=1) & (sample[:, 2] > 0)]
    if len(sample) < 500:
        return None

    tolerance = 0.02 * sample[:, 2] + 0.005  # depth error grows with distance
    best_count, best_inliers = 0, None
    for _ in range(PLANE_ITERATIONS):
        p0, p1, p2 = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(p1 - p0, p2 - p0)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        offset = -normal @ p0
        if offset < 0:  # orient so the camera (origin) is on the positive side
            normal, offset = -normal, -offset
        # A floor or table is below the camera: its camera-facing normal points up (-y).
        if normal[1] > -PLANE_MIN_UPRIGHT:
            continue
        height = sample @ normal + offset
        # The scene rests on a floor; a plane with much of the scene below it is something else.
        if np.mean(height < -3 * tolerance) > PLANE_MAX_BELOW:
            continue
        inliers = np.abs(height) < tolerance
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers

    ratio = best_count / len(sample)
    if best_inliers is None or ratio < PLANE_MIN_INLIERS:
        return None

    # Least-squares refit on the inliers.
    on_plane = sample[best_inliers]
    centre = on_plane.mean(axis=0)
    normal = np.linalg.svd(on_plane - centre, full_matrices=False)[2][-1]
    offset = -normal @ centre
    if offset < 0:
        normal, offset = -normal, -offset
    return normal, offset, ratio


def process(model, transform, request: dict) -> dict:
    started = time.perf_counter()
    rgb, _, exif_f_px = depth_pro.load_rgb(request["input"])

    height, width = rgb.shape[:2]
    scale = min(1.0, MAX_SIDE / max(height, width))
    if scale < 1.0:
        width, height = round(width * scale), round(height * scale)
        rgb = np.array(Image.fromarray(rgb).resize((width, height), Image.LANCZOS))

    f_px = torch.tensor(float(exif_f_px) * scale) if exif_f_px else None

    with torch.no_grad():
        prediction = model.infer(transform(rgb), f_px=f_px)

    depth = prediction["depth"].detach().cpu().numpy().astype(np.float32)
    focal_px = float(prediction["focallength_px"])

    out_dir = Path(request["outDir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / "image.jpg", quality=92)
    depth.astype("<f4").tofile(out_dir / "depth.f32")

    points = back_project(depth, focal_px)
    plane = fit_ground_plane(points, np.random.default_rng(0))
    if plane:
        normal, offset, ratio = plane
        (points @ normal.astype(np.float32) + np.float32(offset)).astype("<f4").tofile(out_dir / "plane.f32")

    return {
        "width": width,
        "height": height,
        "focalPx": focal_px,
        "focalSource": "exif" if f_px is not None else "estimated",
        "depthMin": float(depth.min()),
        "depthMax": float(depth.max()),
        "groundPlane": plane is not None,
        "groundInliers": round(plane[2], 3) if plane else 0,
        "ms": round((time.perf_counter() - started) * 1000),
    }


def main() -> None:
    if not CHECKPOINT.exists():
        reply({"fatal": f"Checkpoint missing at {CHECKPOINT}. Run: bun run setup"})
        sys.exit(1)

    device = pick_device()
    log.info("loading model on %s", device)
    model, transform = load_model(device)
    reply({"ready": True, "device": str(device)})

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            reply({"id": request["id"], "ok": True, **process(model, transform, request)})
        except Exception as error:  # noqa: BLE001 - every failure must reach the client
            log.exception("request %s failed", request.get("id"))
            reply({"id": request.get("id"), "ok": False, "error": str(error)})


if __name__ == "__main__":
    main()
