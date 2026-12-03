import index from "./public/index.html";
import { mkdir, rm } from "node:fs/promises";
import { join } from "node:path";

const ROOT = import.meta.dir;
const RUNS_DIR = join(ROOT, ".runs");
const PORT = Number(process.env.PORT ?? 3000);
const MAX_UPLOAD_BYTES = 40 * 1024 * 1024;
const KEEP_RUNS = 20;

type WorkerReply = { id?: string; ok?: boolean; ready?: boolean; fatal?: string; [key: string]: unknown };

await rm(RUNS_DIR, { recursive: true, force: true });
await mkdir(RUNS_DIR, { recursive: true });

const worker = Bun.spawn(["uv", "run", "--project", "worker", "python", "worker/depth_worker.py"], {
  cwd: ROOT,
  stdin: "pipe",
  stdout: "pipe",
  stderr: "inherit",
});

const pending = new Map<string, (reply: WorkerReply) => void>();
let workerState: "loading" | "ready" | "failed" = "loading";
let workerError = "";

(async () => {
  const decoder = new TextDecoder();
  let buffer = "";
  const reader = worker.stdout.getReader();
  while (true) {
    const { value: chunk, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(chunk, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (!line) continue;
      const reply = JSON.parse(line) as WorkerReply;
      if (reply.ready) {
        workerState = "ready";
        console.log(`Depth Pro ready on ${reply.device}`);
      } else if (reply.fatal) {
        workerState = "failed";
        workerError = reply.fatal;
        console.error(reply.fatal);
      } else if (reply.id && pending.has(reply.id)) {
        pending.get(reply.id)!(reply);
        pending.delete(reply.id);
      }
    }
  }
})();

worker.exited.then((code) => {
  if (workerState !== "failed") {
    workerState = "failed";
    workerError ||= `Depth worker exited with code ${code}`;
  }
  for (const resolve of pending.values()) resolve({ ok: false, error: workerError });
  pending.clear();
});

function runDepth(id: string, input: string, outDir: string): Promise<WorkerReply> {
  return new Promise((resolve) => {
    pending.set(id, resolve);
    worker.stdin.write(JSON.stringify({ id, input, outDir }) + "\n");
    worker.stdin.flush();
  });
}

const runOrder: string[] = [];
async function rememberRun(id: string) {
  runOrder.push(id);
  while (runOrder.length > KEEP_RUNS) {
    await rm(join(RUNS_DIR, runOrder.shift()!), { recursive: true, force: true });
  }
}

const RUN_ID = /^[0-9a-f-]{36}$/;
const RUN_FILES: Record<string, string> = {
  "image.jpg": "image/jpeg",
  "depth.f32": "application/octet-stream",
  "plane.f32": "application/octet-stream",
};

Bun.serve({
  port: PORT,
  maxRequestBodySize: MAX_UPLOAD_BYTES,
  routes: {
    "/": index,

    "/api/status": () => Response.json({ state: workerState, error: workerError }),

    "/api/depth": {
      POST: async (req) => {
        if (workerState !== "ready") {
          return Response.json(
            { error: workerState === "loading" ? "Model is still loading, try again shortly." : workerError },
            { status: 503 },
          );
        }
        const form = await req.formData();
        const photo = form.get("photo");
        if (!(photo instanceof File) || photo.size === 0) {
          return Response.json({ error: "Attach a photo in the 'photo' field." }, { status: 400 });
        }

        const id = crypto.randomUUID();
        const outDir = join(RUNS_DIR, id);
        const ext = (photo.name.split(".").pop() ?? "jpg").toLowerCase().replace(/[^a-z0-9]/g, "");
        const input = join(outDir, `input.${ext || "jpg"}`);
        await mkdir(outDir, { recursive: true });
        await Bun.write(input, photo);

        const reply = await runDepth(id, input, outDir);
        if (!reply.ok) {
          await rm(outDir, { recursive: true, force: true });
          return Response.json({ error: reply.error ?? "Depth estimation failed." }, { status: 500 });
        }
        await rememberRun(id);
        const { ok: _ok, ...meta } = reply;
        return Response.json(meta);
      },
    },

    "/api/runs/:id/:file": async (req) => {
      const type = RUN_FILES[req.params.file];
      const file = type && RUN_ID.test(req.params.id) ? Bun.file(join(RUNS_DIR, req.params.id, req.params.file)) : null;
      return file && (await file.exists())
        ? new Response(file, { headers: { "Content-Type": type } })
        : new Response("Not found", { status: 404 });
    },
  },
  development: process.env.NODE_ENV !== "production" && { hmr: true, console: true },
});

console.log(`Product cutout demo on http://localhost:${PORT} (model loading...)`);

process.on("SIGINT", () => {
  worker.kill();
  process.exit(0);
});
