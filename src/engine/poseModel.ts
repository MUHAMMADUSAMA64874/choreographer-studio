import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';

const RUNTIME = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_';

/** Kept in the browser, so only the first download is slow. */
async function download(url: string, onShare?: (share: number) => void) {
  const store = await globalThis.caches?.open('body-tracker').catch(() => undefined);
  const kept = await store?.match(url);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const reply = await fetch(url);
  if (!reply.ok || !reply.body) throw new Error('The body tracker is not available.');
  const size = Number(reply.headers.get('content-length'));
  const parts: BlobPart[] = [];
  let got = 0;
  for (const reader = reply.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    if (size) onShare?.(Math.min(1, got / size));
  }
  const file = new Blob(parts);
  await store?.put(url, new Response(file)).catch(() => undefined); // a full disk only means downloading again
  return new Uint8Array(await file.arrayBuffer());
}

/** Load Google's body tracker. It prefers the GPU and falls back to the CPU. The video never leaves the page. */
export async function loadPoseModel(size: 'lite' | 'full', people = 1, onShare?: (share: number) => void): Promise<PoseLandmarker> {
  const [vision, file] = await Promise.all([FilesetResolver.forVisionTasks(RUNTIME),
    download(`${MODEL}${size}/float16/1/pose_landmarker_${size}.task`, onShare)]);
  const create = (delegate: 'GPU' | 'CPU') => PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetBuffer: file.slice(), delegate },
    runningMode: 'VIDEO',
    numPoses: people,
  });
  try {
    return await create('GPU');
  } catch {
    return create('CPU');
  }
}
