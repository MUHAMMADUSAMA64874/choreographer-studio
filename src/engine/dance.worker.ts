import * as ort from 'onnxruntime-web/wasm';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

// The dance engine is Python (engine/*.py), run here by Pyodide so a long song never freezes the page.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/';
const sources = import.meta.glob<string>('../../engine/*.py', { query: '?raw', import: 'default', eager: true });

ort.env.wasm.wasmPaths = { wasm };
ort.env.wasm.numThreads = 1; // more need cross-origin isolation, which would block the YouTube player

type Engine = Record<string, (...args: unknown[]) => unknown>;
let engine: Promise<Engine> | undefined;
const models = new Map<string, Promise<ort.InferenceSession>>();

async function start(): Promise<Engine> {
  const { loadPyodide } = await import(/* @vite-ignore */ PYODIDE + 'pyodide.mjs');
  const python = await loadPyodide({ indexURL: PYODIDE, packages: ['numpy', 'scipy'] });
  for (const [path, text] of Object.entries(sources)) python.FS.writeFile(path.split('/').at(-1), text);
  return python.pyimport('bridge');
}

function model(name: string) {
  let session = models.get(name);
  if (!session) {
    session = ort.InferenceSession.create(`/models/${name}.onnx`, { executionProviders: ['wasm'] });
    session.catch(() => models.delete(name));
    models.set(name, session);
  }
  return session;
}

/** YAMNet: 521 sound labels for each 0.975 s window. */
async function tag(wave: Float32Array, starts: Int32Array) {
  const session = await model('yamnet');
  const out = new Float32Array(starts.length * 521);
  for (const [i, at] of starts.entries()) {
    const input = new ort.Tensor('float32', wave.slice(at, at + 15600), [15600]);
    const result = await session.run({ [session.inputNames[0]]: input });
    out.set(result[session.outputNames[0]].data as Float32Array, i * 521);
  }
  return out;
}

/** The AI dance model: noise and a style request in, half-count poses out. */
async function sample(noise: Float32Array, cond: Float32Array) {
  const session = await model('motion');
  const size = 16 * 135, total = noise.length / size, width = cond.length / total;
  const out = new Float32Array(noise.length);
  for (let i = 0; i < total; i += 32) {
    const end = Math.min(total, i + 32);
    const result = await session.run({
      noise: new ort.Tensor('float32', noise.slice(i * size, end * size), [end - i, 16, 135]),
      cond: new ort.Tensor('float32', cond.slice(i * width, end * width), [end - i, width]),
    });
    out.set(result.motion.data as Float32Array, i * size);
  }
  return out;
}

const questions = new Map<number, { resolve: (text: string) => void; reject: (error: Error) => void }>();
let asked = 0;
/** The page holds the AI key, so it makes the request. */
const ask = (prompt: string) => new Promise<string>((resolve, reject) => {
  questions.set(++asked, { resolve, reject });
  postMessage({ ask: asked, prompt });
});

/** Python's last line holds the readable reason. */
const reason = (error: unknown) =>
  (error instanceof Error ? error.message : String(error)).trim().split('\n').at(-1)!.replace(/^(\w+\.)*\w*(Error|Exception): /, '');

onmessage = async ({ data }) => {
  if (data.ask) {
    const question = questions.get(data.ask);
    questions.delete(data.ask);
    if (data.error) question?.reject(new Error(data.error)); else question?.resolve(data.text);
    return;
  }
  const { id, call, args } = data as { id: number; call: string; args: unknown[] };
  try {
    engine ??= start();
    engine.catch(() => { engine = undefined; });
    const python = await engine.catch(() => { throw new Error('The dance engine could not load. Check your internet connection and try again.'); });
    const extra = call === 'analyze' ? [tag] : call === 'dance' ? [sample, ask, args.pop()] : [];
    postMessage({ id, result: call === 'start' ? null : await python[call](...args, ...extra) });
  } catch (error) {
    postMessage({ id, error: reason(error) });
  }
};
