import type { AudioAnalysis, ChoreoV1, MotionFrame } from '../types/choreo';
import { askAi, savedAccount } from './ai';
import { clear, read, readAll, remove, write } from './store';
import type { VideoReport } from './motionMode';

// Everything the page asks for: songs, saved dances and new steps. It all happens in this browser.
type Song = AudioAnalysis & { audioSha256: string; bass: number[]; treble: number[]; expression: object };
type Saved = { analysis: Song; audio?: Blob; updatedAt: number };
type Packed = [json: string, roots: Float32Array, rotations: Float32Array, steps?: Float32Array];
export type DanceRequest = { songId: string; bpm: number; beatOffsetSec: number; seed: number; style: string; flavour?: string };
export type TrackedVideo = { songId: string; sampleFps: number; seed: number; dancers: { label: string; side: -1 | 1; frames: unknown[] }[] };

export const AUDIO_TYPES = ['.mp3', '.wav', '.ogg', '.flac', '.m4a', '.webm', '.aac'];
const RATE = 22050, MAX_BYTES = 80 * 1024 ** 2, STEP_SIZE = 16 * 135;

let worker: Worker | undefined;
let calls = 0;
const waiting = new Map<number, { resolve: (value: never) => void; reject: (error: Error) => void }>();

function engine() {
  if (worker) return worker;
  worker = new Worker(new URL('./dance.worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.ask) {
      askAi(data.prompt).then(text => worker?.postMessage({ ask: data.ask, text }), error => worker?.postMessage({ ask: data.ask, error: error.message }));
      return;
    }
    const call = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.error) call?.reject(new Error(data.error)); else call?.resolve(data.result as never);
  };
  worker.onerror = () => {
    for (const call of waiting.values()) call.reject(new Error('The dance engine stopped. Close other heavy tabs and try again.'));
    waiting.clear();
    worker?.terminate();
    worker = undefined;
  };
  return worker;
}

function run<T>(call: string, args: unknown[], signal?: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const id = ++calls;
    signal?.addEventListener('abort', () => { waiting.delete(id); reject(signal.reason); }, { once: true });
    waiting.set(id, { resolve, reject });
    engine().postMessage({ id, call, args });
  });
}

/** Load the engine early, so the first song starts sooner. */
let ready = false;
export const warmUp = () => run('start', []).then(() => { ready = true; }, () => undefined);
export const engineReady = () => ready;

const hex = (bytes: ArrayBuffer) => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, '0')).join('');
const digest = async (data: BufferSource) => hex(await crypto.subtle.digest('SHA-256', data));

async function decode(file: Blob): Promise<Float32Array> {
  let audio: AudioBuffer;
  try {
    audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
  } catch { throw new Error('This browser cannot read that recording. Try an MP3 or WAV file.'); }
  if (audio.duration > 900) throw new Error('Choose a recording of 15 minutes or less.');
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
  }
  return mono;
}

const round = (value: number, scale: number) => Math.round(value * scale) / scale;

export function unpack([json, roots, rotations]: Packed): { dance: ChoreoV1; report?: object } {
  const result = JSON.parse(json);
  const frames: MotionFrame[] = Array.from({ length: roots.length / 3 }, (_, f) => ({
    rootPos: [0, 1, 2].map(i => round(roots[f * 3 + i], 1e4)) as MotionFrame['rootPos'],
    rotations: Array.from({ length: 22 }, (_, j) => [0, 1, 2, 3].map(i => round(rotations[(f * 22 + j) * 4 + i], 1e5))) as MotionFrame['rotations'],
  }));
  result.dance.motion.frames = frames;
  return result;
}

async function song(id: string): Promise<Saved> {
  const found = await read<Saved>('songs', id);
  if (!found) throw new Error('This song is no longer saved in this browser. Add it again.');
  return found;
}

export async function analyze(file: File, signal?: AbortSignal, videoSeconds?: number): Promise<AudioAnalysis> {
  if (!AUDIO_TYPES.some(ext => file.name.toLowerCase().endsWith(ext))) throw new Error('Use an MP3, WAV, OGG, M4A or FLAC file.');
  if (!file.size) throw new Error('This file is empty. Choose another recording.');
  if (file.size > MAX_BYTES) throw new Error('This file is over the 80 MB limit.');
  const audioSha256 = await digest(await file.arrayBuffer());
  const songId = audioSha256.slice(0, 12);
  const saved = await read<Saved>('songs', songId);
  let analysis = saved?.analysis;
  if (!analysis) {
    const title = file.name.replace(/\.[^.]+$/, '');
    analysis = { songId, audioSha256, filename: file.name, title, ...JSON.parse(await run<string>('analyze', [await decode(file)], signal)) } as Song;
  }
  if (videoSeconds && Math.abs(analysis.durationSec - videoSeconds) > 1) {
    throw new Error('The MP3 and video differ by over a second. Choose the same cut or use the link alone.');
  }
  await write('songs', songId, { analysis, audio: file, updatedAt: Date.now() } satisfies Saved);
  return analysis;
}

const copied = (videoId: string) => 'yt_' + videoId;

/** A song Studio has already copied the dance of. */
export const copiedSong = async (videoId: string) => (await read<Saved>('songs', copied(videoId)))?.analysis;

/** Dances copied before Studio could use short shots have no record of what was copied. They are worth copying again. */
export async function alreadyCopied(videoId: string): Promise<boolean> {
  const known = await copiedSong(videoId);
  return !!known && !!(await savedDance(known.songId))?.meta.copied;
}

/** The beat and mood of a song heard once through the YouTube player. The sound itself is not kept. */
export async function heardSong(videoId: string, title: string, sound: Float32Array, signal?: AbortSignal): Promise<AudioAnalysis> {
  const analysis: Song = { songId: copied(videoId), youtubeId: videoId, audioSha256: await digest(new TextEncoder().encode('heard:' + videoId)),
    filename: 'YouTube-' + videoId, title, ...JSON.parse(await run<string>('analyze', [sound], signal)) };
  await write('songs', analysis.songId, { analysis, updatedAt: Date.now() } satisfies Saved);
  return analysis;
}

export async function youtubeSong(choice: { id: string; title?: string; bpm: number; offset: number }, seconds: number): Promise<AudioAnalysis> {
  const known = await copiedSong(choice.id);
  if (known) return known;
  if (choice.offset >= seconds) throw new Error('The beat offset must be earlier than the end of the video.');
  const audioSha256 = await digest(new TextEncoder().encode(`youtube:${choice.id}:${seconds.toFixed(3)}`));
  const grid = JSON.parse(await run<string>('manual_grid', [seconds, choice.bpm, choice.offset]));
  const analysis: Song = { songId: 'yt_' + audioSha256.slice(0, 32), youtubeId: choice.id, audioSha256, filename: `YouTube-${choice.id}`,
    title: choice.title?.trim() || `YouTube ${choice.id}`, ...grid };
  await write('songs', analysis.songId, { analysis, updatedAt: Date.now() } satisfies Saved);
  return analysis;
}

const recordings = async () => (await readAll<Saved>('songs')).filter(s => s.audio).sort((a, b) => b.updatedAt - a.updatedAt);

export async function listSongs() {
  const songs = (await readAll<Saved>('songs')).filter(s => s.audio || s.analysis.timingSource !== 'manual').sort((a, b) => b.updatedAt - a.updatedAt);
  return Promise.all(songs.map(async ({ analysis, audio }) => ({
    songId: analysis.songId, youtubeId: analysis.youtubeId, title: analysis.title, bpm: analysis.bpm, sizeBytes: audio?.size, hasDance: !!await read('dances', analysis.audioSha256),
  })));
}

/** One saved song with an address its recording can be played from. No id opens the latest. */
export async function openSong(id?: string): Promise<(AudioAnalysis & { audioUrl?: string }) | null> {
  const found = id ? await song(id) : (await recordings())[0];
  return found ? { ...found.analysis, audioUrl: found.audio && URL.createObjectURL(found.audio) } : null;
}

export async function deleteSong(id: string) {
  const found = await song(id);
  await remove('dances', found.analysis.audioSha256);
  await remove('songs', id);
}

export async function savedDance(id: string): Promise<ChoreoV1 | null> {
  return await read<ChoreoV1>('dances', (await song(id)).analysis.audioSha256) ?? null;
}

async function learnedSteps() {
  const groups = await readAll<Float32Array>('steps');
  const all = new Float32Array(groups.reduce((n, g) => n + g.length, 0));
  let at = 0;
  for (const group of groups) { all.set(group, at); at += group.length; }
  return all;
}

export async function motionOptions() {
  return { learnedSteps: (await learnedSteps()).length / STEP_SIZE, ai: !!savedAccount() };
}
export const forgetSteps = () => clear('steps');

/** Steps from the visitor's own video files, for training the shared model. Steps copied from YouTube belong to their choreographer. */
export async function stepsToShare() {
  const own = (await readAll<Saved>('songs')).filter(s => !s.analysis.youtubeId);
  const steps = [];
  for (const { analysis } of own) {
    const found = await read<Float32Array>('steps', analysis.audioSha256);
    if (found?.length) steps.push({ bpm: analysis.bpm, keys: Array.from(found, v => round(v, 1e4)) });
  }
  return steps;
}

export async function makeDance(request: DanceRequest, signal?: AbortSignal): Promise<ChoreoV1> {
  const { analysis } = await song(request.songId);
  const library = request.flavour === 'mine' ? await learnedSteps() : undefined;
  return unpack(await run<Packed>('dance', [JSON.stringify(analysis), JSON.stringify(request), library], signal)).dance;
}

export async function danceFromVideo(video: TrackedVideo, signal?: AbortSignal) {
  const { analysis } = await song(video.songId);
  const made: { dance: ChoreoV1; report: VideoReport }[] = [];
  const steps: Float32Array[] = [];
  for (const [i, { label, side, frames }] of video.dancers.entries()) {
    try {
      const packed = await run<Packed>('from_video', [JSON.stringify(analysis), JSON.stringify(frames), video.sampleFps, video.seed], signal);
      const { dance, report } = unpack(packed) as { dance: ChoreoV1; report: VideoReport };
      Object.assign(dance.meta, { id: `${dance.meta.id}-${i + 1}`, dancer: label, side, copied: report });
      made.push({ dance, report });
      if (packed[3]) steps.push(packed[3]);
    } catch (error) {
      // One lead is enough. The other may only pass through the picture.
      if (signal?.aborted || (i === video.dancers.length - 1 && !made.length)) throw error;
    }
  }
  // Open with the dancer the camera showed more of.
  const known = ({ report: r }: { report: VideoReport }) => r.videoSteps + (r.partly ?? 0);
  const [{ dance, report }, second] = made.sort((a, b) => known(b) - known(a));
  if (second) dance.partner = second.dance;
  const learned = new Float32Array(steps.reduce((n, s) => n + s.length, 0));
  steps.reduce((at, s) => { learned.set(s, at); return at + s.length; }, 0);
  if (learned.length) await write('steps', analysis.audioSha256, learned);
  await write('dances', analysis.audioSha256, dance);
  return { dance, report: { ...report, dancers: made.length, dancer: dance.meta.dancer, learned: learned.length / STEP_SIZE, learnedSteps: (await learnedSteps()).length / STEP_SIZE } };
}

export async function importDance(file: File, songId?: string): Promise<{ dance: ChoreoV1; paired: boolean }> {
  if (file.size > 128 * 1024 ** 2) throw new Error('Dance JSON exceeds 128 MB.');
  let dance: ChoreoV1;
  const roots: number[] = [], rotations: number[] = [];
  try {
    dance = JSON.parse(await file.text());
    if (dance.partner?.motion?.frames?.length !== dance.motion.frames.length) delete dance.partner;
    for (const frame of dance.motion.frames) {
      if (frame.rootPos.length !== 3 || frame.rotations.length !== 22 || frame.rotations.some(q => q.length !== 4)) throw new Error();
      roots.push(...frame.rootPos);
      for (const q of frame.rotations) rotations.push(...q);
    }
  } catch { throw new Error('This file is not a dance exported from Studio.'); }
  const { frames: _, ...motion } = dance.motion;
  await run('check', [JSON.stringify({ ...dance, motion, partner: undefined }), Float64Array.from(roots), Float64Array.from(rotations)]);
  dance.motion.skeleton = 'studio-22'; // earlier exports used another name for the same joints
  if (!dance.meta.audioSha256) return { dance, paired: false };
  const loaded = songId ? await song(songId) : null;
  if (!loaded) throw new Error('Load the original song before importing this dance.');
  if (loaded.analysis.audioSha256 !== dance.meta.audioSha256) throw new Error('This dance needs the exact audio file used to generate it.');
  dance.meta.title = loaded.analysis.title;
  await write('dances', loaded.analysis.audioSha256, dance);
  return { dance, paired: true };
}
