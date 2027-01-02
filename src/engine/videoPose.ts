import type { NormalizedLandmark, Landmark, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { Body, Picture } from './dancers';

export const SAMPLE_FPS = 15;
const MISSED = .3; // seconds of video that passed without a look
export type Tracked = { time: number; w: number[]; hipX: number; torso: number };
export type TrackedFrame = { w: number[]; x: number } | null;

const videoTypes = ['.mp4', '.mov', '.webm', '.m4v', '.mkv'];

export function videoFileError(file: { name: string; size: number }): string | null {
  if (!videoTypes.some(ext => file.name.toLowerCase().endsWith(ext))) return 'Choose an MP4, MOV, WebM, M4V or MKV video.';
  if (!file.size) return 'This file is empty. Choose another video.';
  if (file.size > 1024 ** 3) return 'Choose a video up to 1 GB.';
  return null;
}

/** 16-bit WAV of the soundtrack. A long recording is reduced to stay inside the upload limit. */
export function encodeWav(channels: Float32Array[], rate: number): Blob {
  const length = channels[0].length;
  const out = new DataView(new ArrayBuffer(44 + length * 2));
  const text = (at: number, value: string) => [...value].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'); out.setUint32(4, 36 + length * 2, true); text(8, 'WAVEfmt ');
  out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  text(36, 'data'); out.setUint32(40, length * 2, true);
  for (let i = 0; i < length; i++) {
    let sum = 0;
    for (const channel of channels) sum += channel[i];
    out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sum / channels.length)) * 32767, true);
  }
  return new Blob([out], { type: 'audio/wav' });
}

export async function soundtrack(file: File): Promise<File> {
  // The decoder resamples to this rate. 44.1 kHz mono holds 15 minutes in 80 MB.
  const context = new OfflineAudioContext(1, 1, 44100);
  let audio: AudioBuffer;
  try {
    audio = await context.decodeAudioData(await file.arrayBuffer());
  } catch {
    throw new Error('This video has no readable soundtrack. Try an MP4 with AAC audio.');
  }
  if (audio.duration < 5 || audio.duration > 900) throw new Error('Choose a video between 5 seconds and 15 minutes.');
  const channels = Array.from({ length: audio.numberOfChannels }, (_, i) => audio.getChannelData(i));
  return new File([encodeWav(channels, audio.sampleRate)], file.name.replace(/\.[^.]+$/, '') + '.wav', { type: 'audio/wav' });
}

export function readBody(time: number, image: NormalizedLandmark[], world: Landmark[], aspect: number): Tracked {
  const mid = (a: number, b: number) => [(image[a].x + image[b].x) / 2 * aspect, (image[a].y + image[b].y) / 2];
  const [sx, sy] = mid(11, 12), [hx, hy] = mid(23, 24);
  return {
    time, hipX: hx, torso: Math.hypot(sx - hx, sy - hy),
    w: world.flatMap((p, i) => [p.x, p.y, p.z, image[i].visibility ?? p.visibility ?? 0].map(v => Math.round(v * 1e4) / 1e4)),
  };
}

/** Looks at one picture: everyone in it, the colour of their clothes, and whether the camera just cut. */
export function createEye(model: PoseLandmarker) {
  const W = 160, H = 90;
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const pen = canvas.getContext('2d', { willReadFrequently: true })!;
  let before: Float32Array | undefined;
  let stamp = 0;
  return (video: HTMLVideoElement, time: number): Picture & { outlines: NormalizedLandmark[][] } => {
    pen.drawImage(video, 0, 0, W, H);
    const { data } = pen.getImageData(0, 0, W, H);
    // A cut changes most of a coarse picture at once. A moving dancer does not.
    const blocks = new Float32Array(16 * 9 * 3);
    for (let i = 0; i < data.length; i += 4) {
      const pixel = i / 4, block = (Math.floor(Math.floor(pixel / W) / 10) * 16 + Math.floor(pixel % W / 10)) * 3;
      for (let c = 0; c < 3; c++) blocks[block + c] += data[i + c] / 25500;
    }
    let changed = 0;
    if (before) for (let i = 0; i < blocks.length; i += 3) {
      if (Math.abs(blocks[i] - before[i]) + Math.abs(blocks[i + 1] - before[i + 1]) + Math.abs(blocks[i + 2] - before[i + 2]) > .22) changed++;
    }
    before = blocks;
    const cut = changed > 16 * 9 * .5;

    /** Brightness, red-green and yellow-blue of a patch of cloth between four joints. */
    const cloth = (p: NormalizedLandmark[], a: number, b: number, c: number, d: number, from: number, to: number) => {
      const seen: number[][] = [];
      for (let u = .15; u < .9; u += .175) for (let v = from; v <= to; v += .15) {
        const mix = (k: 'x' | 'y') => (p[a][k] * (1 - u) + p[b][k] * u) * (1 - v) + (p[c][k] * (1 - u) + p[d][k] * u) * v;
        const x = Math.floor(mix('x') * W), y = Math.floor(mix('y') * H);
        if (x < 0 || y < 0 || x >= W || y >= H) continue;
        const [r, g, bl] = [0, 1, 2].map(k => data[(y * W + x) * 4 + k] / 255);
        seen.push([(r + g + bl) / 3, (r - g) / 2, (r + g) / 4 - bl / 2]);
      }
      return [0, 1, 2].map(i => seen.length > 5 ? median(seen.map(s => s[i])) : NaN); // outside the picture
    };
    stamp = Math.max(stamp + 1, performance.now());
    const found = model.detectForVideo(video, stamp);
    const aspect = video.videoWidth / Math.max(1, video.videoHeight);
    const bodies: Body[] = [], outlines: NormalizedLandmark[][] = [];
    found.landmarks.forEach((image, i) => {
      const body = readBody(time, image, found.worldLandmarks[i], aspect);
      if (body.torso < .035 || Math.min(image[11].visibility ?? 1, image[12].visibility ?? 1) < .4) return;
      // The tracker can report the same person twice.
      if (bodies.some(b => Math.hypot(b.hipX - body.hipX, b.hipY - (image[23].y + image[24].y) / 2) < .35 * body.torso)) return;
      outlines.push(image);
      bodies.push({ ...body, hipY: (image[23].y + image[24].y) / 2,
        tall: (image[23].y + image[24].y) / 2 - image[0].y,
        look: [...cloth(image, 11, 12, 23, 24, .15, .8), ...cloth(image, 23, 24, 25, 26, .25, .7)] });
    });
    return { time, cut, bodies, outlines };
  };
}

const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];

/** Put irregular video frames on an even grid. A slow PC looks less often, so short gaps are bridged. Longer ones stay null. */
export function evenFrames(samples: Tracked[], duration: number, fps = SAMPLE_FPS): TrackedFrame[] {
  let at = 0;
  return Array.from({ length: Math.max(10, Math.ceil(duration * fps)) }, (_, i) => {
    const time = i / fps;
    while (at + 1 < samples.length && Math.abs(samples[at + 1].time - time) <= Math.abs(samples[at].time - time)) at++;
    const near = samples[at];
    if (!near) return null;
    const other = samples[near.time < time ? at + 1 : at - 1];
    const gap = other ? Math.abs(other.time - near.time) : Infinity;
    const bridge = gap < .36 && (near.time - time) * (other.time - time) <= 0;
    if (!bridge && Math.abs(near.time - time) > 0.75 / fps + .02) return null;
    // A rolling torso length sets the scale, so a zoom does not become a side step.
    const size = median(samples.slice(Math.max(0, at - fps), at + fps + 1).map(s => s.torso));
    const t = bridge ? Math.abs(time - near.time) / Math.max(1e-6, gap) : 0;
    const mix = (a: number, b: number) => a + (b - a) * t;
    return { w: bridge ? near.w.map((v, k) => mix(v, other.w[k])) : near.w, x: size > .02 ? (bridge ? mix(near.hipX, other.hipX) : near.hipX) / size * .5 : 0 };
  });
}

/** Slowest useful playback that lets this PC look at every sample. */
export function trackingRate(milliseconds: number, fps = SAMPLE_FPS): number {
  return Math.max(.1, Math.min(1, 1000 / (Math.max(1, milliseconds) * fps * 1.25)));
}

/** Play only while the tab shows. A hidden tab gets no pictures, and those steps would be lost. */
export function playWhileSeen(play: () => void, pause: () => void, signal: AbortSignal) {
  if (!document.hidden) play();
  document.addEventListener('visibilitychange', () => document.hidden ? pause() : play(), { signal });
}

/** Play the clip silently once and follow everyone in it. A slow PC plays it slower instead of skipping steps. */
export async function trackVideo(video: HTMLVideoElement, model: PoseLandmarker, duration: number, signal: AbortSignal,
  progress: (share: number, people: NormalizedLandmark[][]) => void): Promise<Picture[]> {
  const samples: Picture[] = [];
  const look = createEye(model);
  // The first looks compile the model and can take many seconds. Do that before the clip moves.
  for (let i = 0; i < 4 && !signal.aborted; i++) {
    look(video, 0);
    await new Promise(next => setTimeout(next, 0));
  }
  if (signal.aborted) return samples;
  let cost = 0;
  return new Promise((resolve, reject) => {
    let done = false;
    const end = new AbortController();
    let pending: number | undefined;
    const release = () => {
      done = true;
      end.abort();
      signal.removeEventListener('abort', finish);
      video.removeEventListener('ended', finish);
      video.removeEventListener('error', videoError);
      if (pending !== undefined) video.cancelVideoFrameCallback(pending);
      video.pause();
    };
    const finish = () => {
      if (done) return;
      // The end can arrive before the last pictures do.
      const last = samples.at(-1)?.time ?? 0;
      if (video.ended && !signal.aborted && duration - last > MISSED) {
        if (pending !== undefined) video.cancelVideoFrameCallback(pending);
        return void catchUp(last + 1 / SAMPLE_FPS, duration).catch(fail);
      }
      release(); resolve(samples);
    };
    const fail = (error: unknown) => { if (!done) { release(); reject(error); } };
    const videoError = () => fail(new Error('The video stopped loading. Try an MP4 file.'));
    signal.addEventListener('abort', finish, { once: true });
    video.addEventListener('ended', finish, { once: true });
    video.addEventListener('error', videoError, { once: true });
    /** A covered window gets a picture only now and then while the video runs on. Go back and look at every moment. */
    const catchUp = async (from: number, to: number) => {
      video.pause();
      for (let time = from; time < to && !done && !signal.aborted; time += 1 / SAMPLE_FPS) {
        await new Promise<void>(ready => {
          video.addEventListener('seeked', () => ready(), { once: true, signal: end.signal });
          end.signal.addEventListener('abort', () => ready(), { once: true });
          video.currentTime = time;
        });
        if (done) return;
        const { outlines, ...picture } = look(video, time);
        samples.push(picture);
        progress(Math.min(1, time / duration), outlines);
      }
      if (done || signal.aborted || to >= duration) return finish();
      pending = video.requestVideoFrameCallback(step);
      if (!document.hidden) await video.play();
    };
    const step = (_: number, frame: VideoFrameCallbackMetadata) => {
      pending = undefined;
      if (done || signal.aborted || video.ended) return finish();
      const last = samples.at(-1);
      if (frame.mediaTime - (last?.time ?? 0) > MISSED) {
        // Stay with this slower way for a while: the window is probably still covered.
        void catchUp((last?.time ?? 0) + 1 / SAMPLE_FPS, Math.min(duration, frame.mediaTime + 5))
          .catch(error => { if (error?.name !== 'AbortError') fail(error); });
        return;
      }
      if (!last || frame.mediaTime - last.time > .75 / SAMPLE_FPS) {
        const began = performance.now();
        try {
          const { outlines, ...picture } = look(video, frame.mediaTime);
          samples.push(picture);
          progress(Math.min(1, frame.mediaTime / duration), outlines);
          // Leave room for drawing and for the rest of the page.
          const spent = performance.now() - began + 8;
          cost = cost ? cost * .8 + spent * .2 : spent;
          const rate = trackingRate(cost);
          if (Math.abs(rate - video.playbackRate) > .08) video.playbackRate = rate;
        } catch (error) { return fail(error); }
      }
      if (!done) pending = video.requestVideoFrameCallback(step);
    };
    try {
      pending = video.requestVideoFrameCallback(step);
      video.muted = true;
      // Leaving the tab can interrupt a start. That is not a fault.
      playWhileSeen(() => void video.play().catch(error => { if (error?.name !== 'AbortError') fail(error); }), () => video.pause(), end.signal);
    } catch (error) { fail(error); }
  });
}
