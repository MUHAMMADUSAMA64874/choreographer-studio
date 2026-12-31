import type { NormalizedLandmark, Landmark, PoseLandmarker } from '@mediapipe/tasks-vision';

export const SAMPLE_FPS = 15;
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

const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];

/** Put irregular video frames on an even grid. Missing stretches stay null. */
export function evenFrames(samples: Tracked[], duration: number, fps = SAMPLE_FPS): TrackedFrame[] {
  let at = 0;
  return Array.from({ length: Math.max(10, Math.ceil(duration * fps)) }, (_, i) => {
    const time = i / fps;
    while (at + 1 < samples.length && Math.abs(samples[at + 1].time - time) <= Math.abs(samples[at].time - time)) at++;
    const near = samples[at];
    if (!near || Math.abs(near.time - time) > 0.75 / fps + .02) return null;
    // A rolling torso length sets the scale, so a zoom does not become a side step.
    const size = median(samples.slice(Math.max(0, at - fps), at + fps + 1).map(s => s.torso));
    return { w: near.w, x: size > .02 ? near.hipX / size * .5 : 0 };
  });
}

/** Slowest useful playback that lets this PC look at every sample. */
export function trackingRate(milliseconds: number, fps = SAMPLE_FPS): number {
  return Math.max(.1, Math.min(1, 1000 / (Math.max(1, milliseconds) * fps * 1.25)));
}

/** Play the clip silently once and follow the dancer. A slow PC plays it slower instead of skipping steps. */
export async function trackVideo(video: HTMLVideoElement, model: PoseLandmarker, duration: number, signal: AbortSignal,
  progress: (share: number, image?: NormalizedLandmark[]) => void): Promise<Tracked[]> {
  const samples: Tracked[] = [];
  const aspect = video.videoWidth / Math.max(1, video.videoHeight);
  let stamp = performance.now();
  // The first looks compile the model and can take many seconds. Do that before the clip moves.
  for (let i = 0; i < 4 && !signal.aborted; i++) {
    model.detectForVideo(video, ++stamp);
    await new Promise(next => setTimeout(next, 0));
  }
  if (signal.aborted) return samples;
  let cost = 0;
  return new Promise((resolve, reject) => {
    let done = false;
    let pending: number | undefined;
    const release = () => {
      done = true;
      signal.removeEventListener('abort', finish);
      video.removeEventListener('ended', finish);
      video.removeEventListener('error', videoError);
      if (pending !== undefined) video.cancelVideoFrameCallback(pending);
      video.pause();
    };
    const finish = () => { if (!done) { release(); resolve(samples); } };
    const fail = (error: unknown) => { if (!done) { release(); reject(error); } };
    const videoError = () => fail(new Error('The video stopped loading. Try an MP4 file.'));
    signal.addEventListener('abort', finish, { once: true });
    video.addEventListener('ended', finish, { once: true });
    video.addEventListener('error', videoError, { once: true });
    const step = (_: number, frame: VideoFrameCallbackMetadata) => {
      pending = undefined;
      if (done || signal.aborted || video.ended) return finish();
      const last = samples.at(-1);
      if (!last || frame.mediaTime - last.time > .75 / SAMPLE_FPS) {
        const began = performance.now();
        stamp = Math.max(stamp + 1, began);
        try {
          const found = model.detectForVideo(video, stamp);
          if (found.landmarks[0] && found.worldLandmarks[0]) {
            samples.push(readBody(frame.mediaTime, found.landmarks[0], found.worldLandmarks[0], aspect));
          }
          progress(Math.min(1, frame.mediaTime / duration), found.landmarks[0]);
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
      video.play().catch(fail);
    } catch (error) { fail(error); }
  });
}
