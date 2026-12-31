import type { NormalizedLandmark, PoseLandmarker } from '@mediapipe/tasks-vision';
import { createPlayClock } from './playClock';
import { readBody, SAMPLE_FPS, type Tracked } from './videoPose';
import type { YouTubeClock } from './youtube';

// Reads a dance from the video playing in this tab. The visitor shares the tab, the video plays once at normal
// speed, and only joint positions and the beat survive. No picture or sound is stored.

const RATE = 22050;
type Crop = new () => object;
const cropTarget = () => (globalThis as unknown as { CropTarget?: Crop & { fromElement(node: Element): Promise<object> } }).CropTarget;

export const canWatch = () => !!cropTarget() && !!globalThis.navigator?.mediaDevices?.getDisplayMedia;

/** Must run straight from a click. */
export async function shareTab(): Promise<MediaStream> {
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: { frameRate: 30 }, preferCurrentTab: true, selfBrowserSurface: 'include',
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false },
  } as DisplayMediaStreamOptions).catch(() => {
    throw new Error('Studio needs to see this tab to copy the steps. Press Copy this dance again and choose Allow.');
  });
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach(track => track.stop());
    throw new Error('The sound was not shared. Press Copy this dance again and turn on “Also share tab audio”.');
  }
  return stream;
}

const soon = (seconds: number) => new Promise(resolve => setTimeout(resolve, seconds * 1000));

export async function watchVideo({ stream, frame, player, duration, model, signal, onReady, onProgress }: {
  stream: MediaStream; frame: Element; player: YouTubeClock; duration: number; model: PoseLandmarker; signal: AbortSignal;
  onReady: (view: HTMLVideoElement) => void; onProgress: (share: number, body?: NormalizedLandmark[]) => void;
}): Promise<{ seen: Tracked[]; sound: Float32Array }> {
  const [picture] = stream.getVideoTracks();
  const clock = createPlayClock();
  const seen: Tracked[] = [];
  const heard: { at: number; block: Float32Array }[] = [];
  const view = document.createElement('video');
  const audio = new AudioContext({ sampleRate: RATE });
  let timer = 0, next = 0, over = false;
  try {
    try {
      await (picture as MediaStreamTrack & { cropTo(target: object): Promise<void> }).cropTo(await cropTarget()!.fromElement(frame));
    } catch { throw new Error('A different tab was shared. Press Copy this dance again and choose This tab.'); }
    Object.assign(view, { muted: true, srcObject: new MediaStream([picture]) });
    await view.play();
    onReady(view);
    // The first looks compile the tracker. Do that before the music starts.
    for (let i = 0; i < 3; i++) { model.detectForVideo(view, performance.now()); await soon(0); }
    signal.throwIfAborted();

    await audio.audioWorklet.addModule('/listen.js');
    await audio.resume();
    const ear = new AudioWorkletNode(audio, 'listen');
    ear.port.onmessage = ({ data }) => heard.push({ at: data.start, block: data.block });
    audio.createMediaStreamSource(new MediaStream(stream.getAudioTracks())).connect(ear).connect(audio.destination);
    const shift = performance.now() / 1000 - audio.currentTime;

    let last = 0;
    const look = (now: number, meta: VideoFrameCallbackMetadata) => {
      if (over) return;
      const at = (meta.captureTime ?? now) / 1000;
      if (at - last > .75 / SAMPLE_FPS) {
        last = at;
        const found = model.detectForVideo(view, performance.now());
        if (found.landmarks[0] && found.worldLandmarks[0]) {
          seen.push(readBody(at, found.landmarks[0], found.worldLandmarks[0], view.videoWidth / Math.max(1, view.videoHeight)));
        }
        onProgress(Math.min(1, player.getCurrentTime() / duration), found.landmarks[0]);
      }
      next = view.requestVideoFrameCallback(look);
    };
    next = view.requestVideoFrameCallback(look);
    player.setPlaybackRate(1);
    player.seekTo(0, true);
    player.playVideo();
    await new Promise<void>((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), { once: true });
      picture.addEventListener('ended', () => reject(new Error('Sharing stopped before the song ended. Start again and keep it on.')), { once: true });
      timer = window.setInterval(() => {
        const media = player.getCurrentTime(), state = player.getPlayerState();
        clock.feed(performance.now() / 1000, media, state === 1);
        if (state === 0 || media > duration - .15) resolve();
      }, 40);
    });
    await soon(.3); // the last block of sound
    const sound = new Float32Array(Math.round(duration * RATE));
    for (const { at, block } of heard) {
      const media = clock.at(at + shift);
      if (media === null) continue;
      const start = Math.round(media * RATE);
      if (start < sound.length) sound.set(block.subarray(0, sound.length - start), start);
    }
    if (!sound.some(v => Math.abs(v) > .002)) throw new Error('No sound came from the video. Unmute it and start again.');
    return {
      sound,
      seen: seen.flatMap(body => { const time = clock.at(body.time); return time === null ? [] : [{ ...body, time }]; }),
    };
  } finally {
    over = true;
    clearInterval(timer);
    view.cancelVideoFrameCallback(next);
    view.srcObject = null;
    stream.getTracks().forEach(track => track.stop());
    void audio.close();
    try { player.pauseVideo(); } catch { /* the player is already gone */ }
  }
}
