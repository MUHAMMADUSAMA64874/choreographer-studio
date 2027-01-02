import type { NormalizedLandmark, PoseLandmarker } from '@mediapipe/tasks-vision';
import { createPlayClock } from './playClock';
import type { Picture } from './dancers';
import { createEye, playWhileSeen, SAMPLE_FPS } from './videoPose';
import type { YouTubeClock } from './youtube';

// Reads a dance from the video playing in this tab. The visitor shares the tab, the video plays once at normal
// speed, and only joint positions and the beat survive. No picture or sound is stored. A PC that could not look
// often enough sees the video a second time at half speed.

const RATE = 22050;
const ENOUGH = 11; // looks for each second of dance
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

export async function watchVideo({ stream, frame, player, duration, load, signal, onReady, onProgress, onSecondLook }: {
  stream: MediaStream; frame: Element; player: YouTubeClock; duration: number; signal: AbortSignal;
  /** Loads the tracker. The video cannot slow down, so a slow machine gets the light one. */
  load: (size: 'full' | 'lite', people: number) => Promise<PoseLandmarker>;
  onReady: (view: HTMLVideoElement) => void; onProgress: (share: number, people: NormalizedLandmark[][]) => void; onSecondLook: () => void;
}): Promise<{ seen: Picture[]; sound: Float32Array }> {
  const [picture] = stream.getVideoTracks();
  let model: PoseLandmarker | undefined;
  const heard: { at: number; block: Float32Array }[] = [];
  const view = document.createElement('video');
  const audio = new AudioContext({ sampleRate: RATE });
  const end = new AbortController();
  let timer = 0, next = 0, over = false;
  try {
    try {
      await (picture as MediaStreamTrack & { cropTo(target: object): Promise<void> }).cropTo(await cropTarget()!.fromElement(frame));
    } catch { throw new Error('A different tab was shared. Press Copy this dance again and choose This tab.'); }
    Object.assign(view, { muted: true, srcObject: new MediaStream([picture]) });
    await view.play();
    onReady(view);
    // The first looks compile the tracker. Do that before the music starts.
    let eye = createEye(model = await load('full', 4));
    const cost = async () => {
      let spent = 0;
      for (let i = 0; i < 6; i++) { const from = performance.now(); eye(view, 0); if (i > 2) spent += performance.now() - from; await soon(0); }
      return spent / 3;
    };
    if (await cost() > 1000 / SAMPLE_FPS * 1.5) {
      model.close();
      eye = createEye(model = await load('lite', 2));
      await cost();
    }
    signal.throwIfAborted();

    await audio.audioWorklet.addModule('/listen.js');
    await audio.resume();
    const ear = new AudioWorkletNode(audio, 'listen');
    ear.port.onmessage = ({ data }) => heard.push({ at: data.start, block: data.block });
    audio.createMediaStreamSource(new MediaStream(stream.getAudioTracks())).connect(ear).connect(audio.destination);
    const shift = performance.now() / 1000 - audio.currentTime;

    /** Play the video from start to end at this speed and write down everyone in it. */
    const watch = async (speed: number) => {
      let started = false;
      const clock = createPlayClock(), seen: Picture[] = [], pass = new AbortController();
      let last = 0;
      const look = (now: number, meta: VideoFrameCallbackMetadata) => {
        if (over) return;
        const at = (meta.captureTime ?? now) / 1000;
        if (at - last > .75 / SAMPLE_FPS / speed) {
          last = at;
          const { outlines, ...picture } = eye(view, at);
          seen.push(picture);
          onProgress(Math.min(1, player.getCurrentTime() / duration), outlines);
        }
        next = view.requestVideoFrameCallback(look);
      };
      next = view.requestVideoFrameCallback(look);
      player.setPlaybackRate(speed);
      player.seekTo(0, true);
      playWhileSeen(() => player.playVideo(), () => player.pauseVideo(), AbortSignal.any([end.signal, pass.signal]));
      await new Promise<void>((resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
        picture.addEventListener('ended', () => reject(new Error('Sharing stopped before the song ended. Start again and keep it on.')), { once: true });
        timer = window.setInterval(() => {
          const media = player.getCurrentTime(), state = player.getPlayerState();
          clock.feed(performance.now() / 1000 * speed, media, state === 1);
          started ||= state === 1 && media < duration / 2; // the player may still report the end of the last time
          if (started && (state === 0 || media > duration - .15)) resolve();
        }, 40);
      }).finally(() => { pass.abort(); clearInterval(timer); view.cancelVideoFrameCallback(next); });
      return { at: (now: number) => clock.at(now * speed), seen: seen.flatMap(picture => {
        const time = clock.at(picture.time * speed);
        return time === null ? [] : [{ ...picture, time, bodies: picture.bodies.map(body => ({ ...body, time })) }];
      }) };
    };
    let { at: mediaTime, seen } = await watch(1);
    await soon(.3); // the last block of sound
    ear.port.onmessage = null;
    const sound = new Float32Array(Math.round(duration * RATE));
    for (const { at, block } of heard) {
      const media = mediaTime(at + shift);
      if (media === null) continue;
      const start = Math.round(media * RATE);
      if (start < sound.length) sound.set(block.subarray(0, sound.length - start), start);
    }
    if (!sound.some(v => Math.abs(v) > .002)) throw new Error('No sound came from the video. Unmute it and start again.');
    if (seen.length / duration < ENOUGH && player.getAvailablePlaybackRates().includes(.5)) {
      onSecondLook();
      // The first look is complete. Keep it if the second one is stopped halfway.
      const again = await watch(.5).catch(error => { if (signal.aborted) throw error; return null; });
      if (again && again.seen.length > seen.length) seen = again.seen;
    }
    return { sound, seen };
  } finally {
    over = true;
    end.abort();
    clearInterval(timer);
    view.cancelVideoFrameCallback(next);
    view.srcObject = null;
    stream.getTracks().forEach(track => track.stop());
    model?.close();
    void audio.close();
    try { player.setPlaybackRate(1); player.pauseVideo(); } catch { /* the player is already gone */ }
  }
}
