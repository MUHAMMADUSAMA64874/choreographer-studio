import { describe, expect, it, vi } from 'vitest';
import { encodeWav, evenFrames, playWhileSeen, trackVideo, trackingRate, videoFileError, type Tracked } from './videoPose';

const sample = (time: number, hipX = .5, torso = .25): Tracked => ({ time, hipX, torso, w: Array(132).fill(0) });

// The picture is sampled through a small canvas, which Node does not have.
vi.stubGlobal('document', { addEventListener: vi.fn(), createElement: () => ({ getContext: () => ({
  drawImage() {}, getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
}) }) });

function clip() {
  const controller = new AbortController();
  const video = Object.assign(new EventTarget(), {
    videoWidth: 32, videoHeight: 32, pause: vi.fn(), play: vi.fn(async () => {}),
    requestVideoFrameCallback: vi.fn((_fn: VideoFrameRequestCallback) => 8),
    cancelVideoFrameCallback: vi.fn(),
  });
  const model = { detectForVideo: vi.fn(() => ({ landmarks: [], worldLandmarks: [] })) };
  const run = () => trackVideo(video as unknown as HTMLVideoElement,
    model as unknown as Parameters<typeof trackVideo>[1], 10, controller.signal, vi.fn());
  return { run, controller, video, model };
}

it('finishes during tracker warmup without starting the clip', async () => {
  const { run, controller, video, model } = clip();
  model.detectForVideo.mockImplementationOnce(() => { controller.abort(); return { landmarks: [], worldLandmarks: [] }; });
  video.play.mockRejectedValueOnce(new Error('unexpected playback'));
  await expect(run()).resolves.toEqual([]);
  expect(video.play).not.toHaveBeenCalled();
});

it('cancels pending frames and ignores late callbacks when playback fails', async () => {
  const { run, video, controller, model } = clip();
  video.play.mockRejectedValueOnce(new Error('cannot play'));
  await expect(run()).rejects.toThrow('cannot play');
  expect(video.cancelVideoFrameCallback).toHaveBeenCalledWith(8);
  video.requestVideoFrameCallback.mock.calls[0][0](0, { mediaTime: 1 } as VideoFrameCallbackMetadata);
  controller.abort();
  expect(model.detectForVideo).toHaveBeenCalledTimes(4);
  expect(video.pause).toHaveBeenCalledTimes(1);
});

it('goes back for what a covered window missed', async () => {
  const { run, video } = clip();
  const media = Object.assign(video, { now: 0, ended: false });
  Object.defineProperty(media, 'currentTime', { get: () => media.now, set: time => { media.now = time; queueMicrotask(() => video.dispatchEvent(new Event('seeked'))); } });
  const result = run();
  await vi.waitFor(() => expect(video.requestVideoFrameCallback).toHaveBeenCalled());
  video.requestVideoFrameCallback.mock.calls[0][0](0, { mediaTime: .05 } as VideoFrameCallbackMetadata);
  video.requestVideoFrameCallback.mock.calls[1][0](0, { mediaTime: 3 } as VideoFrameCallbackMetadata);
  await vi.waitFor(() => expect(video.requestVideoFrameCallback).toHaveBeenCalledTimes(3));
  media.ended = true;
  video.dispatchEvent(new Event('ended'));
  const times = (await result).map(picture => picture.time);
  expect(times.length).toBeGreaterThan(145);
  expect(Math.max(...times.slice(1).map((time, i) => time - times[i]))).toBeLessThan(.08);
});

describe('dance video input', () => {
  it('keeps cut-aways empty and fills an even grid', () => {
    const seen = Array.from({ length: 60 }, (_, i) => i / 15).filter(t => t < 1 || t > 2).map(t => sample(t));
    const frames = evenFrames(seen, 4);
    expect(frames).toHaveLength(60);
    expect(frames[5]).not.toBeNull();
    expect(frames[22]).toBeNull();
    expect(frames[45]).not.toBeNull();
  });
  it('bridges the short gaps of a slow PC and still leaves a long one empty', () => {
    const frames = evenFrames([0, .25, .5, 2, 2.25].map(t => ({ ...sample(t), w: Array(132).fill(t) })), 2.5);
    expect(frames[2]!.w[0]).toBeCloseTo(2 / 15, 5);
    expect(frames[20]).toBeNull();
  });
  it('measures travel in body lengths, so distance from the camera does not matter', () => {
    const near = evenFrames(Array.from({ length: 30 }, (_, i) => sample(i / 15, .8, .4)), 2)[10]!.x;
    const far = evenFrames(Array.from({ length: 30 }, (_, i) => sample(i / 15, .4, .2)), 2)[10]!.x;
    expect(near).toBeCloseTo(far, 6);
  });
  it('slows the clip on a slow PC so no step is skipped', () => {
    expect(trackingRate(20)).toBe(1);
    expect(trackingRate(160)).toBeCloseTo(1 / 3, 5);
    expect(trackingRate(5000)).toBe(.1);
  });
  it('returns only empty frames when nobody is visible', () => {
    expect(evenFrames([], 2).every(f => f === null)).toBe(true);
  });
  it('writes a playable mono header', async () => {
    const view = new DataView(await encodeWav([new Float32Array([0, 1, -1]), new Float32Array([0, 1, -1])], 44100).arrayBuffer());
    expect(view.byteLength).toBe(50);
    expect(view.getUint32(24, true)).toBe(44100);
    expect(view.getInt16(46, true)).toBe(32767);
  });
  it('explains unsupported files', () => {
    expect(videoFileError({ name: 'a.mp3', size: 3 })).toMatch(/MP4/);
    expect(videoFileError({ name: 'a.MP4', size: 3 })).toBeNull();
  });
});

it('plays only while the tab shows, also when it starts hidden', () => {
  const page = Object.assign(new EventTarget(), { hidden: true });
  const show = (hidden: boolean) => { page.hidden = hidden; page.dispatchEvent(new Event('visibilitychange')); };
  vi.stubGlobal('document', page);
  const play = vi.fn(), pause = vi.fn(), end = new AbortController();
  playWhileSeen(play, pause, end.signal);
  expect(play).not.toHaveBeenCalled();
  show(false);
  expect(play).toHaveBeenCalledOnce();
  show(true);
  expect(pause).toHaveBeenCalledOnce();
  end.abort();
  show(false);
  expect(play).toHaveBeenCalledOnce();
  vi.unstubAllGlobals();
});
