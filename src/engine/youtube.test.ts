import { afterEach, describe, expect, it, vi } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { SongPicker } from '../components/SongPicker';
import { BeatVerifier } from '../components/BeatVerifier';
import { connectYouTube, parseVideoDuration, parseYouTubeId } from './youtube';

describe('YouTube video links', () => {
  const id = 'Az0_9-fGhIk';

  it.each([
    `https://www.youtube.com/watch?v=${id}&t=21`,
    `https://youtube.com/watch?list=PL123&v=${id}`,
    `https://music.youtube.com/watch?v=${id}&si=123`,
    `https://m.youtube.com/watch?v=${id}#t=43`,
    `https://youtube.com/shorts/${id}?feature=share`,
    `https://www.youtube.com/embed/${id}/?start=3`,
    `https://www.youtube-nocookie.com/embed/${id}?rel=0`,
    `https://youtube.com/live/${id}?feature=share`,
    `https://youtube.com/v/${id}`,
    `https://www.youtu.be/${id}`,
    `  https://YOUTU.BE/${id}?si=123  `,
  ])('keeps the case-sensitive video ID from %s', link => {
    expect(parseYouTubeId(link)).toBe(id);
  });

  it.each([
    '', id, `//youtu.be/${id}`, `http://youtu.be/${id}`,
    `https://evil-youtube.com/watch?v=${id}`,
    `https://youtube.com.example.org/watch?v=${id}`,
    `https://youtube-nocookie.com.example.org/embed/${id}`,
    `https://youtu.be@evil.com/${id}`,
    `https://evil.com@youtu.be/${id}`,
    `https://youtu.be:444/${id}`,
    `https://www.youtu%62e.com/watch?v=${id}`,
    `https://www.you\ntube.com/watch?v=${id}`,
    `https://www.youtube.com/channel/../watch?v=${id}`,
  ])('rejects unsafe or malformed origins and paths in %s', link => {
    expect(parseYouTubeId(link)).toBeNull();
  });

  it.each([
    'https://youtube.com/watch', 'https://youtu.be/1234567890',
    `https://www.youtube.com/watch?v=${id}x`,
    'https://youtube.com/watch?v=0123456789%2F',
    `https://www.youtube.com/watch?v=${id}&v=other123456`,
    `https://youtube.com/playlist?v=${id}`,
    `https://youtube.com/watch#v=${id}`,
    `https://youtu.be/${id}/extra`,
    `https://youtube.com/shorts/${id}.html`,
    `https://youtube.com/embed/${id}?v=other123456`,
    `https://youtube-nocookie.com/embed/${id}?v=${id}`,
    `https://youtube-nocookie.com/watch?v=${id}`,
    `https://youtube.com/live/${id}/extra`,
  ])('rejects missing, invalid, or ambiguous IDs in %s', link => {
    expect(parseYouTubeId(link)).toBeNull();
  });
});

describe('External YouTube timing', () => {
  it('retains the observed duration if the London Thumakda video blocks the player before metadata', () => {
    const choice = {id:'udra3Mfw2oo', title:'London Thumakda', bpm:140, offset:0};
    const markup = renderToStaticMarkup(createElement(SongPicker, {
      open:true, onClose:vi.fn(), onVideo:vi.fn(), onCopy:vi.fn(), onExternal:vi.fn(), onFile:vi.fn(),
      failedVideo:{choice,message:'Embedding disabled'},
    }));
    expect(markup).toContain('value="3:34"');
    expect(markup).toContain('Use local file');
  });

  it('offers tap tempo and metronome for a silent rehearsal without a video or audio element', () => {
    const markup = renderToStaticMarkup(createElement(BeatVerifier, {
      analysis: {
        songId: 'test', title: 'My song', filename: 'video', timingSource: 'manual', durationSec: 6,
        bpm: 120, beatOffsetSec: 0, beats: [0, .5, 1, 1.5], downbeats: [0], energy: [], energySampleRate: 0, sections: [],
      },
      audioRef: { current: null }, video: null, previewTimeRef: { current: .5 }, speed: .5,
      previewTime: .5, previewPlaying: true, verifiedBpm: 120, verifiedOffset: 0, isGenerating: false,
      onChangeBpm: vi.fn(), onChangeOffset: vi.fn(), onConfirmLocal: vi.fn(),
    }));
    expect(markup).toContain('Manual timing');
    expect(markup).toContain('2 of 4 beats');
    expect(markup).toContain('Metronome');
    expect(markup).toContain('Tap tempo');
  });

  it('reopens on the failed link, with timing, retry and local playback available', () => {
    const choice = { id: 'Az0_9-fGhIk', title: 'My song', bpm: 127.5, offset: 0.245 };
    const markup = renderToStaticMarkup(createElement(SongPicker, {
      open: true, onClose: vi.fn(), onVideo: vi.fn(), onCopy: vi.fn(), onExternal: vi.fn(), onFile: vi.fn(),
      failedVideo: { choice, message: 'Embedding disabled', duration: 205.25 },
    }));
    const videoPanel = markup.split('role="tabpanel"')[2];
    expect(videoPanel.split('>')[0]).not.toContain('hidden');
    expect(videoPanel).toContain('Embedding disabled');
    expect(videoPanel).toContain('href="https://www.youtube.com/watch?v=Az0_9-fGhIk"');
    expect(videoPanel).toContain('value="3:25"');
    expect(videoPanel).toContain('value="127.5"');
    expect(videoPanel).toContain('value="245"');
    expect(videoPanel).toContain('Retry video');
    expect(videoPanel).toContain('Use local file');
    expect(videoPanel).toContain('Build dance with manual timing');
    expect(videoPanel).not.toContain('<iframe');
  });

  it.each([
    ['0:05', 5], [' 03:25 ', 205], ['15:00', 900], ['205', 205], ['5', 5], ['900', 900],
  ] as const)('parses %s with the same duration limits as Studio', (input, expected) => {
    expect(parseVideoDuration(input)).toBe(expected);
  });

  it.each(['', '0:04', '4', '3:5', '1:60', '-1:40', '1:03:50', '3.25', '15:01', '901', '3e2', '3:20s'])(
    'rejects missing, ambiguous or out-of-range lengths in %s', input => {
      expect(parseVideoDuration(input)).toBeNull();
    });
});

describe('YouTube playback', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  // Supply the external API's event source, without loading third-party scripts.
  function setup() {
    vi.useFakeTimers();
    const players: Array<{
      onReady(event: { target: unknown }): void;
      onStateChange(event: { data: number }): void;
      onPlaybackRateChange(event: { data: number }): void;
      onError(event: { data: number }): void;
      onAutoplayBlocked(): void;
    }> = [];
    const frames: HTMLIFrameElement[] = [];
    class Player {
      constructor(frame: HTMLIFrameElement, options: { events: typeof players[number] }) {
        frames.push(frame);
        players.push(options.events);
      }
      destroy() {}
    }
    const page: { YT?: { Player: typeof Player }; location: { origin: string }; onYouTubeIframeAPIReady?: () => void } = {
      YT: { Player }, location: { origin: 'http://localhost:5173' },
    };
    const scripts: (EventTarget & { remove: () => void; src: string; referrerPolicy: string })[] = [];
    vi.stubGlobal('window', page);
    vi.stubGlobal('document', {
      createElement: (tag: string) => tag === 'iframe' ? {} : Object.assign(new EventTarget(), { remove: vi.fn() }),
      querySelector: () => null,
      head: { append: (script: typeof scripts[number]) => scripts.push(script) },
    });
    const container = { replaceChildren: vi.fn() };
    const received: unknown[] = [];
    const handlers = {
      onReady: (player: unknown) => received.push(player),
      onState: (state: number) => received.push(state),
      onRate: (rate: number) => received.push(rate),
      onError: (message: string) => received.push(message),
      onBlocked: () => received.push('blocked'),
    };
    const mount = () => connectYouTube(container as unknown as HTMLElement, 'Az0_9-fGhIk', () => handlers);
    return { mount, handlers, received, players, page, container, frames, scripts };
  }

  it('passes the real page origin and referrer policy to the iframe before API attachment', async () => {
    const { mount, container, frames } = setup();
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(0);
    const [frame] = frames;
    expect(container.replaceChildren).toHaveBeenCalledWith(frame);
    expect(frame.referrerPolicy).toBe('strict-origin-when-cross-origin');
    expect(frame.allow).toContain('autoplay');
    expect(frame.allowFullscreen).toBe(true);
    const src = new URL(frame.src);
    expect(src.origin).toBe('https://www.youtube.com');
    expect(src.pathname).toBe('/embed/Az0_9-fGhIk');
    expect(src.searchParams.get('origin')).toBe('http://localhost:5173');
    expect(src.searchParams.get('enablejsapi')).toBe('1');
    expect(src.searchParams.get('controls')).toBe('1');
    expect(src.searchParams.get('playsinline')).toBe('1');
    dispose();
    expect(container.replaceChildren).toHaveBeenLastCalledWith();
  });

  it('does not invent an origin when opened from a local file', async () => {
    const { mount, received, page, frames } = setup();
    page.location.origin = 'null';
    mount();
    await vi.runAllTimersAsync();
    expect(frames).toHaveLength(0);
    expect(received).toEqual([expect.stringMatching(/web server/i)]);
  });

  it.each(['timeout', 'network error'])('loads a fresh script on retry after a %s', async cause => {
    const { mount, page, scripts, players, received } = setup();
    const api = page.YT;
    page.YT = undefined;
    mount();
    expect(scripts[0].src).toBe('https://www.youtube.com/iframe_api');
    expect(scripts[0].referrerPolicy).toBe('strict-origin-when-cross-origin');
    if (cause === 'network error') scripts[0].dispatchEvent(new Event('error'));
    await vi.runAllTimersAsync();
    expect(scripts[0].remove).toHaveBeenCalledOnce();
    expect(received).toEqual([expect.stringMatching(/retry/i)]);
    const dispose = mount();
    expect(scripts).toHaveLength(2);
    page.YT = api;
    page.onYouTubeIframeAPIReady!();
    await vi.advanceTimersByTimeAsync(0);
    players[0].onReady({ target: {} });
    await vi.runAllTimersAsync();
    expect(received).toEqual([expect.any(String), {}]);
    dispose();
  });

  it('ignores callbacks from obsolete mounts and uses the current handlers for the active player', async () => {
    const { mount, handlers, received, players } = setup();
    const cancel = mount();
    cancel(); // Strict Mode replays effects before the API promise resolves.
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(0);
    const clock = {};
    const [active] = players;
    active.onReady({ target: clock });
    handlers.onState = state => received.push({ state });
    active.onStateChange({ data: 1 });
    active.onPlaybackRateChange({ data: 0.5 });
    await vi.runAllTimersAsync();
    dispose();
    active.onStateChange({ data: 0 });
    active.onError({ data: 100 });
    expect(received).toEqual([clock, { state: 1 }, 0.5]);
  });

  it.each([
    [101, /owner.*embed/i], [150, /owner.*embed/i], [153, /referrer/i],
    [100, /private or unavailable/i], [2, /link/i], [5, /browser/i],
  ] as const)('explains error %d once without a second timeout error', async (code, message) => {
    const { mount, received, players } = setup();
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(0);
    players[0].onError({ data: code });
    await vi.runAllTimersAsync();
    expect(received).toEqual([expect.stringMatching(message)]);
    dispose();
  });

  it('keeps the player connected when a browser requires a click to play', async () => {
    const { mount, received, players } = setup();
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(0);
    players[0].onReady({ target: {} });
    players[0].onAutoplayBlocked();
    players[0].onStateChange({ data: 1 });
    expect(received).toEqual([{}, 'blocked', 1]);
    dispose();
  });

  it('reports a stalled player and ignores a late ready event', async () => {
    const { mount, received, players } = setup();
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(30_000);
    players[0].onReady({ target: {} });
    expect(received).toEqual([expect.stringMatching(/timed out/i)]);
    dispose();
  });

  it('accepts a retry for the same video after a failure during playback', async () => {
    const { mount, received, players } = setup();
    mount();
    await vi.advanceTimersByTimeAsync(0);
    players[0].onReady({ target: {} });
    players[0].onError({ data: 5 });
    const dispose = mount();
    await vi.advanceTimersByTimeAsync(0);
    players[0].onError({ data: 100 });
    players[1].onReady({ target: {} });
    players[1].onStateChange({ data: 1 });
    await vi.runAllTimersAsync();
    expect(received).toEqual([{}, expect.stringMatching(/browser/i), {}, 1]);
    dispose();
  });
});
