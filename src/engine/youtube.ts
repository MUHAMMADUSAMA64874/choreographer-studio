export interface YouTubeClock {
  getCurrentTime(): number;
  getDuration(): number;
  playVideo(): void;
  pauseVideo(): void;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  getPlaybackRate(): number;
  setPlaybackRate(rate: number): void;
  getPlayerState(): number;
  getAvailablePlaybackRates(): number[];
  getVideoData?(): { title?: string };
}

const videoHosts = new Set(['youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com']);
const validId = /^[a-zA-Z0-9_-]{11}$/;

export function parseYouTubeId(input: string): string | null {
  // Check the raw host and path to reject credentials, encoded host names
  // and traversal segments before URL normalization.
  const link = /^https:\/\/([a-z.-]+)(\/[^\s?#]*)(?:\?([^\s#]*))?(?:#\S*)?$/i.exec(input.trim());
  if (!link) return null;
  const host = link[1].toLowerCase();
  const path = link[2];
  const ids = new URLSearchParams(link[3]).getAll('v');
  if (host === 'youtu.be' || host === 'www.youtu.be') {
    return ids.length ? null : /^\/([\w-]{11})\/?$/.exec(path)?.[1] ?? null;
  }
  if (host === 'www.youtube-nocookie.com' || host === 'youtube-nocookie.com') {
    return ids.length ? null : /^\/embed\/([\w-]{11})\/?$/.exec(path)?.[1] ?? null;
  }
  if (!videoHosts.has(host)) return null;
  if (path === '/watch' || path === '/watch/') {
    return ids.length === 1 && validId.test(ids[0]) ? ids[0] : null;
  }
  return ids.length ? null : /^\/(?:shorts|embed|live|v)\/([\w-]{11})\/?$/.exec(path)?.[1] ?? null;
}

// External playback uses the same 5-second to 15-minute range as a linked song.
export function parseVideoDuration(input: string): number | null {
  const value = input.trim();
  const time = /^(\d{1,2}):([0-5]\d)$/.exec(value);
  const seconds = time ? Number(time[1]) * 60 + Number(time[2])
    : /^\d{1,3}$/.test(value) ? Number(value) : NaN;
  return seconds >= 5 && seconds <= 900 ? seconds : null;
}

export interface YouTubeHandlers {
  onReady(player: YouTubeClock): void;
  onState(state: number): void;
  onError(message: string): void;
  onRate(speed: number): void;
  onBlocked?(): void;
}

type Player = YouTubeClock & { destroy(): void };
interface YouTubeApi {
  Player: new (element: HTMLIFrameElement, options: {
    videoId: string;
    width: string;
    height: string;
    events: {
      onReady(event: { target: Player }): void;
      onStateChange(event: { data: number }): void;
      onPlaybackRateChange(event: { data: number }): void;
      onError(event: { data: number }): void;
      onAutoplayBlocked(): void;
    };
  }) => Player;
}

const apiUrl = 'https://www.youtube.com/iframe_api';
const referrerPolicy = 'strict-origin-when-cross-origin';
let pendingApi: Promise<YouTubeApi> | undefined;

function loadApi(): Promise<YouTubeApi> {
  const page = window as Window & { YT?: YouTubeApi; onYouTubeIframeAPIReady?: () => void };
  if (page.YT?.Player) return Promise.resolve(page.YT);
  if (pendingApi) return pendingApi;

  pendingApi = new Promise<YouTubeApi>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(`script[src="${apiUrl}"]`);
    const script = existing ?? document.createElement('script');
    const previous = page.onYouTubeIframeAPIReady;
    const timer = setTimeout(failed, 15_000);

    function reset() {
      clearTimeout(timer);
      script.removeEventListener('error', failed);
      if (page.onYouTubeIframeAPIReady === ready) page.onYouTubeIframeAPIReady = previous;
    }
    function failed() {
      reset();
      // A failed script cannot be loaded again by reattaching listeners.
      script.remove();
      reject(new Error('Could not load YouTube. Check your connection and allow YouTube scripts, then retry.'));
    }
    function ready() {
      if (page.YT?.Player) {
        reset();
        resolve(page.YT);
      } else failed();
      previous?.();
    }

    page.onYouTubeIframeAPIReady = ready;
    script.addEventListener('error', failed);
    if (!existing) {
      script.referrerPolicy = referrerPolicy;
      script.src = apiUrl;
      script.async = true;
      document.head.append(script);
    }
  }).finally(() => { pendingApi = undefined; });
  return pendingApi;
}

function playbackError(code: number): string {
  switch (code) {
    case 2: return 'YouTube rejected this video ID. Check the link.';
    case 5: return 'Your browser couldn’t play this video. Try again or use another browser.';
    case 100: return 'This video is private or unavailable. Check the link or choose another video.';
    case 101:
    case 150: return 'The video owner has disabled embedded playback. Play the song on YouTube or use a local file.';
    case 153: return 'YouTube couldn’t verify Studio (error 153). Check that your browser sends the site referrer.';
    default: return `YouTube playback failed (error ${code}). Try another video.`;
  }
}

export function connectYouTube(container: HTMLElement, videoId: string, handlers: () => YouTubeHandlers) {
  let disposed = false;
  let player: Player | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  function dispose() {
    if (disposed) return;
    disposed = true;
    clearTimeout(timer);
    player?.destroy();
    container.replaceChildren();
  }

  function fail(message: string) {
    if (disposed) return;
    dispose();
    handlers().onError(message);
  }

  async function mount() {
    const origin = window.location.origin;
    if (!validId.test(videoId)) throw new Error(playbackError(2));
    if (!/^https?:\/\//.test(origin)) {
      throw new Error('Open Studio through its local web server so YouTube can verify the site.');
    }
    const api = await loadApi();
    if (disposed) return;
    // Set identification and permissions *before* the first frame navigation.
    // Editing an iframe generated by the API would be too late for that request.
    const frame = document.createElement('iframe');
    frame.title = 'YouTube video player';
    frame.width = '100%';
    frame.height = '100%';
    frame.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
    frame.allowFullscreen = true;
    frame.referrerPolicy = referrerPolicy;
    const params = new URLSearchParams({ enablejsapi: '1', origin, playsinline: '1', controls: '1' });
    frame.src = 'https://www.youtube.com/embed/' + videoId + '?' + params;
    container.replaceChildren(frame);

    timer = setTimeout(() => fail('YouTube timed out. Check your connection and retry.'), 15_000);
    player = new api.Player(frame, {
      videoId, width: frame.width, height: frame.height,
      events: {
        onReady({ target }) {
          if (disposed) return;
          clearTimeout(timer);
          handlers().onReady(target);
        },
        onStateChange({ data }) { if (!disposed) handlers().onState(data); },
        onPlaybackRateChange({ data }) { if (!disposed) handlers().onRate(data); },
        onError({ data }) { fail(playbackError(data)); },
        onAutoplayBlocked() { if (!disposed) handlers().onBlocked?.(); },
      },
    });
  }

  mount().catch(error => fail(error instanceof Error ? error.message : 'Could not start the YouTube player.'));
  return dispose;
}
