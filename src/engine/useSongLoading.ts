import type { Dispatch, MutableRefObject, SetStateAction } from 'react';
import type { AudioAnalysis, ChoreoV1, LiveScoreFrame } from '../types/choreo';
import type { FailedVideo, VideoChoice } from '../components/SongPicker';
import type { YouTubeClock } from './youtube';
import { analyze, engineReady, warmUp, alreadyCopied, danceFromVideo, heardSong, importDance, makeDance, openSong, savedDance, youtubeSong } from './studio';
import { modeBlocked, requestStyle, videoSummary, type MotionMode, type MotionOptions, type VideoReport } from './motionMode';
import type { TrackView } from '../components/VideoTracker';
import { findDancers } from './dancers';
import { shareTab, watchVideo } from './watch';
import { soundtrack, trackVideo, evenFrames, SAMPLE_FPS } from './videoPose';

const PEOPLE = 4;

export type VideoSource = VideoChoice & { key: number; file?: File };

export const isAdaptive = (dance: ChoreoV1) => dance.meta.style === 'Music driven';
export const isNeural = (dance: ChoreoV1) => dance.meta.style === 'Neural motion';
export const isFromVideo = (dance: ChoreoV1) => dance.meta.style === 'From video';

export function newSeed(previous?: number) {
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  // Alternate the planner's gesture pools, including when the tempo is unchanged.
  return previous !== undefined && (previous & 1) === (seed & 1) ? (seed ^ 1) >>> 0 : seed;
}

interface SongLoadingDeps {
  choreo: ChoreoV1;
  analysis: AudioAnalysis | null;
  audioUrl: string | null;
  busy: string;
  video: VideoSource | null;
  opening: VideoSource | null;
  displayed: VideoSource | null;
  mode: MotionMode;
  options: MotionOptions;
  verifiedBpm: number;
  verifiedOffset: number;
  isPlaying: boolean;
  pending: MutableRefObject<AbortController | null>;
  openRequest: MutableRefObject<{ signal: AbortSignal; file?: File; stream?: MediaStream } | null>;
  startOnLoad: MutableRefObject<boolean>;
  resumeAudioAt: MutableRefObject<number | null>;
  samplesRef: MutableRefObject<LiveScoreFrame[]>;
  currentTimeRef: MutableRefObject<number>;
  pause: () => void;
  play: () => Promise<void>;
  handleSeek: (seconds: number) => void;
  onVideoState: (state: number) => void;
  setChoreo: Dispatch<SetStateAction<ChoreoV1>>;
  setAnalysis: Dispatch<SetStateAction<AudioAnalysis | null>>;
  setAudioUrl: Dispatch<SetStateAction<string | null>>;
  setVerifiedBpm: Dispatch<SetStateAction<number>>;
  setVerifiedOffset: Dispatch<SetStateAction<number>>;
  setLoopStepId: Dispatch<SetStateAction<string | null>>;
  setLiveScore: Dispatch<SetStateAction<LiveScoreFrame | null>>;
  setReport: Dispatch<SetStateAction<import('../types/choreo').AccuracyReport | null>>;
  setShowVerifier: Dispatch<SetStateAction<boolean>>;
  setStatusError: Dispatch<SetStateAction<string>>;
  setPlayError: Dispatch<SetStateAction<string>>;
  setBusy: Dispatch<SetStateAction<string>>;
  setSavedMix: Dispatch<SetStateAction<ChoreoV1 | null>>;
  setVideo: Dispatch<SetStateAction<VideoSource | null>>;
  setClock: Dispatch<SetStateAction<YouTubeClock | null>>;
  setOpening: Dispatch<SetStateAction<VideoSource | null>>;
  setPickerOpen: Dispatch<SetStateAction<boolean>>;
  setFailedVideo: Dispatch<SetStateAction<FailedVideo | null>>;
  setFocusStage: Dispatch<SetStateAction<boolean>>;
  setShowCamera: Dispatch<SetStateAction<boolean>>;
  setSettingsOpen: Dispatch<SetStateAction<boolean>>;
  setTracking: Dispatch<SetStateAction<TrackView | null>>;
  setNotice: Dispatch<SetStateAction<string>>;
  refreshOptions: () => Promise<MotionOptions | null>;
}

// Song loading, YouTube flow and take regeneration. Studio owns the state;
// this hook only coordinates the async work against it (fresh deps each render).
export function useSongLoading(deps: SongLoadingDeps) {
  function planDance(song: AudioAnalysis, bpm: number, beatOffsetSec: number, signal: AbortSignal, seed: number, mode: MotionMode) {
    return makeDance({ songId: song.songId, bpm, beatOffsetSec, seed, ...requestStyle(mode) }, signal);
  }

  function begin(message: string) {
    deps.pending.current?.abort();
    const controller = new AbortController();
    deps.pending.current = controller;
    deps.pause();
    deps.setBusy(message);
    deps.setStatusError('');
    deps.setPlayError('');
    deps.setNotice('');
    deps.setShowVerifier(false);
    return controller.signal;
  }

  function install(next: ChoreoV1, url: string | null, autoPlay: boolean) {
    deps.setLoopStepId(null);
    deps.samplesRef.current = [];
    deps.setLiveScore(null);
    deps.setReport(null);
    deps.handleSeek(0);
    deps.startOnLoad.current = autoPlay;
    deps.setAudioUrl(url);
    deps.setChoreo(next);
  }

  /** Copy the dance of a YouTube video. A video copied before opens at once. */
  async function copyVideo(choice: VideoChoice) {
    try {
      openVideo(choice, undefined, await alreadyCopied(choice.id).catch(() => false) ? undefined : await shareTab());
    } catch (err) {
      deps.setPickerOpen(false);
      deps.setStatusError((err as Error).message);
    }
  }

  function openVideo(choice:VideoChoice, file?:File, stream?:MediaStream) {
    deps.setPickerOpen(false);
    deps.setFailedVideo(null);
    deps.setFocusStage(false);
    deps.setShowCamera(false);
    const signal = begin('Opening YouTube…');
    deps.setClock(null);
    signal.addEventListener('abort', () => stream?.getTracks().forEach(track => track.stop()), { once: true });
    deps.openRequest.current = {signal,file,stream};
    deps.setOpening({...choice,key:Date.now(),file});
  }

  function openExternal(choice:VideoChoice, duration:number) {
    deps.setPickerOpen(false);
    deps.setFailedVideo(null);
    deps.setFocusStage(false);
    deps.setShowCamera(false);
    const signal = begin('Building the practice grid…');
    void loadSong(undefined, {choice:{...choice,key:Date.now()}, player:null, duration, signal});
  }

  function videoFailure(message:string) {
    if (deps.video && !deps.opening && deps.pending.current && deps.busy) {
      deps.pending.current.abort();
      deps.setBusy('');
    }
    if (deps.opening) {
      deps.pending.current?.abort();
      deps.openRequest.current = null;
      deps.setOpening(null);
      deps.setBusy('');
    } else {
      deps.onVideoState(-1);
      deps.setClock(null);
      deps.setVideo(null);
      if (deps.displayed?.file) {
        deps.resumeAudioAt.current = deps.currentTimeRef.current;
        deps.setAudioUrl(URL.createObjectURL(deps.displayed.file));
      }
    }
    if (message && deps.displayed) {
      deps.setFailedVideo({choice:deps.displayed, file:deps.displayed.file, message,
        duration:deps.opening ? undefined : deps.analysis?.durationSec});
      deps.setPickerOpen(true);
    }
  }

  async function videoReady(player:YouTubeClock) {
    const request = deps.openRequest.current;
    if (!deps.opening || !request) {
      deps.setClock(player);
      if (deps.currentTimeRef.current > 0) player.seekTo(deps.currentTimeRef.current, true);
      return;
    }
    const limit = performance.now() + 20000;
    // Some players only expose metadata after a user starts playback.
    while (!request.signal.aborted && !player.getDuration() && performance.now() < limit) {
      deps.setBusy('Press Play inside YouTube to load the video length.');
      await new Promise(resolve => setTimeout(resolve, 200));
    }
    if (request.signal.aborted) return;
    const duration = player.getDuration();
    if (player.getPlayerState() === 1) player.pauseVideo();
    if (!Number.isFinite(duration) || duration < 5 || duration > 900) {
      videoFailure(!duration ? 'YouTube did not provide a duration. Retry playback or enter the length below.' :
        'Choose a video between 5 seconds and 15 minutes, or use an MP3.');
      return;
    }
    if (request.stream) return watchDance(request.stream, deps.opening, player, duration, request.signal);
    await loadSong(request.file, { choice:deps.opening, player, duration, signal:request.signal });
  }

  // Keep the last working dance until the replacement source and motion both succeed.
  async function loadSong(file?: File, link?:{choice:VideoSource; player:YouTubeClock|null; duration:number; signal:AbortSignal}, savedId?: string) {
    const signal = link?.signal ?? begin(file ? 'Listening for beats…' : 'Loading your last song…');
    try {
      const startup = !file && !link && !savedId;
      if (file) listening('', signal);
      else if (link) deps.setBusy('Building the practice grid…');
      const [found, initialOptions] = await Promise.all([
        file ? analyze(file, signal, link?.duration) : link ? youtubeSong(link.choice, link.duration) : openSong(savedId),
        // The first render still has the default options.
        startup ? deps.refreshOptions() : null,
      ]);
      const options = initialOptions ?? deps.options;
      if (signal.aborted || !found) return;
      const data: AudioAnalysis & { audioUrl?: string } = found;
      deps.setBusy('Checking saved choreography…');
      const cached = await savedDance(data.songId);
      if (signal.aborted) return;
      const previous = cached && data.timingSource === 'manual' &&
        (Math.abs(cached.audio.bpm-data.bpm) > .001 || Math.abs(cached.audio.beatOffsetSec-data.beatOffsetSec) > .001) ? null : cached;
      const restore = previous && (isAdaptive(previous) || isFromVideo(previous)) && !file && (!link || data.timingSource !== 'manual');
      if (!restore) deps.setBusy(data.timingSource === 'manual'
        ? 'Building a timing-only rehearsal…' : 'Listening for mood and rhythm across the whole track…');
      const oldSeed = data.songId === deps.analysis?.songId ? deps.choreo.meta.seed : previous?.meta.seed;
      const generated = (restore ? previous :
        await planDance(data, data.bpm, data.beatOffsetSec, signal, newSeed(oldSeed),
          // Opening Studio must not spend the user's AI credit.
          startup && usable(data, options) === 'cloud' ? 'adaptive' : usable(data, options)));
      if (signal.aborted) return;
      const url = link ? null : file ? URL.createObjectURL(file) : data.audioUrl;
      if (!url && !link) throw new Error('The saved song is missing.');
      if (link?.player && link.player.getCurrentTime() > 0) {
        link.player.seekTo(0,true);
        link.player.pauseVideo();
      }
      deps.setSavedMix(previous);
      deps.setVideo(link?.player ? link.choice : null);
      deps.setClock(link?.player ?? null);
      deps.setAnalysis(data);
      deps.setVerifiedBpm(generated.audio.bpm);
      deps.setVerifiedOffset(generated.audio.beatOffsetSec);
      install(generated, url ?? null, Boolean(file && !link));
      if (link && data.timingSource === 'manual') deps.setShowVerifier(true);
    } catch (err) {
      if (!signal.aborted) deps.setStatusError(err instanceof Error ? err.message : 'Could not load the song.');
    } finally {
      if (!signal.aborted) {
        if (link) { deps.openRequest.current = null; deps.setOpening(null); }
        deps.setBusy('');
      }
    }
  }

  // Timing-only tracks use the written planner.
  function usable(song: AudioAnalysis, options = deps.options, mode = deps.mode): MotionMode {
    return modeBlocked(mode, options, song.timingSource === 'manual') ? 'adaptive' : mode;
  }

  /** The first song of a new visitor waits for the engine. Say so, or a slow line looks like a fault. */
  function listening(label: string, signal: AbortSignal) {
    if (engineReady()) return deps.setBusy(label + 'Listening for beats…');
    deps.setBusy(label + 'Downloading the dance engine. On a slow connection this takes a few minutes, once.');
    void warmUp().then(() => { if (!signal.aborted) deps.setBusy(now => now.includes('dance engine') ? label + 'Listening for beats…' : now); });
  }

  const trackerShare = (label: string) => (share: number) =>
    deps.setBusy(`${label}Downloading the body tracker, ${Math.round(share * 100)}%. Next time it is already here.`);

  /** Everyone's steps, one list per lead dancer. */
  const perDancer = (seen: Parameters<typeof findDancers>[0], seconds: number) => {
    const dancers = findDancers(seen);
    if (!dancers.length) throw new Error('No dancer was visible. Choose a video where the dancers fill more of the picture.');
    return dancers.map(({ label, side, samples }) => ({ label, side, frames: evenFrames(samples, seconds) }));
  };

  type Learned = { dance: ChoreoV1; report: VideoReport };

  // One clip. The caller owns the busy state, so a batch can carry on after a bad clip.
  async function learnClip(file: File, signal: AbortSignal, label: string) {
    const stop = new AbortController();
    const url = URL.createObjectURL(file);
    const video = document.createElement('video');
    let model: import('@mediapipe/tasks-vision').PoseLandmarker | null = null;
    try {
      deps.setBusy(label + 'Checking the body tracker…');
      const { loadPoseModel } = await import('./poseModel');
      signal.throwIfAborted();
      const audio = await soundtrack(file);
      signal.throwIfAborted();
      deps.setBusy(label + 'Loading the body tracker…');
      model = await loadPoseModel('full', PEOPLE, trackerShare(label)).catch(() => {
        throw new Error('The body tracker could not load. Check your internet connection and try again.');
      });
      signal.throwIfAborted();
      await new Promise<void>((resolve, reject) => {
        const cancel = () => reject(signal.reason);
        signal.addEventListener('abort', cancel, { once: true });
        video.onloadeddata = () => { signal.removeEventListener('abort', cancel); resolve(); };
        video.onerror = () => {
          signal.removeEventListener('abort', cancel);
          reject(new Error('This browser cannot play that video. Try an MP4 file.'));
        };
        Object.assign(video, { muted: true, playsInline: true, preload: 'auto', src: url });
      });
      signal.throwIfAborted();
      deps.setBusy(label + 'Following the dancers. Keep this tab open.');
      deps.setTracking({ video, share: 0, finish: () => stop.abort() });
      const seen = await trackVideo(video, model, video.duration, AbortSignal.any([signal, stop.signal]),
        (share, people) => deps.setTracking(view => view?.video === video ? { ...view, share, people } : view));
      deps.setTracking(view => view?.video === video ? null : view);
      signal.throwIfAborted();
      listening(label, signal);
      // Only save audio after the tracker has returned samples.
      const data = await analyze(audio, signal);
      signal.throwIfAborted();
      deps.setBusy(label + 'Teaching the steps to the robot…');
      const { dance, report } = await danceFromVideo(
        { songId: data.songId, sampleFps: SAMPLE_FPS, seed: newSeed(), dancers: perDancer(seen, data.durationSec) }, signal) as Learned;
      signal.throwIfAborted();
      return { data, dance, report, audio };
    } finally {
      video.onloadeddata = video.onerror = null;
      video.pause();
      video.removeAttribute('src');
      URL.revokeObjectURL(url);
      model?.close();
      deps.setTracking(view => view?.video === video ? null : view);
    }
  }

  async function watchDance(stream: MediaStream, choice: VideoSource, player: YouTubeClock, duration: number, signal: AbortSignal) {
    try {
      deps.setBusy('Loading the body tracker…');
      const { loadPoseModel } = await import('./poseModel');
      const load: typeof loadPoseModel = (size, people) => loadPoseModel(size, people, trackerShare('')).catch(() => {
        throw new Error('The body tracker could not load. Check your internet connection and try again.');
      });
      signal.throwIfAborted();
      const { seen, sound } = await watchVideo({
        stream, player, duration, load, signal, frame: document.querySelector('.video-dock .youtube-player')!,
        onReady: video => {
          deps.setBusy('Copying the steps while the video plays once. Keep this tab in front.');
          deps.setTracking({ video, share: 0 });
        },
        onProgress: (share, people) => deps.setTracking(view => view && { ...view, share, people }),
        onSecondLook: () => deps.setBusy('Your computer needs a slower look. The video plays once more at half speed. Keep this tab in front.'),
      });
      deps.setTracking(null);
      listening('', signal);
      const data = await heardSong(choice.id, player.getVideoData?.().title || choice.title, sound, signal);
      deps.setBusy('Teaching the steps to the robot…');
      const { dance, report } = await danceFromVideo(
        { songId: data.songId, sampleFps: SAMPLE_FPS, seed: newSeed(), dancers: perDancer(seen, data.durationSec) }, signal) as Learned;
      signal.throwIfAborted();
      player.seekTo(0, true);
      player.pauseVideo();
      deps.setSavedMix(dance);
      deps.setVideo(choice);
      deps.setClock(player);
      deps.setAnalysis(data);
      deps.setVerifiedBpm(dance.audio.bpm);
      deps.setVerifiedOffset(dance.audio.beatOffsetSec);
      install(dance, null, false);
      deps.setNotice(learnedNotice([report]));
    } catch (err) {
      if (!signal.aborted) deps.setStatusError(err instanceof Error ? err.message : 'Could not copy this dance.');
    } finally {
      stream.getTracks().forEach(track => track.stop());
      void deps.refreshOptions();
      if (!signal.aborted) {
        deps.setTracking(null);
        deps.openRequest.current = null;
        deps.setOpening(null);
        deps.setBusy('');
      }
    }
  }

  const learnedNotice = (reports: VideoReport[]) => 'Press Play to watch, or Coach to learn it with your camera. ' + videoSummary(reports);

  async function learnFromVideo(files: File[]) {
    const signal = begin('Reading the soundtrack…');
    deps.setPickerOpen(false);
    deps.setFocusStage(false);
    let last: Awaited<ReturnType<typeof learnClip>> | null = null;
    const reports: VideoReport[] = [];
    const failed: string[] = [];
    try {
      for (const [index, file] of files.entries()) {
        try {
          last = await learnClip(file, signal, files.length > 1 ? `Video ${index + 1} of ${files.length}. ` : '');
          reports.push(last.report);
        } catch (err) {
          if (signal.aborted) return;
          const reason = err instanceof Error ? err.message : 'Could not read this video.';
          failed.push(files.length > 1 ? `${file.name}: ${reason}` : reason);
        }
      }
      if (last) {
        const { data, dance, audio } = last;
        deps.setVideo(null);
        deps.setClock(null);
        deps.setAnalysis(data);
        deps.setSavedMix(dance);
        deps.setVerifiedBpm(dance.audio.bpm);
        deps.setVerifiedOffset(dance.audio.beatOffsetSec);
        install(dance, URL.createObjectURL(audio), false);
        deps.setNotice(learnedNotice(reports));
      }
      if (failed.length) deps.setStatusError(failed.join(' '));
    } finally {
      void deps.refreshOptions();
      if (!signal.aborted) deps.setBusy('');
    }
  }

  async function regenerate(mode: 'grid' | 'shuffle', chosen?: MotionMode) {
    if (!deps.analysis || deps.busy) return;
    const switching = mode === 'shuffle';
    const resumeAt = deps.currentTimeRef.current;
    const bpm = switching ? deps.choreo.audio.bpm : deps.verifiedBpm;
    const offset = switching ? deps.choreo.audio.beatOffsetSec : deps.verifiedOffset;
    const signal = begin(switching && usable(deps.analysis, deps.options, chosen) === 'cloud' ? 'Your AI is choosing the steps…' : 'Matching steps to the music…');
    try {
      const seed = mode === 'grid' ? deps.choreo.meta.seed : newSeed(deps.choreo.meta.seed);
      const next = await planDance(deps.analysis, bpm, offset, signal, seed, usable(deps.analysis, deps.options, chosen));
      if (!signal.aborted) {
        deps.setSettingsOpen(false);
        deps.setVerifiedBpm(bpm);
        deps.setVerifiedOffset(offset);
        install(next, deps.audioUrl, mode === 'grid');
        if (switching) {
          deps.handleSeek(resumeAt);
          if (deps.isPlaying) void deps.play();
          if (window.matchMedia('(max-width: 820px)').matches) window.scrollTo({top: 0});
        }
      }
    } catch (err) {
      if (!signal.aborted) {
        deps.setStatusError(err instanceof Error ? err.message : 'Could not generate steps.');
        if (mode === 'grid') deps.setShowVerifier(true);
      }
    } finally {
      if (!signal.aborted) deps.setBusy('');
    }
  }

  async function handleImportChoreoFile(file: File) {
    if (deps.busy) return;
    const signal = begin('Checking the song and all motion frames…');
    try {
      const { dance, paired } = await importDance(file, deps.analysis?.songId);
      if (signal.aborted) return;
      if (!paired) { deps.setAnalysis(null); deps.setVideo(null); deps.setClock(null); deps.setSavedMix(null); }
      else deps.setSavedMix(dance);
      deps.setVerifiedBpm(dance.audio.bpm);
      deps.setVerifiedOffset(dance.audio.beatOffsetSec);
      install(dance, paired ? deps.audioUrl : null, false);
      deps.setSettingsOpen(false);
    } catch (err) {
      if (!signal.aborted) deps.setStatusError(err instanceof Error ? err.message : 'Could not import this dance.');
    } finally {
      if (!signal.aborted) deps.setBusy('');
    }
  }

  return { begin, install, loadSong, copyVideo, openVideo, openExternal, videoFailure, videoReady, regenerate, learnFromVideo, handleImportChoreoFile };
}
