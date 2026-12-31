import { useCallback, useEffect, useRef, useState } from 'react';
import type { ChoreoStep } from '../types/choreo';
import { loopPosition } from './beatClock';
import type { YouTubeClock } from './youtube';

// Local and embedded songs follow their players. Separate-tab practice and
// motion-only files use Studio's own elapsed time.
export function useTransport(src: string | null, duration: number, loop: ChoreoStep | undefined,
  video: YouTubeClock | null = null) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const currentTimeRef = useRef(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [speed, setActualSpeed] = useState(() => {
    try {
      const saved = Number(localStorage.getItem('choreo-speed'));
      return [0.25, 0.5, 0.75, 1].includes(saved) ? saved : 1;
    } catch {
      return 1;
    }
  });
  const pendingSeek = useRef<{time:number; until:number} | null>(null);
  const setSpeed = useCallback((value:number) => {
    if (video) {
      if (!video.getAvailablePlaybackRates().includes(value)) {
        setPlayError('This video does not support that speed.');
        return;
      }
      video.setPlaybackRate(value);
    } else setActualSpeed(value);
  }, [video]);

  useEffect(() => {
    try {
      localStorage.setItem('choreo-speed', String(speed));
    } catch { /* storage unavailable (private mode) */ }
  }, [speed]);
  const [isPlaying, setPlaying] = useState(false);
  const [playError, setPlayError] = useState('');
  const seek = useCallback((seconds: number) => {
    const t = Math.max(0, Math.min(duration, seconds));
    currentTimeRef.current = t;
    setCurrentTime(t);
    if (video) {
      pendingSeek.current = {time:t, until:performance.now()+1200};
      video.seekTo(t, true);
      return;
    }
    const audio = audioRef.current;
    if (audio && src) audio.currentTime = t;
  }, [duration, src, video]);

  const pause = useCallback(() => {
    if (video) video.pauseVideo();
    const audio = audioRef.current;
    if (audio && src) {
      audio.pause();
      currentTimeRef.current = audio.currentTime;
      setCurrentTime(audio.currentTime);
    } else if (!video) setCurrentTime(currentTimeRef.current);
    setPlaying(false);
  }, [src, video]);

  const play = useCallback(async () => {
    setPlayError('');
    if (video) {
      if (video.getPlayerState() === 0 || video.getCurrentTime() >= duration) seek(loop?.startSec ?? 0);
      video.playVideo();
      return;
    }
    if (!src) {
      if (currentTimeRef.current >= duration) seek(0);
      setPlaying(true);
      return;
    }
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.ended || audio.currentTime >= duration) seek(loop?.startSec ?? 0);
    audio.playbackRate = speed;
    try {
      await audio.play();
    } catch (error) {
      if ((error as Error).name === 'AbortError') return;
      setPlaying(false);
      setPlayError((error as Error).name === 'NotAllowedError'
        ? 'Press Play to start the song.' : 'Audio playback failed. Try uploading the song again.');
    }
  }, [src, speed, seek, duration, loop, video]);

  useEffect(() => {
    pendingSeek.current = null;
    if (video) setActualSpeed(video.getPlaybackRate() || 1);
  }, [video]);

  const onVideoState = useCallback((state: number) => {
    if (!video) return;
    setPlaying(state === 1);
    if (state === 1) setPlayError('');
    if (state === 0 && loop) {
      seek(loop.startSec);
      video.playVideo();
    } else if (state === 2 || state === 0) {
      const t = Math.min(duration, Math.max(0, video.getCurrentTime()));
      currentTimeRef.current = t;
      setCurrentTime(t);
    }
  }, [video, duration, loop, seek]);

  // Scrubbing the embedded player's own controls while paused also moves the robot.
  useEffect(() => {
    if (!video || isPlaying) return;
    const timer = window.setInterval(() => {
      if (video.getPlayerState() !== 2 || (pendingSeek.current?.until ?? 0) > performance.now()) return;
      const t = Math.min(duration, Math.max(0, video.getCurrentTime()));
      currentTimeRef.current = t;
      setCurrentTime(t);
    }, 160);
    return () => window.clearInterval(timer);
  }, [video, isPlaying, duration]);

  useEffect(() => {
    const el = audioRef.current;
    if (el) el.playbackRate = speed;
  }, [src, speed]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !src) return;
    const started = () => setPlaying(true);
    const stopped = () => {
      setPlaying(false);
      currentTimeRef.current = audio.currentTime;
      setCurrentTime(audio.currentTime);
    };
    const ended = () => {
      if (loop) { seek(loop.startSec); void play(); }
      else { seek(0); setPlaying(false); }
    };
    const failed = () => {
      setPlaying(false);
      setPlayError('Could not open this audio file. Try a different format.');
    };
    audio.addEventListener('play', started);
    audio.addEventListener('pause', stopped);
    audio.addEventListener('ended', ended);
    audio.addEventListener('error', failed);
    return () => {
      audio.removeEventListener('play', started);
      audio.removeEventListener('pause', stopped);
      audio.removeEventListener('ended', ended);
      audio.removeEventListener('error', failed);
    };
  }, [src, loop, play, seek]);

  useEffect(() => {
    if (!isPlaying) return;
    let id = 0;
    let previous = performance.now();
    let lastDraw = -Infinity;
    const tick = (now: number) => {
      const audio = audioRef.current;
      const time = video ? video.getCurrentTime() : src ? audio?.currentTime ?? currentTimeRef.current
        : currentTimeRef.current + Math.max(0, now - previous) / 1000 * speed;
      previous = now;
      if (video && pendingSeek.current) {
        const requested = pendingSeek.current;
        if (now < requested.until && Math.abs(time - requested.time) > .35) {
          id = requestAnimationFrame(tick);
          return;
        }
        pendingSeek.current = null;
      }
      if (loop && (time >= loop.endSec || time < loop.startSec) && !audio?.seeking) {
        seek(loopPosition(time, loop.startSec, loop.endSec));
      } else if (time >= duration && (!src || !audio?.ended)) {
        pause();
        seek(0);
        return;
      } else {
        currentTimeRef.current = time;
        if (now - lastDraw >= 1000 / 30) {
          setCurrentTime(time);
          lastDraw = now;
        }
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [duration, isPlaying, loop, speed, src, seek, pause, video]);
  return { audioRef, currentTimeRef, currentTime, isPlaying, speed, setSpeed, playError, setPlayError, play, pause, seek,
    onVideoState, onVideoRate: setActualSpeed };
}
