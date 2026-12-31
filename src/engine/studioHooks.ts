import { useEffect, useRef, useState, type Dispatch, type MutableRefObject, type RefObject, type SetStateAction } from 'react';

// Space toggles playback and Escape leaves focus mode, only while no dialog is open.
export function useShortcuts(deps: {
  disabled: boolean;
  focusStage: boolean;
  setFocusStage: Dispatch<SetStateAction<boolean>>;
  onTogglePlay: () => void;
}) {
  const { disabled, focusStage, setFocusStage, onTogglePlay } = deps;
  useEffect(() => {
    if (disabled) return;
    function shortcuts(event: KeyboardEvent) {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === 'Escape' && focusStage) setFocusStage(false);
      if (event.target !== document.body || event.code !== 'Space') return;
      event.preventDefault();
      if (!event.repeat) onTogglePlay();
    }
    window.addEventListener('keydown', shortcuts);
    return () => window.removeEventListener('keydown', shortcuts);
  }, [disabled, focusStage, setFocusStage, onTogglePlay]);
}

interface VideoExportDeps {
  audioUrl: string | null;
  audioRef: RefObject<HTMLAudioElement | null>;
  currentTimeRef: MutableRefObject<number>;
  durationSec: number;
  firstBeat: number | undefined;
  seekTo: (seconds: number) => void;
  play: () => Promise<void>;
  setStatusError: Dispatch<SetStateAction<string>>;
}

export function useVideoExport(deps: VideoExportDeps) {
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const exportChunks = useRef<Blob[]>([]);
  const exportTimer = useRef<number | undefined>(undefined);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioSrcRef = useRef<MediaElementAudioSourceNode | null>(null);
  useEffect(() => () => window.clearInterval(exportTimer.current), []);

  function stopExport() {
    window.clearInterval(exportTimer.current);
    if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop();
  }

  // Records the live 3D canvas (plus the local audio track) to a WebM download.
  // Recording runs in real time from the current playback position.
  async function toggleExport() {
    if (recording) { stopExport(); return; }
    const canvas = document.querySelector<HTMLCanvasElement>('.dance-frame canvas');
    if (!canvas || typeof MediaRecorder === 'undefined') {
      deps.setStatusError('Video export is not supported in this browser.');
      return;
    }
    const stream = canvas.captureStream(30);
    if (deps.audioUrl && deps.audioRef.current && window.AudioContext) {
      audioCtxRef.current ??= new window.AudioContext();
      const ctx = audioCtxRef.current;
      audioSrcRef.current ??= ctx.createMediaElementSource(deps.audioRef.current);
      audioSrcRef.current.connect(ctx.destination);
      await ctx.resume().catch(() => undefined);
      const dest = ctx.createMediaStreamDestination();
      audioSrcRef.current.connect(dest);
      dest.stream.getAudioTracks().forEach(track => stream.addTrack(track));
    }
    const mime = ['video/webm;codecs=vp9,opus', 'video/webm'].find(m => MediaRecorder.isTypeSupported(m));
    const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    exportChunks.current = [];
    recorder.ondataavailable = event => { if (event.data.size) exportChunks.current.push(event.data); };
    recorder.onstop = () => {
      setRecording(false);
      window.clearInterval(exportTimer.current);
      stream.getTracks().forEach(track => track.stop());
      const blob = new Blob(exportChunks.current, { type: recorder.mimeType || 'video/webm' });
      if (!blob.size) return;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'choreographer.webm';
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 4000);
    };
    recorderRef.current = recorder;
    if (deps.currentTimeRef.current < 0.1) deps.seekTo(deps.firstBeat ?? 0);
    recorder.start(1000);
    setRecording(true);
    void deps.play();
    exportTimer.current = window.setInterval(() => {
      if (deps.currentTimeRef.current >= deps.durationSec - 0.05 || deps.audioRef.current?.ended) stopExport();
    }, 250);
  }

  return { recording, toggleExport };
}
