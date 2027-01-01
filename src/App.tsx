import { type CSSProperties, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Upload, Camera, PanelRightClose, PanelRightOpen, FlipHorizontal2, Bone, X, FileInput, Clapperboard, Square, Activity, Palette } from 'lucide-react';
import type {
  AccuracyReport,
  AudioAnalysis,
  CameraPreset,
  ChoreoStep,
  ChoreoV1,
  LiveScoreFrame,
} from './types/choreo';
import { formatBpm, formatGenre, formatTitle } from './engine/format';
import { useTransport } from './engine/useTransport';
import { beatAt, previewGrid } from './engine/beatClock';
import { demoTrack } from './engine/audioClock';
import { BeatVerifier } from './components/BeatVerifier';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Pose, StepTimeline, moveLabel } from './components/StepTimeline';
import { Transport } from './components/Transport';
import { AccuracyReportDialog } from './components/AccuracyReportDialog';
import { SettingsDialog } from './components/SettingsDialog';
import { AudioPicker, SongPicker, type FailedVideo } from './components/SongPicker';
import { YouTubePlayer } from './components/YouTubePlayer';
import type { YouTubeClock } from './engine/youtube';
import { AiKeyDialog } from './components/AiKeyDialog';
import { motionOptions, warmUp } from './engine/studio';
import { isAdaptive, isFromVideo, isNeural, useSongLoading, type VideoSource } from './engine/useSongLoading';
import { MODES, type MotionMode, type MotionOptions } from './engine/motionMode';
import { VideoTracker, type TrackView } from './components/VideoTracker';
import { useShortcuts, useVideoExport } from './engine/studioHooks';

// Keep the 3D stage and pose model out of the first bundle; both load on demand.
const Stage3D = lazy(() => import('./components/Stage3D').then(module => ({ default: module.Stage3D })));
const WebcamCoach = lazy(() => import('./components/WebcamCoach').then(module => ({ default: module.WebcamCoach })));

const CAMERA_LABELS: { id: CameraPreset; label: string }[] = [
  { id: 'front', label: 'Front' },
  { id: 'back', label: 'Back' },
  { id: 'side', label: 'Side' },
  { id: 'orbit', label: '360°' },
];

const SOURCE = 'https://github.com/MUHAMMADUSAMA64874/choreographer-studio';
const SKINS = ['classic', 'signal', 'crimson'];

function stored<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function persist(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch { /* storage unavailable (private mode) */ }
}

// The practice routine shows while the visitor's last song is found.
export default function App() {
  const [demo, setDemo] = useState<ChoreoV1 | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    fetch('/demo.json')
      .then(reply => reply.json())
      .then(dance => { if (live) setDemo(dance); })
      .catch(() => { if (live) setFailed(true); });
    return () => { live = false; };
  }, []);
  if (failed) return <main className="stage-loading startup-failure">
    <p role="alert">Studio couldn't open the practice routine. Check your connection and try again.</p>
    <button className="tool" onClick={() => location.reload()}>Reload Studio</button>
  </main>;
  if (!demo) return <div className="stage-loading" role="status" style={{height: '100dvh'}}>Preparing Studio…</div>;
  return <Studio initialChoreo={demo} />;
}

function Studio({ initialChoreo }: { initialChoreo: ChoreoV1 }) {
  const [choreo, setChoreo] = useState<ChoreoV1>(() => initialChoreo);
  const [analysis, setAnalysis] = useState<AudioAnalysis | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [verifiedBpm, setVerifiedBpm] = useState(120);
  const [verifiedOffset, setVerifiedOffset] = useState(0);
  const [showVerifier, setShowVerifier] = useState(false);
  const [focusStage, setFocusStage] = useState(false);
  const panelRef = useRef<HTMLElement>(null);
  const coachButton = useRef<HTMLButtonElement>(null);
  const generationControl = useRef<HTMLElement | null>(null);
  const [busy, setBusy] = useState('Loading your last song…');
  useEffect(() => {
    if (!busy && generationControl.current) {
      const previous = generationControl.current;
      generationControl.current = null;
      if (document.activeElement === document.body && previous.isConnected) previous.focus();
    }
  }, [busy]);
  const [statusError, setStatusError] = useState('');
  const [mirror, setMirror] = useState(() => stored('choreo-mirror', false));
  const [showSkeleton, setShowSkeleton] = useState(() => stored('choreo-skeleton', false));
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>(() => {
    const saved = stored('choreo-camera', 'front' as CameraPreset);
    return CAMERA_LABELS.some(c => c.id === saved) ? saved : 'front';
  });
  const [skin, setSkin] = useState(() => {
    const saved = stored('choreo-skin', 'classic');
    return SKINS.includes(saved) ? saved : 'classic';
  });
  const [showSync, setShowSync] = useState(() => new URLSearchParams(window.location.search).get('syncTest') === '1');
  useEffect(() => {
    persist('choreo-mirror', mirror);
    persist('choreo-skeleton', showSkeleton);
    persist('choreo-camera', cameraPreset);
    persist('choreo-skin', skin);
  }, [mirror, showSkeleton, cameraPreset, skin]);
  const [loopStepId, setLoopStepId] = useState<string | null>(null);
  const [showCamera, setShowCamera] = useState(false);
  const [isPracticing, setIsPracticing] = useState(false);
  const [liveScore, setLiveScore] = useState<LiveScoreFrame | null>(null);
  const samplesRef = useRef<LiveScoreFrame[]>([]);
  const [report, setReport] = useState<AccuracyReport | null>(null);
  const [reportOpen, setReportOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [aiOpen, setAiOpen] = useState(false);
  // A dialog or progress overlay would make the camera's Stop button unreachable.
  const coachVisible = showCamera && !busy && !settingsOpen && !pickerOpen && !reportOpen && !aiOpen;
  useEffect(() => {
    if (showCamera && !coachVisible) {
      setShowCamera(false);
      setLiveScore(null);
      setIsPracticing(false);
    }
  }, [showCamera, coachVisible]);
  const [failedVideo, setFailedVideo] = useState<FailedVideo | null>(null);
  const [together, setTogether] = useState(() => stored('choreo-together', true));
  const [savedMix, setSavedMix] = useState<ChoreoV1 | null>(null);
  const [mode, setMode] = useState<MotionMode>(() => {
    const saved = stored('choreo-motion', 'auto' as MotionMode);
    return MODES.some(m => m.id === saved) ? saved : 'auto';
  });
  const [options, setOptions] = useState<MotionOptions>({ learnedSteps: 0 });
  const [tracking, setTracking] = useState<TrackView | null>(null);
  const [notice, setNotice] = useState('');
  async function refreshOptions(): Promise<MotionOptions | null> {
    try {
      const found = await motionOptions();
      setOptions(found);
      return found;
    } catch {
      return null; // The written planner needs no saved steps or account.
    }
  }
  const [video, setVideo] = useState<VideoSource | null>(null);
  const [opening, setOpening] = useState<VideoSource | null>(null);
  const [clock, setClock] = useState<YouTubeClock | null>(null);
  const openRequest = useRef<{ signal:AbortSignal; file?:File; stream?:MediaStream } | null>(null);
  const displayed = opening ?? video;
  const loop = choreo.steps.find(s => s.id === loopStepId);
  const { audioRef, currentTimeRef, currentTime, isPlaying, speed, setSpeed, play, pause, seek: handleSeek,
    playError, setPlayError, onVideoState, onVideoRate } = useTransport(audioUrl, choreo.meta.durationSec, loop, clock);
  const activeStep = useMemo(() => choreo.steps.find(s => currentTime >= s.startSec && currentTime < s.endSec)
    ?? (currentTime < (choreo.steps[0]?.startSec ?? 0) ? null : choreo.steps.at(-1) ?? null),
    [choreo.steps, currentTime]);
  const pending = useRef<AbortController | null>(null);
  const startOnLoad = useRef(false);
  const resumeAudioAt = useRef<number | null>(null);
  const { begin, install, loadSong, copyVideo, openVideo, openExternal, videoFailure, videoReady, regenerate, learnFromVideo, handleImportChoreoFile } =
    useSongLoading({
      choreo, analysis, audioUrl, busy, video, opening, displayed, mode, options, verifiedBpm, verifiedOffset, isPlaying,
      pending, openRequest, startOnLoad, resumeAudioAt, samplesRef, currentTimeRef,
      pause, play, handleSeek, onVideoState,
      setChoreo, setAnalysis, setAudioUrl, setVerifiedBpm, setVerifiedOffset,
      setLoopStepId, setLiveScore, setReport, setShowVerifier, setStatusError,
      setPlayError, setBusy, setSavedMix, setVideo, setClock, setOpening,
      setPickerOpen, setFailedVideo, setFocusStage, setShowCamera, setSettingsOpen,
      setTracking, setNotice, refreshOptions,
    });


  const editing = !!(showVerifier && analysis && !showCamera);
  function shuffle(next?: MotionMode) {
    const control = document.activeElement;
    if (control instanceof HTMLElement && control.matches(':focus-visible')) generationControl.current = control;
    void regenerate('shuffle', next);
  }
  const grid = useMemo(() => editing && analysis
    ? previewGrid(analysis, analysis.durationSec, verifiedBpm, verifiedOffset)
    : choreo.audio, [analysis, choreo.audio, editing, verifiedBpm, verifiedOffset]);
  const beat = beatAt(grid, currentTime);
  const answering = !!activeStep?.reply && beat.count >= 5 && currentTime >= (grid.downbeats[0] ?? 0);
  const firstBeat = grid.beats[0];
  // The reply on count 5 comes before the next step, so a learner always sees what is coming.
  const upcoming = choreo.steps.find(s => s.startSec > currentTime + .01);
  const replyNext = !!activeStep?.reply && !answering;
  const nextStep = replyNext ? activeStep : upcoming;
  const nextName = replyNext ? activeStep?.reply : upcoming && (upcoming.gesture ?? moveLabel(upcoming));
  const wait = replyNext ? 5 - Math.max(1, beat.count) : upcoming ? grid.beats.filter(t => t > currentTime + .01 && t < upcoming.startSec - .01).length + 1 : 0;
  const title = formatTitle(choreo.meta.title);
  const separate = !video && !audioUrl && analysis?.timingSource === 'manual';
  const source = choreo === initialChoreo ? 'Demo' : isFromVideo(choreo) ? 'From the video' : choreo.meta.planner === 'video-remix' ? 'Video remix' :
    choreo.meta.planner === 'cloud-ai' ? 'My AI' :
    isNeural(choreo) ? 'AI dance' : separate ? 'Manual, silent' : !audioUrl && !video ? 'Motion only' :
    video && analysis?.timingSource === 'manual' ? 'Manual' : 'Studio';

  useEffect(() => () => {
    if (audioUrl?.startsWith('blob:')) URL.revokeObjectURL(audioUrl);
  }, [audioUrl]);

  useEffect(() => {
    if (audioUrl && !clock && resumeAudioAt.current !== null) {
      handleSeek(resumeAudioAt.current);
      resumeAudioAt.current = null;
    }
  }, [audioUrl, clock, handleSeek]);

  useEffect(() => {
    if (!startOnLoad.current) return;
    startOnLoad.current = false;
    handleSeek(0);
    void play();
  }, [choreo, handleSeek, play]);

  const handleTogglePlay = () => {
    if (isPlaying) pause();
    else if (!busy && (!video || clock)) void play();
  };
  const handleSelectStep = (step: ChoreoStep, fromKeyboard = false) => {
    handleSeek(step.startSec);
    if (loopStepId) setLoopStepId(step.id);
    if (!fromKeyboard && window.matchMedia('(max-width: 820px)').matches) {
      window.scrollTo({top: 0});
    }
    if (!isPlaying && !busy) void play();
  };
  const handleToggleLoopStep = () => {
    if (loopStepId) setLoopStepId(null);
    else if (activeStep) {
      setLoopStepId(activeStep.id);
      handleSeek(activeStep.startSec);
    }
  };

  useEffect(() => {
    const demoUrl = URL.createObjectURL(demoTrack(choreo.audio.beats, choreo.meta.durationSec));
    setAudioUrl(demoUrl);
    const timer = window.setTimeout(() => void loadSong(), 0);
    // Once the stage is up, fetch the dance engine in the background.
    const warm = window.setTimeout(warmUp, 2500);
    return () => {
      clearTimeout(timer);
      clearTimeout(warm);
      URL.revokeObjectURL(demoUrl);
      pending.current?.abort();
    };
  }, []);

  function openSettings() {
    pause();
    setVerifiedBpm(choreo.audio.bpm);
    setVerifiedOffset(choreo.audio.beatOffsetSec);
    setStatusError('');
    setShowVerifier(false);
    setSettingsOpen(true);
  }

  const handleSampleRecorded = useCallback((sample: LiveScoreFrame) => {
    samplesRef.current.push(sample);
    if (samplesRef.current.length > 5000) {
      samplesRef.current.shift();
    }
  }, []);

  const handleFinishSession = async () => {
    pause();
    try {
      const { buildAccuracyReport } = await import('./engine/scoring');
      setReport(buildAccuracyReport(samplesRef.current, choreo.steps));
      setReportOpen(true);
    } catch {
      setStatusError('The practice report could not load. Check your connection and try again.');
    }
  };

  const handleRetryStep = (stepId: string) => {
    const step = choreo.steps.find((s) => s.id === stepId);
    if (!step) return;
    setLoopStepId(step.id);
    handleSeek(step.startSec);
    if (!isPlaying) handleTogglePlay();
  };

  function toggleCoach() {
    if (!showCamera) {
      setFocusStage(false);
      setShowVerifier(false);
      if (window.matchMedia('(max-width: 820px)').matches) {
        requestAnimationFrame(() => panelRef.current?.scrollIntoView({ block: 'start' }));
      }
    }
    if (showCamera) coachButton.current?.focus();
    setShowCamera(!showCamera);
    setLiveScore(null);
    setIsPracticing(false);
  }

  function openBeatCheck() {
    if (!analysis || busy || editing) return;
    setFocusStage(false);
    setLoopStepId(null);
    setVerifiedBpm(choreo.audio.bpm);
    setVerifiedOffset(choreo.audio.beatOffsetSec);
    setShowVerifier(true);
    if (window.matchMedia('(max-width: 820px)').matches) {
      requestAnimationFrame(() => window.scrollTo({top: 0}));
    }
  }

  /** Learn the other lead's steps, from the same moment in the song. */
  function swapDancer() {
    const { partner, ...current } = choreo;
    if (!partner || busy) return;
    const at = currentTimeRef.current;
    const next = { ...partner, partner: current };
    setShowCamera(false);
    setSavedMix(next);
    install(next, audioUrl, false);
    handleSeek(at);
  }

  const seekTo = (seconds: number) => {
    setLoopStepId(null);
    handleSeek(seconds);
  };
  const { recording, toggleExport } = useVideoExport({ audioUrl, audioRef, currentTimeRef, durationSec: choreo.meta.durationSec, firstBeat, seekTo, play, setStatusError });

  useShortcuts({ disabled: settingsOpen || reportOpen || pickerOpen || aiOpen || !!busy, focusStage, setFocusStage, onTogglePlay: handleTogglePlay });

  return (
    <div className={focusStage ? 'studio focus-stage' : 'studio'}>
      {!busy && <a className="skip-studio" href="#timeline-scrub">Skip to playback</a>}
      {!busy && !focusStage && <a className="skip-studio" href="#dance-controls">Skip to dance controls</a>}
      <audio ref={audioRef} src={audioUrl ?? undefined} preload="auto" />
      <header className="masthead">
        <h1 className="brand" aria-label="Choreographer Studio">
          <img src="/icon.svg" alt="" />Choreographer Studio
        </h1>
        <div className="song" title={choreo.meta.title}>
          <strong>{title}</strong>
          <span className="song-tempo">{formatBpm(choreo.audio.bpm)} BPM</span>
        </div>
        <div className="tools">
          <button ref={coachButton} type="button" className="tool coach-button" disabled={!!busy} onClick={toggleCoach} aria-pressed={coachVisible}
            title="Practice with the camera coach" aria-label="Camera coach">
            <Camera /> <span>Coach</span>
          </button>
          <button type="button" className="tool colab-button" disabled={!!busy}
            onClick={openSettings} aria-label="Songs and dance files"
            title="Open a saved song, or save and open dance files">
            <FileInput /> <span>Library</span>
          </button>
          <button type="button" className="tool" disabled={!!busy || (!!video && !recording)}
            onClick={() => void toggleExport()} aria-pressed={recording}
            aria-label={recording ? 'Stop recording' : 'Export video'}
            title={video ? 'Video export works with a local audio file' : recording ? 'Stop recording and download' : 'Record the 3D stage as video'}>
            {recording ? <Square /> : <Clapperboard />} <span>{recording ? 'Stop' : 'Export'}</span>
          </button>
          <button type="button" className="tool upload-button" disabled={!!busy}
            title="Open an MP3 or YouTube link" onClick={() => {pause(); setPickerOpen(true);}}>
            <Upload /> Add song
          </button>
        </div>
      </header>

      {(playError || (statusError && !settingsOpen)) && (
        <div role="alert" className="studio-error">
          <span>{playError || statusError}</span>
          <button type="button" onClick={() => { setStatusError(''); setPlayError(''); }}>Dismiss</button>
        </div>
      )}

      {notice && <div role="status" className="studio-notice">
        <span>{notice}</span><button type="button" onClick={() => setNotice('')}>Dismiss</button>
      </div>}

      <main className={editing ? 'workspace editing' : 'workspace'}>
        <section className="stage" aria-label="3D dance preview">
          <div className="stage-tools" inert={!!busy}>
            <div className="angles" role="group" aria-label="Camera angle">
              {CAMERA_LABELS.map(cam => (
                <button key={cam.id} type="button" onClick={() => setCameraPreset(cam.id)}
                  aria-pressed={cameraPreset === cam.id} title={cam.id === 'orbit' ? 'Drag the stage to rotate' : cam.label + ' view'}>
                  {cam.label}
                </button>
              ))}
            </div>
            <div className="stage-switches" role="group" aria-label="Stage display">
              <button type="button" aria-label="Mirror" aria-pressed={mirror} title="Mirror the dancer"
                onClick={() => setMirror(v => !v)}><FlipHorizontal2 /><span>Mirror</span></button>
              <button type="button" aria-label="Rig" aria-pressed={showSkeleton} title="Show the joint skeleton"
                onClick={() => setShowSkeleton(v => !v)}><Bone /><span>Rig</span></button>
              <button type="button" aria-label="Sync meter" aria-pressed={showSync} title="Show the beat sync readout"
                onClick={() => setShowSync(v => !v)}><Activity /><span>Sync</span></button>
              <button type="button" aria-label="Robot skin" title={`Robot skin: ${skin}`}
                onClick={() => setSkin(SKINS[(SKINS.indexOf(skin) + 1) % SKINS.length])}><Palette /><span>Skin</span></button>
              {!showCamera && !editing && !displayed && (
                <button type="button" className="focus-toggle" aria-label={focusStage ? 'Show steps' : 'Hide steps'}
                  title={focusStage ? 'Show steps' : 'Hide steps'} onClick={() => setFocusStage(v => !v)}>
                  {focusStage ? <PanelRightOpen /> : <PanelRightClose />}
                </button>
              )}
            </div>
          </div>
          <div className="dance-frame">
            <ErrorBoundary fallback={<div className="stage-loading" role="alert">The 3D stage could not start. Check that WebGL is enabled, then reload the page.</div>}>
              <Suspense fallback={<div className="stage-loading" role="status">Preparing the 3D stage…</div>}>
                <Stage3D choreo={choreo} currentTimeRef={currentTimeRef} mirror={mirror} showSkeleton={showSkeleton}
                  cameraPreset={cameraPreset} audioRef={audioRef} liveScore={liveScore} isPracticing={isPracticing}
                  skin={skin} showSync={showSync} partner={together ? choreo.partner : undefined} paused={!!tracking} />
              </Suspense>
            </ErrorBoundary>
            {/* This credit is the attribution required by the licence. Keep it visible. */}
            <a className="credit" href={SOURCE} target="_blank" rel="noreferrer">Choreographer Studio by Muhammad Usama</a>
          </div>
          <div className="stage-caption">
            <div className="current-move">
              {activeStep ? <>
                <div className="cue-label">Step {choreo.steps.indexOf(activeStep) + 1} of {choreo.steps.length}<span>{activeStep.section}</span></div>
                <h2 title={moveLabel(activeStep)}>{answering ? activeStep.reply : activeStep.gesture ?? moveLabel(activeStep)}</h2>
                {activeStep.footwork && <strong className="foot-cue">{activeStep.footwork}{activeStep.lead && `, ${activeStep.lead.toLowerCase()} foot leads`}</strong>}
                <p>{answering ? activeStep.replyCue : activeStep.callCue ?? activeStep.cue}</p>
              </> : <h2>Ready to start</h2>}
            </div>
            <div className="counter" role="group" aria-label="Eight-count beat display" data-beat={beat.count}>
              <div className="beat-strip">
                {Array.from({length:8}, (_, i) => (
                  <span key={i} aria-current={beat.count === i+1 ? 'true' : undefined}
                    className={beat.count === i+1 ? 'active' : beat.count > i+1 ? 'past' : ''}>{i+1}</span>
                ))}
              </div>
            </div>
            {nextStep && nextName && <div className="next-move">
              <div><small>{wait > 0 ? `Next in ${wait} ${wait === 1 ? 'count' : 'counts'}` : 'Next'}</small><strong title={nextName}>{nextName}</strong></div>
              <span className="pose-frame"><Pose motion={choreo.motion} step={nextStep} half={replyNext ? 'reply' : undefined} /></span>
            </div>}
          </div>
          {busy && !settingsOpen && <div className="progress-message">
            <div>
              {!tracking && <div className="count-loader" aria-hidden="true">{Array.from({length:8}, (_, i) => <i key={i} style={{'--i': i} as CSSProperties} />)}</div>}
              <span role="status">{busy}</span>
              {tracking && <VideoTracker {...tracking} />}
              <button type="button" className="cancel-session" onClick={()=>{
                pending.current?.abort();
                openRequest.current = null;
                setOpening(null);
                setBusy('');
                setTracking(null);
                setStatusError('Request cancelled.');
              }}>Cancel</button>
            </div>
          </div>}
        </section>

        <aside id="dance-controls" tabIndex={-1} ref={panelRef} className="inspector" aria-label="Dance controls">
          {displayed && <div className="video-dock">
            <YouTubePlayer key={displayed.key} videoId={displayed.id} onReady={videoReady}
              onState={s => { if (!opening && !busy) onVideoState(s); else if (s === 1 && clock) clock.pauseVideo(); }}
              onRate={onVideoRate} onError={videoFailure}
              onBlocked={() => setPlayError('Press Play inside YouTube to start playback.')} />
            {opening && <button type="button" className="cancel-video" onClick={() => videoFailure('')}>Cancel loading</button>}
          </div>}
          <div className="panel-body" inert={!!busy}>
          {coachVisible ? <>
            <div className="coach-heading">
              <h2>Camera coach</h2><button autoFocus type="button" className="tool" onClick={toggleCoach} aria-label="Close camera coach"><X /></button>
            </div>
            <div className="coach-panel">
              <ErrorBoundary fallback={<p className="coach-loading" role="alert">Camera coach could not start on this device.</p>}>
                <Suspense fallback={<p className="coach-loading" role="status">Loading the camera coach…</p>}>
                  <WebcamCoach choreo={choreo} currentTimeRef={currentTimeRef} isPlaying={isPlaying}
                    onScoreUpdate={setLiveScore} onSampleRecorded={handleSampleRecorded} onFinishSession={handleFinishSession} stageMirrored={mirror}
                    onPracticingChange={setIsPracticing} />
                </Suspense>
              </ErrorBoundary>
            </div>
          </> : <>
            {choreo === initialChoreo && !busy && <div className="song-reading demo-reading">
              <div className="reading-copy"><strong>Practice routine</strong><small>Add a song to copy the dance from its video.</small></div>
            </div>}
            {analysis && <div className="song-reading" role="group" aria-label="Music analysis">
              <div className="reading-copy">
                {analysis.timingSource === 'manual' ? <>
                  <strong>Timing only</strong>
                  <small>{video ? 'Use the same edit to detect mood and beats.' : 'Switch to local audio to detect mood and beats.'}</small>
                </> : isFromVideo(choreo) ? <>
                  <strong>Steps from the video</strong>
                  <small>{!activeStep?.id.startsWith('video-') ? 'The dancer was hidden here. Studio made this step.' : activeStep.cue}</small>
                </> : (isAdaptive(choreo) || isNeural(choreo)) && activeStep?.mood ? <>
                  <strong>{formatGenre(choreo.meta.genre || 'Mixed')}<span className="mood">{activeStep.mood}</span></strong>
                  <small>{choreo.meta.analysisSource === 'neural' ? 'Mood estimate, ' : 'Acoustic estimate, '}{activeStep.mood === 'Still' ? 'rest' : (activeStep.flow ?? 0) > .66 ? 'sustained' :
                      (activeStep.flow ?? 0) > .51 ? 'connected' : (activeStep.intensity ?? 0) > .67 ? 'sharp accents' : 'steady phrasing'}</small>
                </> : <>
                  <strong>Saved performance</strong>
                  <small>Choose New steps to follow the music.</small>
                </>}
              </div>
              {choreo.partner && <div className="dancers">
                <div role="group" aria-label="Dancer to learn">
                  {[choreo, choreo.partner].sort((a, b) => (a.meta.side ?? 0) - (b.meta.side ?? 0)).map(dance =>
                    <button key={dance.meta.id} type="button" disabled={!!busy} aria-pressed={dance === choreo}
                      onClick={() => { if (dance !== choreo) swapDancer(); }}>{dance.meta.dancer}</button>)}
                </div>
                <label><input type="checkbox" checked={together} onChange={e => { setTogether(e.target.checked); persist('choreo-together', e.target.checked); }} /> Show both on stage</label>
              </div>}
              {analysis.timingSource === 'manual' && !opening && <div className="audio-prompt">
                <AudioPicker compactLabel={video ? 'Attach audio' : 'Use local file'} onFile={file => {
                  if (!video) return void loadSong(file);
                  if (!clock) return setStatusError('Wait for YouTube to load or open the local file from Add song.');
                  const signal = begin('Listening for beats…');
                  void loadSong(file, { choice:{...video,file}, player:clock, duration:analysis.durationSec, signal });
                }} />
              </div>}
              {(isAdaptive(choreo) || isNeural(choreo)) && analysis.timingSource !== 'manual' && activeStep?.intensity !== undefined &&
                <div className="phrase-energy"><span>Energy</span>
                  <meter min="0" max="1" aria-label="Phrase energy" value={activeStep.intensity} />
                </div>}
              {savedMix && savedMix.meta.id !== choreo.meta.id && !(isFromVideo(savedMix) && isFromVideo(choreo)) &&
                <button type="button" title="Restore the saved dance and its timing" onClick={() => {
                  pause();
                  setShowVerifier(false);
                  setVerifiedBpm(savedMix.audio.bpm);
                  setVerifiedOffset(savedMix.audio.beatOffsetSec);
                  install(savedMix, audioUrl, false);
                }}>{isFromVideo(savedMix) ? 'Back to the video’s steps' : 'Saved'}</button>}
            </div>}
            {separate && analysis?.youtubeId && <div className="practice-source">
              <a href={'https://www.youtube.com/watch?v=' + analysis.youtubeId} target="_blank" rel="noreferrer">Open YouTube</a>
              <span>Start both tabs manually. Studio is silent.</span>
            </div>}
            <div className="panel-modes" role="group" aria-label="Dance tools">
              <button type="button" aria-pressed={!editing} onClick={() => setShowVerifier(false)}>
                Steps <span>{choreo.steps.length}</span>
              </button>
              <button type="button" disabled={!analysis} title={analysis ? 'Preview and edit beat timing' : 'Upload a song to edit beats'}
                aria-pressed={editing} onClick={openBeatCheck}>
                Beat check
              </button>
            </div>
            {editing && analysis ? (
              <BeatVerifier analysis={analysis} audioRef={audioRef} video={clock} previewTime={currentTime} previewPlaying={isPlaying}
                previewTimeRef={currentTimeRef} speed={speed}
                verifiedBpm={verifiedBpm} verifiedOffset={verifiedOffset} isGenerating={!!busy}
                onChangeBpm={setVerifiedBpm} onChangeOffset={setVerifiedOffset}
                onConfirmLocal={() => void regenerate('grid')} />
            ) : (
              <StepTimeline choreo={choreo} activeStep={activeStep} loopStepId={loopStepId} onSelectStep={handleSelectStep}
                isPlaying={isPlaying} canRegenerate={!!analysis} onRegenerate={() => shuffle()} mode={mode} options={options}
                manual={analysis?.timingSource === 'manual'}
                onAiKey={() => { pause(); setAiOpen(true); }}
                onMode={next => {
                  if (next === 'cloud' && !options.ai) { pause(); setAiOpen(true); return; }
                  setMode(next); persist('choreo-motion', next); shuffle(next);
                }} />
            )}
          </>}
          </div>
        </aside>

        <footer className="player" inert={!!busy} aria-label="Playback controls">
          <Transport choreo={choreo} activeStep={activeStep} currentTime={currentTime} isPlaying={isPlaying}
            onTogglePlay={handleTogglePlay} speed={speed} onChangeSpeed={setSpeed}
            looped={!!loopStepId} onToggleLoop={handleToggleLoopStep} onSeek={seekTo}
            onStep={step => { handleSeek(step.startSec); if (loopStepId) setLoopStepId(step.id); }}
            firstBeat={firstBeat} onFirstBeat={() => {
              seekTo(firstBeat);
              if (!isPlaying) void play();
              if (window.matchMedia('(max-width: 820px)').matches) window.scrollTo({top: 0});
            }}
            grid={editing ? grid : null} source={source} />
        </footer>
      </main>
      {aiOpen && <AiKeyDialog onClose={() => setAiOpen(false)}
        onSaved={() => {
          setAiOpen(false);
          setOptions(found => ({ ...found, ai: true }));
          setMode('cloud');
          persist('choreo-motion', 'cloud');
          setNotice('Your AI is ready. Press New steps to use it.');
        }}
        onForgotten={() => { setOptions(found => ({ ...found, ai: false })); if (mode === 'cloud') { setMode('adaptive'); persist('choreo-motion', 'adaptive'); } }} />}
      <SongPicker open={pickerOpen} onClose={() => {setPickerOpen(false); setFailedVideo(null);}}
        failedVideo={failedVideo} onExternal={openExternal}
        onFile={file => {setPickerOpen(false); setFailedVideo(null); void loadSong(file);}} onVideo={openVideo} onCopy={copyVideo}
        onLearn={file => void learnFromVideo(file)} />
      <AccuracyReportDialog
        open={reportOpen}
        report={report}
        onClose={() => setReportOpen(false)}
        onRetryStep={handleRetryStep}
      />

      <SettingsDialog
        open={settingsOpen}
        analysis={analysis}
        bpm={verifiedBpm}
        offset={verifiedOffset}
        dance={choreo}
        busy={busy}
        error={statusError}
        onImportChoreoFile={(f) => void handleImportChoreoFile(f)}
        onLoadSong={(songId, youtubeId) => {
          setSettingsOpen(false);
          if (youtubeId) openVideo({ id: youtubeId, title: '', bpm: 120, offset: 0 });
          else void loadSong(undefined, undefined, songId);
        }}
        onClose={() => {
          setSettingsOpen(false);
          if (busy) { pending.current?.abort(); setBusy(''); }
        }}
      />
    </div>
  );
}
