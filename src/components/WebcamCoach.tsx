import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, Award } from 'lucide-react';
import type { PoseLandmarker } from '@mediapipe/tasks-vision';
import type { ChoreoV1, LiveScoreFrame } from '../types/choreo';
import { loadPoseModel } from '../engine/poseModel';
import { bodyInFrame, coachTip, poseFromMediaPipe, scoreUserAgainstChoreo } from '../engine/scoring';

interface WebcamCoachProps {
  choreo: ChoreoV1;
  currentTimeRef: React.MutableRefObject<number>;
  isPlaying: boolean;
  onScoreUpdate: (score: LiveScoreFrame | null) => void;
  onSampleRecorded: (sample: LiveScoreFrame) => void;
  onFinishSession: () => void;
  onPracticingChange: (active: boolean) => void;
  stageMirrored: boolean;
}

const POSE_CONNECTIONS: [number, number][] = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
];

function limbColor(score: number): string {
  if (score >= 78) return '#34d399';
  if (score >= 55) return '#fbbf24';
  return '#fb7185';
}

const RATING: Record<string, string> = { perfect: 'Perfect', good: 'Good', miss: 'Keep trying' };

export const WebcamCoach: React.FC<WebcamCoachProps> = ({
  choreo,
  currentTimeRef,
  isPlaying,
  onScoreUpdate,
  onSampleRecorded,
  onFinishSession,
  onPracticingChange,
  stageMirrored,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const sessionRef = useRef<AbortController | null>(null);
  const lastSampleRef = useRef(0);

  const [active, setActive] = useState(false);
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [liveScore, setLiveScore] = useState<LiveScoreFrame | null>(null);
  const [cropped, setCropped] = useState(false);

  const stopCamera = useCallback(() => {
    sessionRef.current?.abort();
    sessionRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const canvas = canvasRef.current;
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    setLoading(null);
    setActive(false);
    setCropped(false);
    setLiveScore(null);
    onScoreUpdate(null);
    onPracticingChange(false);
    const model = landmarkerRef.current;
    landmarkerRef.current = null;
    model?.close();
  }, [onScoreUpdate, onPracticingChange]);

  useEffect(() => stopCamera, [stopCamera]);

  const startCamera = async () => {
    if (sessionRef.current) return;
    const session = new AbortController();
    sessionRef.current = session;
    const { signal } = session;
    setError(null);
    setLoading('Checking the local pose model…');
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Webcam API unavailable in this browser.');
      }
      setLoading('Waiting for camera access…');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      // Neither the permission dialog nor model creation accepts an AbortSignal.
      // Release their results even if the user has already closed Coach.
      const stopTracks = () => stream.getTracks().forEach(track => track.stop());
      if (signal.aborted) return stopTracks();
      signal.addEventListener('abort', stopTracks, { once: true });

      const [track] = stream.getVideoTracks();
      const disconnected = () => {
        stopCamera();
        setError('The camera disconnected. Reconnect it and start again.');
      };
      if (!track || track.readyState === 'ended') return disconnected();
      track.addEventListener('ended', disconnected, { once: true, signal });

      setLoading('Loading the body tracker…');
      const model = await loadPoseModel('lite').catch(() => {
        throw new Error('The body tracker could not start. Check the local model files and try again.');
      });
      if (signal.aborted) return model.close();
      landmarkerRef.current = model;

      const video = videoRef.current;
      if (!video) return stopCamera();
      video.srcObject = stream;
      await video.play();
      if (signal.aborted) return;
      setLoading(null);
      setActive(true);
      onPracticingChange(true);
    } catch (err) {
      if (signal.aborted) return;
      stopCamera();
      setError(err instanceof DOMException
        ? err.name === 'NotAllowedError' ? 'The camera is blocked here. Allow camera access for this page and start again.' : 'No free camera was found. Close other apps that use it.'
        : err instanceof Error ? err.message : 'Could not start the camera.');
    }
  };

  // Real-time pose tracking + skeleton drawing + beat-window scoring loop.
  useEffect(() => {
    if (!active) return;
    let raf = 0;

    const loop = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const landmarker = landmarkerRef.current;

      if (video && canvas && landmarker && video.readyState >= 2) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          ctx.clearRect(0, 0, w, h);

          // Mirror video draw like a studio mirror.
          ctx.save();
          ctx.scale(-1, 1);
          ctx.drawImage(video, -w, 0, w, h);
          ctx.restore();

          const nowMs = performance.now();
          let result;
          try {
            result = landmarker.detectForVideo(video, nowMs);
          } catch {
            stopCamera();
            setError('The body tracker stopped. Start the camera again to retry.');
            return;
          }
          const lm = result.landmarks?.[0];

          let frameScore = liveScore;
          if (nowMs - lastSampleRef.current >= 120) {
            lastSampleRef.current = nowMs;
            const whole = lm && bodyInFrame(lm);
            setCropped(!!lm && !whole);
            // World landmarks are in metres. Image coordinates stretch with the camera's shape.
            // A mirrored stage already shows the learner's own left on their left.
            const userPose = whole ? poseFromMediaPipe(result.worldLandmarks?.[0] ?? lm, !stageMirrored) : null;
            frameScore = userPose ? scoreUserAgainstChoreo(userPose, choreo, currentTimeRef.current) : null;
            setLiveScore(frameScore);
            onScoreUpdate(frameScore);
            if (frameScore && isPlaying) onSampleRecorded(frameScore);
          }

          if (lm) {
            const activeStroke = frameScore ? limbColor(frameScore.overall) : '#22d3ee';
            ctx.lineWidth = 3;
            ctx.strokeStyle = activeStroke;
            for (const [a, b] of POSE_CONNECTIONS) {
              const pa = lm[a];
              const pb = lm[b];
              if (!pa || !pb) continue;
              ctx.beginPath();
              ctx.moveTo((1 - pa.x) * w, pa.y * h);
              ctx.lineTo((1 - pb.x) * w, pb.y * h);
              ctx.stroke();
            }

            ctx.fillStyle = '#f8fafc';
            for (const idx of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
              const p = lm[idx];
              if (!p) continue;
              ctx.beginPath();
              ctx.arc((1 - p.x) * w, p.y * h, 4, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }
      raf = requestAnimationFrame(loop);
    };

    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [active, choreo, currentTimeRef, isPlaying, liveScore, onSampleRecorded, onScoreUpdate, stageMirrored, stopCamera]);

  return (
    <aside className="coach">
      <div className="coach-view">
        <video ref={videoRef} width={640} height={480} playsInline muted className="hidden" />
        <canvas ref={canvasRef} width={480} height={360} className={active ? 'block' : 'hidden'} />
        {loading ? <div className="coach-idle" role="status">{loading}</div> : !active && <div className="coach-idle">
          <Camera size={30} strokeWidth={1.6} />
          <p>Stand where the camera sees you from head to toe. The coach compares your arms and legs with the robot.</p>
          <p>The video stays in this browser, and the camera is off until you start it.</p>
        </div>}
        {liveScore && <div className="coach-score" style={{ color: limbColor(liveScore.overall) }}>
          <b>{liveScore.overall}%</b> {RATING[liveScore.rating] ?? liveScore.rating}
        </div>}
      </div>

      {error && <p role="alert" className="coach-error">{error}</p>}

      {active && <p role="status" className="coach-tip">
        {cropped ? 'Step back until your head and feet are both visible.' : liveScore ? coachTip(liveScore, !stageMirrored) : 'Stand where your whole body is visible.'}
      </p>}

      {/* Named for the learner's own sides */}
      {liveScore && <div className="limbs">
        {([
          ['Left arm', liveScore.limbScores[stageMirrored ? 'leftArm' : 'rightArm']],
          ['Right arm', liveScore.limbScores[stageMirrored ? 'rightArm' : 'leftArm']],
          ['Left leg', liveScore.limbScores[stageMirrored ? 'leftLeg' : 'rightLeg']],
          ['Right leg', liveScore.limbScores[stageMirrored ? 'rightLeg' : 'leftLeg']],
        ] as const).map(([label, val]) => <div key={label}>
          <span>{label}</span>
          <span className="bar"><i style={{ transform: `scaleX(${val / 100})`, backgroundColor: limbColor(val) }} /></span>
          <span>{val}%</span>
        </div>)}
      </div>}

      <div className="coach-actions">
        {loading ? <button type="button" onClick={stopCamera}>
          <CameraOff size={17} /> Cancel
        </button> : !active ? <button type="button" className="go" onClick={() => void startCamera()}>
          <Camera size={17} /> Start camera
        </button> : <>
          <button type="button" onClick={stopCamera}><CameraOff size={17} /> Stop</button>
          <button type="button" className="go" onClick={onFinishSession}><Award size={17} /> See report</button>
        </>}
      </div>
    </aside>
  );
};
