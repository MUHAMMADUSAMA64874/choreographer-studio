import { useEffect, useRef } from 'react';
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';

export type TrackView = { video: HTMLVideoElement; share: number; people?: NormalizedLandmark[][]; finish?: () => void };

const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]];

/** The clip with every tracked body drawn on it, so a poor clip is obvious early. */
export function VideoTracker({ video, share, people = [], finish }: TrackView) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const node = canvas.current;
    const pen = node?.getContext('2d');
    if (!node || !pen) return;
    const w = node.width = 640;
    const h = node.height = Math.round(640 * video.videoHeight / Math.max(1, video.videoWidth));
    pen.drawImage(video, 0, 0, w, h);
    pen.lineWidth = 5;
    pen.lineCap = 'round';
    pen.strokeStyle = '#ffc13d';
    pen.beginPath();
    for (const body of people) for (const [a, b] of BONES) {
      if ((body[a].visibility ?? 1) < .4 || (body[b].visibility ?? 1) < .4) continue;
      pen.moveTo(body[a].x * w, body[a].y * h);
      pen.lineTo(body[b].x * w, body[b].y * h);
    }
    pen.stroke();
  }, [video, share, people]);
  return <div className="video-tracker">
    <canvas ref={canvas} aria-label="The video with the tracked body" />
    <progress max={1} value={share} aria-label="Video read so far" />
    <p>{people.length > 1 ? `${people.length} people in the picture` : people.length ? 'Dancer found' : 'Looking for dancers'}, {Math.round(share * 100)}%</p>
    {finish && <button type="button" className="cancel-session" onClick={finish}>Finish here and use these steps</button>}
  </div>;
}
