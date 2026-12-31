import { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, SkipBack, SkipForward, Repeat, StepForward, Gauge } from 'lucide-react';
import type { ChoreoStep, ChoreoV1 } from '../types/choreo';
import type { previewGrid } from '../engine/beatClock';
import { formatBpm } from '../engine/format';
import { fmtTime } from './StepTimeline';

interface Props {
  choreo: ChoreoV1;
  activeStep: ChoreoStep | null;
  currentTime: number;
  speed: number;
  isPlaying: boolean;
  looped: boolean;
  firstBeat?: number;
  source: string;
  grid: ReturnType<typeof previewGrid> | null;
  onFirstBeat: () => void;
  onTogglePlay: () => void;
  onToggleLoop: () => void;
  onStep: (step: ChoreoStep) => void;
  onChangeSpeed: (speed: number) => void;
  onSeek: (time: number) => void;
}

function Waveform({choreo, currentTime, grid, activeStep, onSeek}: Pick<Props,'choreo'|'currentTime'|'grid'|'activeStep'|'onSeek'>) {
  const duration = Math.max(.001, choreo.meta.durationSec);
  const {energy, sections} = choreo.audio;
  const track = useRef<HTMLDivElement>(null);
  const [width,setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const progress = Math.min(100, 100*currentTime/duration) + '%';
  useEffect(() => {
    const observer = new ResizeObserver(entries => setWidth(Math.floor(entries[0].contentRect.width)));
    if (track.current) observer.observe(track.current);
    return () => observer.disconnect();
  }, []);

  // Aggregate once per resize. Only the clipping edge moves with the playhead.
  const bars = useMemo(() => {
    if (width < 1) return '';
    if (!energy.length) {
      // A link has count markers, never an invented waveform.
      const times = grid?.beats ?? choreo.audio.beats;
      const skip = times.length * 4 > width ? 4 : 1;
      return times.map((t,i) => i%skip ? '' : 'M'+(t*width/duration).toFixed(1)+(i%8 ? ' 17v12' : ' 9v28')).join('');
    }
    const n = Math.max(1, Math.floor(width / 3.5));
    const stride = energy.length / n;
    const segments: string[] = [];
    for (let i=0; i<n; i++) {
      let sum = 0, count = 0, peak = 0;
      for (let j=Math.floor(i*stride); j<Math.min(energy.length, Math.ceil((i+1)*stride)); j++) {
        sum += energy[j];
        peak = Math.max(peak, energy[j]);
        count++;
      }
      const h = Math.max(1, Math.round(21*Math.min(1, .64*sum/Math.max(1,count) + .36*peak)**1.65));
      segments.push('M'+((i+.5)*width/n).toFixed(1)+' '+(23-h)+'v'+(2*h));
    }
    return segments.join('');
  }, [energy, width, duration, grid, choreo.audio.beats]);

  const marks = useMemo(() => {
    if (!grid || !width) return '';
    const dense = grid.downbeats.length * 7 > width;
    const beats = grid.beats.length * 6 < width ? grid.beats : grid.downbeats;
    return beats.filter((_,i) => !dense || i % 4 === 0)
      .map(t => 'M'+(t*width/duration).toFixed(1)+' 0v7').join('');
  }, [grid, width, duration]);

  const labels = useMemo(() => {
    const spans: {start: number; end: number; name: string}[] = [];
    for (const section of sections) {
      const previous = spans.at(-1);
      if (previous?.name === section.label) previous.end = section.endSec;
      else spans.push({start:section.startSec, end:section.endSec, name:section.label});
    }
    return spans;
  }, [sections]);

  return <div className="track" ref={track}>
    <label htmlFor="timeline-scrub" className="timeline-label">
      <span className="sr-only">Timeline position</span>
      <span className="song-sections" aria-hidden="true">
        {labels.map(s => <span key={s.start} data-part={s.name} style={{left:100*s.start/duration+'%',width:100*(s.end-s.start)/duration+'%'}}>
          {(s.end-s.start)*width/duration>=52 && s.name}
        </span>)}
      </span>
    </label>
    {activeStep && <span className="now-step" aria-hidden="true"
      style={{left:100*activeStep.startSec/duration+'%',width:100*(activeStep.endSec-activeStep.startSec)/duration+'%'}} />}
    <div className="sound-wave" aria-hidden="true">
      <svg width="100%" height="46" preserveAspectRatio="none" viewBox={'0 0 '+Math.max(1,width)+' 46'}>
        <path d={bars} className="unplayed" />
        <path d={bars} className="played" style={{clipPath:'inset(0 '+(100-100*currentTime/duration)+'% 0 0)'}} />
        {grid && <path d={marks} className="beat-marks" />}
      </svg>
    </div>
    <span aria-hidden="true" className="playhead" style={{left: progress}} />
    {hover !== null && <span className="hover-time" aria-hidden="true"
      style={{left:'clamp(24px, '+100*hover+'%, calc(100% - 24px))'}}>{fmtTime(hover*duration)}</span>}
    <span className="sr-only" id="timeline-help">Use arrow keys to seek one second. Hold Shift to seek five seconds.</span>
    <input type="range" id="timeline-scrub" min="0" max={duration} step="0.01" value={currentTime}
      aria-describedby="timeline-help"
      aria-valuetext={fmtTime(currentTime)+' of '+fmtTime(duration)}
      onChange={e => onSeek(e.currentTarget.valueAsNumber)}
      onPointerMove={e => {
        const bounds = e.currentTarget.getBoundingClientRect();
        setHover(Math.max(0, Math.min(1,(e.clientX-bounds.left)/bounds.width)));
      }}
      onPointerLeave={() => setHover(null)}
      onPointerUp={() => setHover(null)}
      onKeyDown={e => {
        if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
        const forward = e.key === 'ArrowRight' || e.key === 'ArrowUp';
        if (!forward && e.key !== 'ArrowLeft' && e.key !== 'ArrowDown') return;
        e.preventDefault();
        const delta = (forward ? 1 : -1) * (e.shiftKey ? 5 : 1);
        onSeek(Math.max(0, Math.min(duration, currentTime + delta)));
      }} />
  </div>;
}

export function Transport({choreo, currentTime, grid, onSeek, isPlaying, activeStep, speed, looped,
  onTogglePlay, onStep, onChangeSpeed, onToggleLoop, source, firstBeat, onFirstBeat}: Props) {
  const index = activeStep ? choreo.steps.indexOf(activeStep) : -1;
  const prev = choreo.steps[Math.max(0,index-1)];
  const next = choreo.steps[index+1];
  const intro = firstBeat !== undefined && firstBeat > currentTime+.05;
  return <>
    <Waveform choreo={choreo} activeStep={activeStep} currentTime={currentTime} grid={grid} onSeek={onSeek} />
    <div className="transport">
      <div className="readings">
        <output className="timecode" htmlFor="timeline-scrub" aria-live="off">
          {fmtTime(currentTime)} <span>/ {fmtTime(choreo.meta.durationSec)}</span>
        </output>
        {intro && !grid ? <button type="button" title="Skip to the first beat" onClick={onFirstBeat} className="skip-intro">
          <StepForward size={14} /> First beat
        </button> : <span className="take-source">{grid ? formatBpm(grid.bpm)+' BPM' : source}</span>}
      </div>
      <div className="deck">
        <button type="button" className="transport-btn" aria-label="Previous step" title="Previous step" disabled={!prev}
          onClick={() => onStep(prev)}><SkipBack size={19} fill="currentColor" /></button>
        <button type="button" className="play" onClick={onTogglePlay}
          aria-label={isPlaying ? 'Pause choreography' : 'Play choreography'} title={isPlaying ? 'Pause' : 'Play'}>
          {isPlaying ? <Pause fill="currentColor" size={23} /> : <Play size={22} fill="currentColor" />}
        </button>
        <button type="button" className="transport-btn" aria-label="Next step" title="Next step" disabled={!next}
          onClick={() => onStep(next)}><SkipForward size={19} fill="currentColor" /></button>
      </div>
      <div className="play-options">
        <button type="button" className="loop-btn" aria-label="Loop step" aria-pressed={looped} title="Loop current step"
          onClick={onToggleLoop} disabled={!activeStep || !!grid}><Repeat size={17}/><span>Loop</span></button>
        <div className="speeds" role="group" aria-label="Playback speed">
          {[.25,.5,.75,1].map(s => <button type="button" key={s} aria-pressed={s===speed} onClick={() => onChangeSpeed(s)}>{s}×</button>)}
        </div>
        <label className="mobile-speed">
          <Gauge size={16} />{speed}×
          <select aria-label="Playback speed" value={speed} onChange={e => onChangeSpeed(Number(e.target.value))}>
            {[.25,.5,.75,1].map(s => <option key={s} value={s}>{s}×</option>)}
          </select>
        </label>
      </div>
    </div>
  </>;
}
