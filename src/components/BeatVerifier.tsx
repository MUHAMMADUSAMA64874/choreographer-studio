import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Minus, Plus } from 'lucide-react';
import type { AudioAnalysis } from '../types/choreo';
import { beatAt, indexAt, previewGrid } from '../engine/beatClock';
import { followBeatGrid, metronome, tappedTiming } from '../engine/audioClock';
import { boundedTiming, formatBpm } from '../engine/format';
import type { YouTubeClock } from '../engine/youtube';
import './BeatVerifier.css';

interface BeatVerifierProps {
  analysis: AudioAnalysis;
  video: YouTubeClock | null;
  audioRef: React.RefObject<HTMLAudioElement | null>;
  previewTime: number;
  previewTimeRef?: React.RefObject<number>;
  speed?: number;
  previewPlaying: boolean;
  verifiedBpm: number;
  verifiedOffset: number;
  isGenerating: boolean;
  onChangeBpm: (bpm: number) => void;
  onChangeOffset: (offsetSec: number) => void;
  onConfirmLocal: () => void;
}

interface TimingFieldProps {
  label: string;
  unit: 'BPM' | 'ms';
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}

function TimingField({ label, unit, value, min, max, step, onChange }: TimingFieldProps) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  const precision = unit === 'BPM' ? 2 : 0;
  function commit(next: number) {
    setDraft(null);
    const bounded = boundedTiming(next, min, max, precision);
    if (bounded !== null && bounded !== value) onChange(bounded);
  }

  return (
    <div className="timing-field">
      <div className="timing-label">
        <label htmlFor={id}>{label}</label>
        <span id={id + '-hint'}>±{step} {unit}</span>
      </div>
      <div className="timing-stepper">
        <button type="button" disabled={value <= min} onClick={() => commit(value - step)}
          aria-label={unit === 'BPM' ? 'Decrease BPM' : 'Nudge offset earlier'}>
          <Minus size={17} aria-hidden="true" />
        </button>
        <div className="timing-value">
          <input id={id} type="number" step="any" min={min} max={max}
            inputMode={precision ? 'decimal' : 'numeric'}
            aria-describedby={id + '-hint'}
            value={draft ?? value.toFixed(precision)}
            onFocus={event => event.currentTarget.select()}
            onChange={event => setDraft(event.currentTarget.value)}
            onBlur={event => commit(event.currentTarget.valueAsNumber)}
            onKeyDown={event => {
              if (event.key === 'Escape') setDraft(null);
              if (event.key === 'Enter') event.currentTarget.blur();
              if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
                event.preventDefault();
                const current = event.currentTarget.valueAsNumber;
                commit((Number.isFinite(current) ? current : value) + (event.key === 'ArrowUp' ? step : -step));
              }
            }}
          />
          <span aria-hidden="true">{unit}</span>
        </div>
        <button type="button" disabled={value >= max} onClick={() => commit(value + step)}
          aria-label={unit === 'BPM' ? 'Increase BPM' : 'Nudge offset later'}>
          <Plus size={17} aria-hidden="true" />
        </button>
      </div>
    </div>
  );
}

export const BeatVerifier: React.FC<BeatVerifierProps> = ({
  analysis,
  audioRef, previewTime, previewTimeRef, previewPlaying, speed = 1, video,
  verifiedBpm,
  verifiedOffset,
  isGenerating,
  onChangeBpm,
  onChangeOffset,
  onConfirmLocal,
}) => {
  const tapTimesRef = useRef<number[]>([]);
  const tapTimer = useRef<number | undefined>(undefined);
  const [tapCount, setTapCount] = useState(0);
  const [clickEnabled, setClickEnabled] = useState(false);
  const external = analysis.timingSource === 'manual' && !video;
  const lastTime = useRef(previewTime);
  useEffect(() => { lastTime.current = previewTime; }, [previewTime]);
  const studioTime = previewTimeRef ?? lastTime;
  const grid = useMemo(() => previewGrid(analysis, analysis.durationSec, verifiedBpm, verifiedOffset),
    [analysis, verifiedBpm, verifiedOffset]);

  useEffect(() => {
    // Tap intervals cannot be compared across a change in playback speed.
    tapTimesRef.current = [];
    setTapCount(0);
    return () => window.clearTimeout(tapTimer.current);
  }, [speed, previewPlaying]);

  useEffect(() => {
    if (!clickEnabled || !previewPlaying) return;
    if (external) return followBeatGrid(grid, () => studioTime.current, () => speed);
    if (video) return followBeatGrid(grid,
      () => video.getPlayerState() === 1 ? video.getCurrentTime() : null,
      () => video.getPlaybackRate());
    const el = audioRef.current;
    if (!el) return;
    let next = 0;
    let waiting = false;
    const reset = () => {
      metronome.cancel();
      next = indexAt(grid.beats, el.currentTime - 0.025) + 1;
    };
    const hold = () => { waiting = true; metronome.cancel(); };
    const resume = () => { waiting = false; reset(); };
    const schedule = () => {
      if (waiting || el.paused || el.seeking || el.readyState < 2) return;
      while (next < grid.beats.length) {
        const time = grid.beats[next];
        const delay = (time - el.currentTime) / el.playbackRate;
        if (delay > 0.10) break;
        if (delay > -0.035) metronome.playClick(beatAt(grid,time).down, Math.max(0,delay));
        next++;
      }
    };
    reset();
    schedule();
    const timer = window.setInterval(schedule, 20);
    el.addEventListener('seeking', hold);
    el.addEventListener('waiting', hold);
    el.addEventListener('playing', resume);
    el.addEventListener('seeked', resume);
    el.addEventListener('ratechange', reset);
    return () => {
      clearInterval(timer);
      metronome.cancel();
      el.removeEventListener('seeking', hold);
      el.removeEventListener('waiting', hold);
      el.removeEventListener('playing', resume);
      el.removeEventListener('seeked', resume);
      el.removeEventListener('ratechange', reset);
    };
  }, [clickEnabled, grid, previewPlaying, audioRef, video, external, studioTime, speed]);

  function clearTaps() {
    window.clearTimeout(tapTimer.current);
    tapTimesRef.current = [];
    setTapCount(0);
  }

  function changeTempo(bpm: number) {
    onChangeBpm(bpm === Number(analysis.bpm.toFixed(2)) ? analysis.bpm : bpm);
  }

  function handleTapTempo() {
    const now = performance.now();
    const taps = tapTimesRef.current;
    const rate = previewPlaying ? video?.getPlaybackRate() || (external ? speed : audioRef.current?.playbackRate) || 1 : 1;
    // Slow practice can put even consecutive beats more than two seconds apart.
    const resetDelay = Math.max(2000, 1600 / rate);
    if (now - taps[taps.length - 1] > resetDelay) taps.length = 0;
    taps.push(now);
    if (taps.length > 6) taps.shift();
    setTapCount(taps.length);
    window.clearTimeout(tapTimer.current);
    tapTimer.current = window.setTimeout(clearTaps, resetDelay);
    const position = previewPlaying && analysis.timingSource === 'manual'
      ? video?.getCurrentTime() ?? studioTime.current : undefined;
    const timing = tappedTiming(taps, rate, position);
    if (!timing) return;
    changeTempo(timing.bpm);
    if (timing.offset !== undefined) onChangeOffset(timing.offset);
  }

  const originalOffset = Math.round(analysis.beatOffsetSec * 1000);
  const offset = Math.round(verifiedOffset * 1000);
  const fixed = Math.abs(verifiedBpm - analysis.bpm) >= 0.001;
  const edited = fixed || originalOffset !== offset;
  const position = indexAt(grid.beats, previewTime) + 1;

  return (
    <section className="beat-editor" aria-label="Beat timing">
      <div className="timing-summary">
        <div>
          <strong>{external ? 'Manual timing' : analysis.timingSource === 'manual' ? 'YouTube timing'
            : fixed ? 'Fixed tempo' : edited ? 'Shifted beats' : 'Detected beats'}</strong>
          <span>{position > 0 ? position + ' of ' : ''}{grid.beats.length} beats</span>
        </div>
        {edited ? (
          <p>Original {analysis.bpm.toFixed(2)} BPM, first beat at {originalOffset} ms</p>
        ) : external ? <p>Start the dance and YouTube at the same speed. Tap along to line up the beat.</p>
          : analysis.timingSource === 'manual' ? <p>Play the video, then tap to the beat.</p> :
          <p>Adjust the first beat or tap along to change the tempo.</p>}
      </div>

      <TimingField label="Tempo" unit="BPM" value={Number(verifiedBpm.toFixed(2))}
        min={40} max={240} step={0.5}
        onChange={bpm => { clearTaps(); changeTempo(bpm); }} />
      <TimingField label="Beat offset" unit="ms" value={offset}
        min={0} max={Math.max(0, Math.floor((analysis.durationSec - 0.05) * 1000))} step={20}
        onChange={ms => onChangeOffset(ms === originalOffset ? analysis.beatOffsetSec : ms / 1000)} />

      <button type="button" role="switch" aria-checked={clickEnabled}
        className="timing-switch" onClick={() => {
          if (!clickEnabled) metronome.unlock();
          else metronome.cancel();
          setClickEnabled(!clickEnabled);
        }}>
        Metronome
        <span aria-hidden="true" />
      </button>

      <div className="timing-actions">
        <button type="button" onClick={handleTapTempo} aria-label="Tap tempo">
          <span role="status">
            {tapCount === 0 ? 'Tap tempo' : tapCount === 1 ? '2 more taps' : tapCount === 2 ? '1 more tap' : formatBpm(verifiedBpm) + ' BPM'}
          </span>
        </button>
        <button type="button" className="timing-reset" disabled={!edited && !tapCount}
          onClick={() => {
            clearTaps();
            onChangeBpm(analysis.bpm);
            onChangeOffset(analysis.beatOffsetSec);
          }}>
          Reset timing
        </button>
        <button type="button" aria-label="Half tempo" title="Half tempo"
          onClick={() => { const b = boundedTiming(verifiedBpm * 0.5, 40, 240, 2); if (b !== null) { clearTaps(); changeTempo(b); } }}>
          ½×
        </button>
        <button type="button" aria-label="Double tempo" title="Double tempo"
          onClick={() => { const b = boundedTiming(verifiedBpm * 2, 40, 240, 2); if (b !== null) { clearTaps(); changeTempo(b); } }}>
          2×
        </button>
      </div>

      {!grid.beats.length && <p role="alert">Move the offset earlier to include a beat.</p>}
      <div className="timing-actions timing-commit">
        <button type="button" disabled={isGenerating || !grid.beats.length}
          className="timing-apply" onClick={onConfirmLocal}>
          {isGenerating ? 'Syncing…' : 'Apply timing'}
        </button>
      </div>
    </section>
  );
};
