import type { ChoreoV1 } from '../types/choreo';

type Grid = Pick<ChoreoV1['audio'], 'beats' | 'downbeats' | 'bpm' | 'beatOffsetSec' | 'beatStrengths'>;
const round = (t: number) => Math.round(t * 10000) / 10000;

// A nudge translates each detection. Only an explicit tempo edit requests a fixed grid.
export function previewGrid(source: Grid, duration: number, bpm: number, offset: number): Grid {
  if (Math.abs(source.bpm - bpm) < 0.001 && source.beats.length) {
    const shift = (times: number[]) => times.map(t => round(t + offset - source.beatOffsetSec))
      .filter(t => t >= 0 && t < duration);
    return { beats: shift(source.beats), downbeats: shift(source.downbeats), bpm, beatOffsetSec: offset };
  }
  const period = 60 / Math.max(40, Math.min(240, bpm));
  const anchor = Math.max(0, Math.min(offset, duration - 0.05));
  const beats: number[] = [], downbeats: number[] = [];
  for (let i = -Math.floor(anchor / period + 1e-9); ; i++) {
    const t = round(anchor + i * period);
    if (t >= duration) break;
    beats.push(t);
    if (i % 4 === 0) downbeats.push(t);
  }
  return { beats, downbeats, bpm, beatOffsetSec: anchor };
}

// Last beat actually reached, including after a backward seek or loop.
export function indexAt(times: number[], t: number) {
  let lo = 0, hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export function beatAt(grid: Grid, t: number) {
  const { beats, downbeats } = grid;
  const index = indexAt(beats, t);
  if (index < 0) return { index: -1, count: 0, down: false, pulse: 0 };
  const anchor = downbeats[0] ?? grid.beatOffsetSec;
  const first = Math.max(0, indexAt(beats, anchor + 0.001));
  const age = t - beats[index];
  const interval = (beats[index + 1] ?? beats[index] + 60 / grid.bpm) - beats[index];
  const down = downbeats.length
    ? Math.abs(downbeats[indexAt(downbeats, beats[index] + 0.001)] - beats[index]) < 0.002
    : (index - first) % 4 === 0;
  const count = age >= interval ? 0 : ((index - first + 8) % 8) + 1;
  const decay = Math.min(0.25, interval * 0.6);
  // Keep the count visible through a held note, with a lighter stage pulse.
  const gain = 0.27 + 0.73 * (grid.beatStrengths?.[index] ?? 1);
  const pulse = decay > 0 ? gain * Math.max(0, 1 - age / decay) ** 2 : 0;
  return { index, count, down, pulse };
}

export function loopPosition(t: number, start: number, end: number) {
  if (end <= start || t < start) return start;
  return t >= end ? start + ((t - start) % (end - start)) : t;
}
