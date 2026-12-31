import { afterEach, describe, expect, it, vi } from 'vitest';
import { followBeatGrid, metronome, tappedTiming } from './audioClock';
import { beatAt, indexAt, loopPosition, previewGrid } from './beatClock';

const grid = { beats: [0.26, 0.8, 1.28, 1.79, 2.31, 2.86, 3.3, 3.89, 4.48, 5.02],
  downbeats: [0.8, 2.86, 5.02], bpm: 120, beatOffsetSec: 0.8 };

describe('Playback follows actual beat timestamps', () => {
  it('fires on every non-uniform onset, anchors count 1 to the downbeat and rests outside music', () => {
    expect(beatAt(grid, 0.25).count).toBe(0);
    expect(beatAt(grid, 5.7).pulse).toBe(0);
    expect(beatAt(grid, 5.7).count).toBe(0);
    grid.beats.forEach((t, i) => {
      expect(beatAt(grid, t)).toEqual({index:i, count:(i+7)%8+1, down:grid.downbeats.includes(t), pulse:1});
      expect(indexAt(grid.beats, t-0.0001)).toBe(i-1);
    });
    expect(beatAt(grid, 1.28).index).toBe(2);
  });
  it('nudges without straightening the rhythm, or rebuilds when tempo changes', () => {
    expect(previewGrid(grid, 6, 120, 0.8)).toEqual(grid);
    expect(previewGrid(grid, 6, 120, 0.82).beats).toEqual(grid.beats.map(x=>Number((x+0.02).toFixed(4))));
    expect(previewGrid(grid, 3, 100, 0.8).beats).toEqual([0.2,0.8,1.4,2,2.6]);
    expect(previewGrid(grid, 3, 100, 0.8).downbeats).toEqual([0.8]);
  });
  it('marks soft and implied counts without flashing as hard as played hits', () => {
    const song = {...grid, beatStrengths: [0, 0.4, 1]};
    expect(beatAt(song, 0.26).count).toBe(8);
    expect(beatAt(song, 0.26).pulse).toBeCloseTo(0.27);
    expect(beatAt(song, 0.8).pulse).toBeCloseTo(0.562);
    expect(beatAt(song, 1.28).pulse).toBe(1);
  });
  it('keeps elapsed time across dropped frames at a loop boundary', () => {
    expect(loopPosition(4.52,0.8,4.48)).toBeCloseTo(0.84);
    expect(loopPosition(1.3,0.8,4.48)).toBe(1.3);
    expect(loopPosition(0.2,0.8,4.48)).toBe(0.8);
  });
});

describe('Practice without an audio element', () => {
  const timing = { beats: [0, .5, 1, 1.5, 2], downbeats: [0, 2], bpm: 120, beatOffsetSec: 0 };

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('schedules clicks from the dance position and speed, and resets on a loop', () => {
    vi.useFakeTimers();
    const click = vi.spyOn(metronome, 'playClick').mockImplementation(() => {});
    let time = 0;
    const stop = followBeatGrid(timing, () => time, () => .5);
    expect(click).toHaveBeenCalledWith(true, 0);
    time = .45;
    vi.advanceTimersByTime(20);
    expect(click).toHaveBeenCalledTimes(1);
    time = .475;
    vi.advanceTimersByTime(80);
    expect(click).toHaveBeenCalledTimes(2);
    expect(click.mock.calls[1][0]).toBe(false);
    expect(click.mock.calls[1][1]).toBeCloseTo(.05);
    time = 0;
    vi.advanceTimersByTime(20);
    expect(click).toHaveBeenLastCalledWith(true, 0);
    stop();
    time = 2;
    vi.advanceTimersByTime(500);
    expect(click).toHaveBeenCalledTimes(3);
  });

  it('cancels pending beats during buffering and resumes at the new position', () => {
    vi.useFakeTimers();
    const click = vi.spyOn(metronome, 'playClick').mockImplementation(() => {});
    const cancel = vi.spyOn(metronome, 'cancel');
    let time: number | null = .45;
    const stop = followBeatGrid(timing, () => time, () => 1);
    expect(click).toHaveBeenCalledTimes(1);
    cancel.mockClear();
    time = null;
    vi.advanceTimersByTime(200);
    expect(cancel).toHaveBeenCalledOnce();
    time = 2;
    vi.advanceTimersByTime(20);
    expect(click).toHaveBeenCalledTimes(2);
    expect(click).toHaveBeenLastCalledWith(true, 0);
    stop();
  });

  it('aligns taps to the manual clock and accounts for slowed playback', () => {
    expect(tappedTiming([0, 500], 1, 0)).toBeNull();
    expect(tappedTiming([0, 500, 1000], 1, 7.23)).toEqual({ bpm: 120, offset: .23 });
    expect(tappedTiming([0, 1000, 2000], .5, 7.23)).toEqual({ bpm: 120, offset: .23 });
    expect(tappedTiming([0, 2400, 4800], .25, 4.2)).toEqual({ bpm: 100, offset: 0 });
    expect(tappedTiming([0, 600, 1200], 1, 6.6)).toEqual({ bpm: 100, offset: 0 });
    expect(tappedTiming([0, 500, 1000], 1)).toEqual({ bpm: 120, offset: undefined });
  });
});
