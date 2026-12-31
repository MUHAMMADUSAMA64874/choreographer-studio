import { describe, expect, it } from 'vitest';
import { createSyncMeter } from './syncMeter';

function playback(beats: number[], lows: number[], duration = 2, skip?: (t: number) => boolean) {
  const sample = createSyncMeter(beats, duration);
  let report = '';
  for (let frame = 0; frame < duration * 60; frame++) {
    const t = frame / 60;
    if (skip?.(t)) continue;
    const height = 1 - Math.max(0, ...lows.map(low => 0.04 - (t - low) ** 2));
    report = sample(t, height, t * 1000) ?? report;
  }
  return sample(0, 1, duration * 1000) ?? report;
}

describe('Rendered hip dip timing', () => {
  it('uses the observed low point and reports signed outliers by beat number', () => {
    const report = playback([0.4, 0.9, 1.5], [0.4, 1, 1.5]);
    expect(report).toContain('3 / 3 beats checked');
    expect(report).toContain('2 within 50 ms');
    expect(report).toContain('#2 +100');
    expect(report).toContain('60.0 fps');
  });

  it('rejects flat poses and windows with missing samples around the hit', () => {
    const report = playback([0.4, 1.1], [1.1], 2, t => Math.abs(t - 1.1) < 0.07);
    expect(report).toContain('2 unclear');
  });

  it('allows a real beat at the start or end and holds results on rewind', () => {
    expect(playback([0, 0.6, 1.98], [0, 0.6, 1.98])).toContain('3 within 50 ms');
  });

  it('does not count skipped beats after a seek', () => {
    const report = playback([0.4, 1, 1.6], [0.4, 1, 1.6], 2, t => t > 0.6 && t < 1.3);
    expect(report).toContain('2 / 3 beats checked');
  });
});
