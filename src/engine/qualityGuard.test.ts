import { describe, expect, it } from 'vitest';
import { createQualityGuard } from './qualityGuard';

const run = (guard: (dt: number) => number, fps: number, seconds: number) =>
  Array.from({ length: Math.round(fps * seconds) }, () => guard(1 / fps)).filter(Boolean);

describe('3D stage quality', () => {
  it('gets lighter on a slow GPU', () => expect(run(createQualityGuard(), 20, 4)).toEqual([-1, -1]));
  it('ignores a covered window that is drawn once a second', () => expect(run(createQualityGuard(), 1, 60)).toEqual([]));
  it('recovers slowly and only twice', () => expect(run(createQualityGuard(), 60, 120)).toEqual([1, 1]));
  it('holds at a steady middle rate', () => expect(run(createQualityGuard(), 45, 60)).toEqual([]));
});
