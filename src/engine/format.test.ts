import { describe, expect, it } from 'vitest';
import { boundedTiming, formatBpm, formatGenre, formatTitle } from './format';

describe('display formatting', () => {
  it('hides video quality suffixes from displayed song titles', () => {
    expect(formatTitle('Example Track - 8K 4K Music Video Artist Name Movie')).toBe('Example Track');
    expect(formatTitle('Example Track | 4K Official Video')).toBe('Example Track');
    expect(formatTitle('Example Track | Official Video')).toBe('Example Track | Official Video');
    expect(formatTitle('  Plain title  ')).toBe('Plain title');
  });

  it('rounds tempo summaries to at most one decimal', () => {
    expect(formatBpm(86.99)).toBe(87);
    expect(formatBpm(86.94)).toBe(86.9);
    expect(formatBpm(120)).toBe(120);
  });

  it('shows the neutral label for legacy cached genres', () => {
    expect(formatGenre('Bollywood')).toBe('South Asian Pop');
    expect(formatGenre('Hip-Hop')).toBe('Hip-Hop');
  });

  it('rounds then clamps timing fields, rejecting invalid input', () => {
    expect(boundedTiming(86.999, 40, 240, 2)).toBe(87);
    expect(boundedTiming(300, 40, 240, 2)).toBe(240);
    expect(boundedTiming(10, 40, 240, 2)).toBe(40);
    expect(boundedTiming(123.6, 0, 900000, 0)).toBe(124);
    expect(boundedTiming(Number.NaN, 40, 240, 2)).toBeNull();
  });
});
