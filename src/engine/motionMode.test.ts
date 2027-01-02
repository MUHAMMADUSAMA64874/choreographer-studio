import { describe, expect, it } from 'vitest';
import { modeBlocked, requestStyle, videoSummary } from './motionMode';

describe('step modes', () => {
  const ready = { learnedSteps: 4 };
  it('keeps timing-only rehearsals on the written planner ', () => {
    expect(modeBlocked('filmi', ready, true)).toMatch(/audio/);
    expect(modeBlocked('mine', ready, true)).toMatch(/audio/);
    expect(modeBlocked('adaptive', ready, true)).toBeNull();
  });
  it('needs learned steps before a remix', () => {
    expect(modeBlocked('auto', { learnedSteps: 0 })).toBeNull();
    expect(modeBlocked('mine', { learnedSteps: 1 })).toMatch(/video/);
    expect(modeBlocked('mine', { learnedSteps: 2 })).toBeNull();
  });
  it('maps to the engine request', () => {
    expect(requestStyle('adaptive')).toEqual({ style: 'adaptive' });
    expect(requestStyle('urban')).toEqual({ style: 'neural', flavour: 'urban' });
  });
  it('distinguishes tracked steps from complete phrases eligible for remix', () => {
    const report = { videoSteps: 3, totalSteps: 4, learned: 0, learnedSteps: 1 };
    const message = videoSummary([report, report]);
    expect(message).toContain('Copied 6 of 8');
    expect(message).toContain('0 complete');
    expect(message).toContain('at least 2');
  });
  it('uses the final library size when clips replace earlier steps', () => {
    const report = { videoSteps: 3, totalSteps: 3, learned: 2, learnedSteps: 5 };
    const message = videoSummary([report, report]);
    expect(message).toContain('Copied 6 of 6');
    expect(message).toContain('4 complete');
    expect(message).toContain('5 in the library');
  });
});

it('says what the camera showed and what it missed', () => {
  const message = videoSummary([{ videoSteps: 20, totalSteps: 30, learned: 9, learnedSteps: 9, armsOnly: 6, partly: 4, repeated: 6, dancers: 2, dancer: 'Taller, in white' }]);
  expect(message).toMatch(/Two dancers.*Copied 20 of 30 steps for “Taller, in white”.*6 of them.*only the arms.*4 more come from short shots.*6 more repeat/);
  expect(message).not.toContain('library');
});

it('offers a personal AI once it is connected', () => {
  const none = { learnedSteps: 0 };
  expect(modeBlocked('cloud', none)).toBe('connect it');
  expect(modeBlocked('cloud', { ...none, ai: true })).toBeNull();
  expect(modeBlocked('cloud', { ...none, ai: true }, true)).toMatch(/audio/);
  expect(requestStyle('cloud')).toEqual({ style: 'adaptive', flavour: 'cloud' });
});
