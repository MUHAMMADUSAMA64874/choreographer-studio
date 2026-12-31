import { expect, it } from 'vitest';
import { createPlayClock } from './playClock';

it('keeps sound and steps on the video through an advert and a stall', () => {
  const clock = createPlayClock();
  // Page second 10 to 15 is an advert, 15 to 20 plays, then two seconds of buffering.
  for (let t = 10; t < 30; t += .05) {
    const media = t < 15 ? 0 : t < 20 ? t - 15 : t < 22 ? 5 : t - 17;
    const late = Math.floor(media * 4) / 4; // the player reports four times a second
    clock.feed(t, late, t < 20 || t >= 22);
  }
  expect(clock.at(12)).toBeNull();
  expect(clock.at(17)).toBeCloseTo(2, 1);
  expect(clock.at(21)).toBeNull();
  expect(clock.at(26)).toBeCloseTo(9, 1);
});
