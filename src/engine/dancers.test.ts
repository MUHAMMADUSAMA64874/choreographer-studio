import { expect, it } from 'vitest';
import { findDancers, type Body, type Picture } from './dancers';

const RED = [.4, .32, .2, .3, .2, .1], WHITE = [.8, 0, 0, .1, 0, 0], GREEN = [.4, -.16, .1, .4, -.16, .1], BLUE = [.3, -.03, -.18, .3, -.03, -.18];
type Who = { look: number[]; x: number; tall: number };
/** One shot of a film: who stands where, for how long. The first number of w says who it really was. */
function film(...shots: { seconds: number; people: (Who & { id: number })[] }[]): Picture[] {
  const pictures: Picture[] = [];
  let time = 0;
  for (const { seconds, people } of shots) {
    for (let i = 0; i < seconds * 15; i++, time += 1 / 15) {
      pictures.push({ time, cut: i === 0, bodies: people.map(({ id, look, x, tall }): Body => ({
        time, w: [id], hipX: x + .02 * Math.sin(i / 3), hipY: .6, torso: tall * .6, tall, look })) });
    }
  }
  return pictures;
}
const who = (samples: { w: number[] }[]) => [...new Set(samples.map(s => s.w[0]))];
const her = { id: 1, look: RED, tall: .36 }, him = { id: 2, look: WHITE, tall: .4 };

it('tells two leads apart through cuts, a side swap and a change of clothes', () => {
  const dancers = findDancers(film(
    { seconds: 8, people: [{ ...her, x: .5 }, { ...him, x: 1.2 }] },
    { seconds: 4, people: [{ ...her, x: .9, tall: .5 }] },
    { seconds: 6, people: [{ ...him, x: .5 }, { ...her, x: 1.2 }] },
    { seconds: 6, people: [{ ...her, look: GREEN, x: .5 }, { ...him, look: BLUE, x: 1.2 }] },
  ));
  expect(dancers.map(d => d.label).sort()).toEqual(['Shorter, in red', 'Taller, in white']);
  const she = dancers.find(d => d.label.startsWith('Shorter'))!, he = dancers.find(d => d !== she)!;
  expect(who(she.samples)).toEqual([1]);
  expect(who(he.samples)).toEqual([2]);
  expect(she.side).toBe(-1);
  expect(she.samples.length).toBe(24 * 15);
});

it('follows one lead and lets the chorus line stand in while the lead is away', () => {
  const chorus = [3, 4, 5].map((id, i) => ({ id, look: GREEN, tall: .12, x: .3 + i * .5 }));
  const dancers = findDancers(film(
    { seconds: 10, people: [{ ...her, x: .9 }, ...chorus] }, { seconds: 4, people: chorus }, { seconds: 6, people: [{ ...her, x: .9 }] }));
  expect(dancers).toHaveLength(1);
  const { samples } = dancers[0];
  expect(who(samples.filter(s => s.time < 9.5 || s.time > 14.5))).toEqual([1]);
  expect(samples.filter(s => s.time > 10.5 && s.time < 13.5).length).toBe(45);
});

it('finds the pair in quick cuts and under flashing lights', () => {
  const shots = Array.from({ length: 12 }, (_, i) => i % 3 === 2 ? { seconds: 5, people: [{ ...her, x: .9, tall: .6 }] }
    : { seconds: 2, people: [{ ...her, x: i % 2 ? .5 : 1.2 }, { ...him, x: i % 2 ? 1.2 : .5 }] });
  const pictures = film(...shots).map((p, i) => ({ ...p, cut: p.cut || i % 9 === 0 }));
  const dancers = findDancers(pictures);
  expect(dancers).toHaveLength(2);
  for (const d of dancers) expect(who(d.samples)).toHaveLength(1);
});

it('ignores an empty stage and a small body seen inside a close-up', () => {
  expect(findDancers(film({ seconds: 3, people: [] }))).toEqual([]);
  const close = film({ seconds: 6, people: [{ ...her, x: .9, tall: .8 }, { id: 9, look: RED, x: .95, tall: .4 }] });
  for (const p of close) p.bodies[1].hipY = .4;
  const found = findDancers(close);
  expect(found).toHaveLength(1);
  expect(who(found[0].samples)).toEqual([1]);
});

it('keeps two people two when stage lights pulse like camera cuts', () => {
  for (const step of [.07, .15]) {
    const pictures = Array.from({ length: Math.round(12 / step) }, (_, i) => {
      const time = i * step, light = 1 + .23 * (i % 4 / 3);
      const one = (hipX: number, tall: number, cloth: number[]) =>
        ({ time, w: Array(132).fill(0), torso: .18, hipX, hipY: .5, tall, look: [...cloth, ...cloth].map(v => v * light) });
      return { time, cut: i % 4 === 0, bodies: [one(.46, .24, [.35, .33, .2]), one(1.32, .29, [.37, -.13, -.28])] };
    });
    expect(findDancers(pictures).map(d => d.label).sort()).toEqual(['Shorter, in red', 'Taller, in blue']);
  }
});
