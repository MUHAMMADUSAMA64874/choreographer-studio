import type { Tracked } from './videoPose';

// Works out who is who in a film song: people cross, the camera cuts, and the same two leads come back.

/** One body in one picture. Positions are in picture heights. */
export type Body = Tracked & { hipY: number; tall: number; look: number[] };
export type Picture = { time: number; cut: boolean; bodies: Body[] };
export type Dancer = { label: string; side: -1 | 1; samples: Tracked[] };

type Run = { bodies: Body[]; look: number[]; weight: number; tall: number };

const NEW_CLOTHES = .1;
const median = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];
/** Clothes: brightness changes with the light, so colour counts for more. A close-up shows only part of them. */
const unlike = (a: number[], b: number[]) => {
  const gaps = a.flatMap((v, i) => Number.isFinite(v) && Number.isFinite(b[i]) ? [(v - b[i]) * (i % 3 ? 1.6 : .45)] : []);
  return gaps.length ? Math.hypot(...gaps) / 2 * Math.sqrt(a.length / gaps.length) : NEW_CLOTHES;
};
const overlap = (a: Run, b: Run) =>
  Math.min(a.bodies.at(-1)!.time, b.bodies.at(-1)!.time) - Math.max(a.bodies[0].time, b.bodies[0].time);

/** In a close-up the tracker may see a second, smaller body inside the first one. */
const phantom = (body: Body, all: Body[]) => all.some(big => body.torso < big.torso * .75 &&
  Math.abs(body.hipX - big.hipX) < big.torso * .4 && body.hipY < big.hipY && body.hipY > big.hipY - big.torso * 1.2);

/** Follow every person until they leave or the camera cuts. Stage lights can look like a cut, so someone who did not move is kept. */
function follow(pictures: Picture[]): Run[] {
  const done: Body[][] = [];
  let open: Body[][] = [];
  for (const { time, cut, bodies: found } of pictures) {
    const bodies = found.filter(body => !phantom(body, found));
    const stays = open.filter(run => time - run.at(-1)!.time < .5);
    done.push(...open.filter(run => !stays.includes(run)));
    const pairs = stays.flatMap(run => bodies.map(body => {
      const last = run.at(-1)!;
      const size = Math.max(.05, last.torso, body.torso);
      const moved = Math.hypot(body.hipX - last.hipX, body.hipY - last.hipY) / size;
      return { run, body, cost: moved + unlike(last.look, body.look) * 2, moved, size: body.torso / Math.max(.01, last.torso) };
    })).filter(p => cut ? p.moved < .3 && p.size > .85 && p.size < 1.18 && unlike(p.run.at(-1)!.look, p.body.look) < NEW_CLOTHES * (p.moved < .12 ? 2 : 1) : p.moved < 1.1 && p.size > .5 && p.size < 2).sort((a, b) => a.cost - b.cost);
    const taken = new Set<unknown>();
    for (const { run, body } of pairs) {
      if (taken.has(run) || taken.has(body)) continue;
      taken.add(run).add(body);
      run.push(body);
    }
    // Nobody from before a cut comes back into the same run, or one person would count as two.
    if (cut) done.push(...stays.filter(run => !taken.has(run)));
    open = cut ? stays.filter(run => taken.has(run)) : stays;
    for (const body of bodies) if (!taken.has(body)) {
      open.push([body]);
    }
  }
  return [...done, ...open].filter(run => run.length > 2 && run.at(-1)!.time - run[0].time > .35).map(bodies => ({
    bodies, tall: median(bodies.map(b => b.tall)),
    look: bodies[0].look.map((_, i) => median(bodies.map(b => b.look[i]).filter(Number.isFinite)) ?? NaN),
    // Leads are large, near the middle and stay on screen.
    weight: bodies.reduce((sum, b) => sum + b.tall * (1 - Math.min(.7, Math.abs(b.hipX - .89) * .6)), 0),
  }));
}

// Red-green and yellow-blue as a share of the brightness, so a yellow dress is yellow at dusk too.
const NAMES: [string, number, number][] = [
  ['red', .8, .5], ['orange', .4, .65], ['yellow', .12, .6], ['green', -.4, .25], ['blue', -.1, -.6], ['purple', .4, -.5], ['pink', .4, 0], ['brown', .3, .35],
];
function clothes([l, a, b]: number[]) {
  if (l < .15) return 'black';
  const gap = ([, x, y]: [string, number, number]) => Math.hypot(a / l - x, b / l - y);
  const best = NAMES.reduce((m, n) => gap(n) < gap(m) ? n : m);
  return Math.hypot(a, b) / l < .2 ? l > .55 ? 'white' : 'grey' : best[0];
}

/** At most two leads, the strongest first. Everyone else fills in where a lead is off screen in the same shot. */
export function findDancers(pictures: Picture[]): Dancer[] {
  const runs = follow(pictures).sort((a, b) => b.weight - a.weight);
  if (!runs.length) return [];
  const all = runs.reduce((sum, r) => sum + r.weight, 0);
  // Leads share the picture again and again, in looks that the rest of the picture does not share.
  const top = runs.slice(0, 60);
  const pairs = top.flatMap((a, i) => top.slice(i + 1).map(b => ({ a, b, seconds: overlap(a, b), even: b.weight / a.weight })))
    .filter(({ a, b, seconds, even }) => seconds > .7 && even > .35 && Math.min(a.tall, b.tall) > Math.max(a.tall, b.tall) * .42 &&
      // Not two of a chorus line behind someone larger, and nobody in the chorus line's uniform.
      !runs.some(r => r !== a && r !== b && overlap(r, b) > .5 && r.tall > Math.max(a.tall, b.tall) * 1.4) &&
      [a, b].every(one => runs.filter(r => r !== one && overlap(r, one) > .5 && unlike(r.look, one.look) < .05).length < 2));
  const alike = (a: Run, b: Run) => unlike(a.look, b.look) < NEW_CLOTHES;
  let duet: [Run, Run] | null = null, most = 2;
  for (const { a, b } of pairs) {
    const together = pairs.reduce((sum, p) => sum + ((alike(p.a, a) && alike(p.b, b)) || (alike(p.a, b) && alike(p.b, a)) ? p.seconds * p.even : 0), 0);
    if (together > most) { most = together; duet = [a, b]; }
  }
  const taller = (a: Run, b: Run) => {
    const other = new Map(b.bodies.map(body => [body.time, body]));
    const ratios = a.bodies.flatMap(body => other.has(body.time) ? [body.tall / other.get(body.time)!.tall] : []);
    return ratios.length > 2 ? median(ratios) : 1;
  };
  const leads: Run[][] = duet ? [[duet[0]], [duet[1]]] : [[runs[0]]];
  const tallFirst = duet ? taller(duet[0], duet[1]) >= 1 : true;
  const used = new Set<Run>(leads.flat());
  const spare: Run[] = [];
  const mated = new Set<Run>();
  const near = (run: Run, lead: Run[]) => Math.min(...lead.map(r => unlike(r.look, run.look)));
  const free = (run: Run, lead: Run[]) => lead.every(r => overlap(r, run) < .2);
  for (const run of runs) {
    if (used.has(run)) continue;
    const fits = leads.map(lead => free(run, lead) ? near(run, lead) : Infinity);
    let pick = fits.indexOf(Math.min(...fits));
    if (leads.length > 1 && Math.min(...fits) > NEW_CLOTHES) {
      // New clothes. With both leads in the shot, the taller one stays the taller one.
      const mate = runs.find(r => r !== run && overlap(r, run) > .5 && r.weight > run.weight * .35 && r.weight < run.weight * 2.9);
      if (mate && fits.every(Number.isFinite)) {
        pick = (taller(run, mate) >= 1) === tallFirst ? 0 : 1;
        mated.add(run).add(mate);
      }
    }
    // A stranger beside a lead is a background dancer. Alone in the shot, it is a lead in another costume.
    const stranger = fits[pick] > NEW_CLOTHES && runs.some(r => r !== run && r.weight > run.weight && overlap(r, run) > .5);
    const known = leads.length > 1 && Number.isFinite(fits[pick]) && mated.has(run);
    if (!Number.isFinite(fits[pick]) || run.weight < all * .002 || (stranger && !known)) spare.push(run);
    else leads[pick].push(run);
  }
  const length = (lead: Run[]) => lead.reduce((n, r) => n + r.bodies.length, 0);
  const second = leads[1] && length(leads[1]) > length(leads[0]) * .12;
  const kept = second ? leads : [leads[0]];
  if (leads[1] && !second) spare.push(...leads[1]);

  const centred = (run: Run) => {
    const middle = median(run.bodies.map(b => b.hipX));
    return run.bodies.map(({ time, w, hipX, torso }): Tracked => ({ time, w, torso, hipX: hipX - middle }));
  };
  const colour = kept.map(lead => clothes([...lead].sort((a, b) => b.weight - a.weight)[0].look));
  const height = kept.length > 1 ? taller(leads[0][0], leads[1][0]) : 1;
  const place = (run: Run) => median(run.bodies.map(b => b.hipX));
  const firstLeft = kept.length > 1 ? place(leads[0][0]) <= place(leads[1][0]) : true;
  return kept.map((lead, i) => {
    const samples = lead.flatMap(centred);
    const have = new Set(samples.map(s => Math.round(s.time * 2)));
    // Background dancers do the same steps, so they stand in while the lead is out of the picture.
    for (const run of spare) if (run.bodies.at(-1)!.time - run.bodies[0].time > 1.2) for (const body of centred(run)) {
      if (!have.has(Math.round(body.time * 2))) samples.push(body);
    }
    const at = new Map<number, Tracked>();
    for (const s of samples) if (!at.has(s.time)) at.set(s.time, s);
    const size = Math.abs(height - 1) < .03 ? '' : (height > 1) === (i === 0) ? 'Taller, ' : 'Shorter, ';
    const name = `${size}in ${colour[i]}`;
    return { label: name[0].toUpperCase() + name.slice(1), side: firstLeft === (i === 0) ? -1 : 1, samples: [...at.values()].sort((a, b) => a.time - b.time) };
  });
}
