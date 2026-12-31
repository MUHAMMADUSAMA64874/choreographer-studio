/**
 * Says where in the video each moment of this page's clock was, through pauses, buffering and adverts.
 * YouTube reports its time a little late and only a few times a second, so the freshest report in a run wins.
 */
export function createPlayClock() {
  const runs: { from: number; to: number; offset: number }[] = [];
  let playing = false;
  return {
    /** Seconds on the page clock, seconds in the video. */
    feed(now: number, media: number, isPlaying: boolean) {
      const last = runs.at(-1);
      const offset = media - now;
      if (isPlaying && playing && last && Math.abs(offset - last.offset) < .5) {
        last.to = now;
        last.offset = Math.max(last.offset, offset);
      } else if (isPlaying) runs.push({ from: now, to: now, offset });
      playing = isPlaying;
    },
    /** Short runs are adverts and stalls, where the video itself did not move. */
    at(now: number): number | null {
      const run = runs.find(r => r.to - r.from > 1.5 && now >= r.from - .3 && now <= r.to + .1);
      return run && now + run.offset >= 0 ? now + run.offset : null;
    },
  };
}
